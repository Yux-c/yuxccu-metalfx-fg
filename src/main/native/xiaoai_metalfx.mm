// 小爱原生 Apple Silicon MetalFX 2x 帧生成（MTLFXFrameInterpolator）JNI 实现（ARC，v0.6.0）
// 严格遵守借用语义：全部来自 MoltenVK vkExportMetalObjectsEXT 的 id<MTLDevice> / id<MTLCommandQueue> /
// id<MTLTexture> / id<MTLSharedEvent> 均使用 __bridge 借用，绝不主动 release 或转移所有权。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>
#include <jni.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {

// 持有 MTLFXFrameInterpolator 与异步 GPU 计时共享原子槽，避免销毁句柄时与 in-flight 回调发生 UAF
struct XiaoAiInterpolatorHandle {
    id<MTLFXFrameInterpolator> interpolator API_AVAILABLE(macos(26.0)) = nil;
    std::shared_ptr<std::atomic<float>> lastGpuMs;
    bool uiComposited = true;
    bool depthReversed = true;
    int inputWidth = 0;
    int inputHeight = 0;
    int outputWidth = 0;
    int outputHeight = 0;
};

// 将列主序 16 元素 float 数组（与 JOML Matrix4f.get 一致）转换为 simd_float4x4
static inline simd_float4x4 loadColumnMajorMat4(const jfloat* m) {
    simd_float4 c0 = simd_make_float4(m[0], m[1], m[2], m[3]);
    simd_float4 c1 = simd_make_float4(m[4], m[5], m[6], m[7]);
    simd_float4 c2 = simd_make_float4(m[8], m[9], m[10], m[11]);
    simd_float4 c3 = simd_make_float4(m[12], m[13], m[14], m[15]);
    return simd_matrix(c0, c1, c2, c3);
}

static inline bool isFiniteFloat(float v) {
    return std::isfinite(v);
}

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_xiaoai_metalfx_nativebridge_MetalFxNative_nativeIsSupported(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong mtlDevicePtr) {
    if (mtlDevicePtr == 0) {
        return JNI_FALSE;
    }
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            @try {
                id<MTLDevice> device = (__bridge id<MTLDevice>)(void*)(uintptr_t)mtlDevicePtr;
                if (device == nil) {
                    return JNI_FALSE;
                }
                BOOL supported = [MTLFXFrameInterpolatorDescriptor supportsDevice:device];
                return supported ? JNI_TRUE : JNI_FALSE;
            } @catch (NSException* ex) {
                std::fprintf(stderr, "[XiaoAiMetalFX] nativeIsSupported 捕获异常: %s\n",
                             ex.reason ? ex.reason.UTF8String : "unknown");
                return JNI_FALSE;
            }
        }
        return JNI_FALSE;
    }
}

JNIEXPORT jlong JNICALL
Java_com_xiaoai_metalfx_nativebridge_MetalFxNative_nativeCreateInterpolator(
        JNIEnv* /*env*/, jclass /*clazz*/,
        jlong mtlDevicePtr,
        jint inW, jint inH,
        jint outW, jint outH,
        jint colorMtlFmt, jint depthMtlFmt, jint motionMtlFmt, jint uiMtlFmt, jint outMtlFmt,
        jboolean uiComposited, jboolean depthReversed) {
    if (mtlDevicePtr == 0 || inW <= 0 || inH <= 0 || outW <= 0 || outH <= 0) {
        return 0;
    }
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            @try {
                id<MTLDevice> device = (__bridge id<MTLDevice>)(void*)(uintptr_t)mtlDevicePtr;
                if (device == nil || ![MTLFXFrameInterpolatorDescriptor supportsDevice:device]) {
                    std::fprintf(stderr, "[XiaoAiMetalFX] 当前 Metal 设备不支持 MTLFXFrameInterpolator\n");
                    return 0;
                }

                MTLFXFrameInterpolatorDescriptor* desc = [[MTLFXFrameInterpolatorDescriptor alloc] init];
                desc.inputWidth = static_cast<NSUInteger>(inW);
                desc.inputHeight = static_cast<NSUInteger>(inH);
                desc.outputWidth = static_cast<NSUInteger>(outW);
                desc.outputHeight = static_cast<NSUInteger>(outH);
                desc.colorTextureFormat = static_cast<MTLPixelFormat>(colorMtlFmt);
                desc.outputTextureFormat = static_cast<MTLPixelFormat>(outMtlFmt);
                desc.depthTextureFormat = static_cast<MTLPixelFormat>(depthMtlFmt);
                desc.motionTextureFormat = static_cast<MTLPixelFormat>(motionMtlFmt);
                desc.uiTextureFormat = static_cast<MTLPixelFormat>(uiMtlFmt);
                // 独立帧插值模式（纯 2x 帧生成，不绑定超分器）
                desc.scaler = nil;
                if (@available(macOS 27.0, *)) {
                    // 显式由调用方提供 prevColorTexture（与 Vulkan 历史纹理 ping-pong 严格对应）
                    desc.requiresPrevColorTexture = YES;
                }

                id<MTLFXFrameInterpolator> fi = [desc newFrameInterpolatorWithDevice:device];
                if (fi == nil) {
                    std::fprintf(stderr,
                                 "[XiaoAiMetalFX] newFrameInterpolatorWithDevice 失败 (in=%dx%d, out=%dx%d, fmt=%d/%d/%d/%d/%d)\n",
                                 inW, inH, outW, outH, colorMtlFmt, depthMtlFmt, motionMtlFmt, uiMtlFmt, outMtlFmt);
                    return 0;
                }

                // 初始化静态配置项：运动矢量为像素位移 (prevPx - currPx)
                fi.uiTextureComposited = (uiComposited == JNI_TRUE) ? YES : NO;
                fi.depthReversed = (depthReversed == JNI_TRUE) ? YES : NO;
                fi.motionVectorScaleX = 1.0f;
                fi.motionVectorScaleY = 1.0f;

                auto* handle = new XiaoAiInterpolatorHandle();
                handle->interpolator = fi;
                handle->lastGpuMs = std::make_shared<std::atomic<float>>(0.0f);
                handle->uiComposited = (uiComposited == JNI_TRUE);
                handle->depthReversed = (depthReversed == JNI_TRUE);
                handle->inputWidth = inW;
                handle->inputHeight = inH;
                handle->outputWidth = outW;
                handle->outputHeight = outH;

                std::fprintf(stderr,
                             "[XiaoAiMetalFX] 已创建 MTLFXFrameInterpolator (in=%dx%d, out=%dx%d, usage c=0x%lx d=0x%lx m=0x%lx u=0x%lx o=0x%lx)\n",
                             inW, inH, outW, outH,
                             (unsigned long)fi.colorTextureUsage,
                             (unsigned long)fi.depthTextureUsage,
                             (unsigned long)fi.motionTextureUsage,
                             (unsigned long)fi.uiTextureUsage,
                             (unsigned long)fi.outputTextureUsage);
                return static_cast<jlong>(reinterpret_cast<uintptr_t>(handle));
            } @catch (NSException* ex) {
                std::fprintf(stderr, "[XiaoAiMetalFX] nativeCreateInterpolator 捕获异常: %s\n",
                             ex.reason ? ex.reason.UTF8String : "unknown");
                return 0;
            }
        }
        return 0;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_xiaoai_metalfx_nativebridge_MetalFxNative_nativeEncodeInterpolate(
        JNIEnv* env, jclass /*clazz*/,
        jlong interpPtr,
        jlong mtlQueuePtr,
        jlong sharedEventPtr,
        jlong waitValue,
        jlong signalValue,
        jlong prevColorTexPtr,
        jlong currColorTexPtr,
        jlong depthTexPtr,
        jlong motionTexPtr,
        jlong uiTexPtr,
        jlong outTexPtr,
        jfloat deltaTime,
        jfloat nearPlane,
        jfloat farPlane,
        jfloat fovDeg,
        jfloat aspect,
        jfloat jitterX,
        jfloat jitterY,
        jfloatArray worldToView16,
        jfloatArray viewToClip16,
        jboolean resetHistory) {
    if (interpPtr == 0 || mtlQueuePtr == 0 || currColorTexPtr == 0 || depthTexPtr == 0
            || motionTexPtr == 0 || outTexPtr == 0) {
        return JNI_FALSE;
    }
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            @try {
                auto* handle = reinterpret_cast<XiaoAiInterpolatorHandle*>(static_cast<uintptr_t>(interpPtr));
                id<MTLFXFrameInterpolator> fi = handle->interpolator;
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)(void*)(uintptr_t)mtlQueuePtr;
                if (fi == nil || queue == nil) {
                    return JNI_FALSE;
                }

                id<MTLSharedEvent> sharedEvent = (sharedEventPtr != 0)
                        ? (__bridge id<MTLSharedEvent>)(void*)(uintptr_t)sharedEventPtr
                        : nil;
                id<MTLTexture> currTex = (__bridge id<MTLTexture>)(void*)(uintptr_t)currColorTexPtr;
                // 首帧或重置历史时若未传 prevColorTex，安全回退为 currTex 以满足非空契约
                id<MTLTexture> prevTex = (prevColorTexPtr != 0)
                        ? (__bridge id<MTLTexture>)(void*)(uintptr_t)prevColorTexPtr
                        : currTex;
                id<MTLTexture> depthTex = (__bridge id<MTLTexture>)(void*)(uintptr_t)depthTexPtr;
                id<MTLTexture> motionTex = (__bridge id<MTLTexture>)(void*)(uintptr_t)motionTexPtr;
                id<MTLTexture> uiTex = (uiTexPtr != 0)
                        ? (__bridge id<MTLTexture>)(void*)(uintptr_t)uiTexPtr
                        : nil;
                id<MTLTexture> outTex = (__bridge id<MTLTexture>)(void*)(uintptr_t)outTexPtr;

                // 绑定本帧全部输入/输出纹理与相机元数据
                fi.prevColorTexture = prevTex;
                fi.colorTexture = currTex;
                fi.depthTexture = depthTex;
                fi.motionTexture = motionTex;
                fi.uiTexture = uiTex;
                fi.outputTexture = outTex;
                fi.uiTextureComposited = (uiTex != nil && handle->uiComposited) ? YES : NO;
                fi.depthReversed = handle->depthReversed ? YES : NO;
                fi.motionVectorScaleX = 1.0f;
                fi.motionVectorScaleY = 1.0f;

                // 对输入标量做有限性与范围防护，避免异常帧率/视角参数触发 MetalFX 内部 NaN
                float safeDt = (isFiniteFloat(deltaTime) && deltaTime > 1e-5f && deltaTime < 1.0f)
                        ? deltaTime : (1.0f / 60.0f);
                float safeNear = (isFiniteFloat(nearPlane) && nearPlane > 1e-4f) ? nearPlane : 0.05f;
                float safeFar = (isFiniteFloat(farPlane) && farPlane > safeNear + 1.0f) ? farPlane : 1024.0f;
                float safeFov = (isFiniteFloat(fovDeg) && fovDeg > 5.0f && fovDeg < 175.0f) ? fovDeg : 70.0f;
                float safeAspect = (isFiniteFloat(aspect) && aspect > 0.1f && aspect < 10.0f) ? aspect : 1.6f;

                fi.deltaTime = safeDt;
                fi.nearPlane = safeNear;
                fi.farPlane = safeFar;
                fi.fieldOfView = safeFov;
                fi.aspectRatio = safeAspect;
                fi.jitterOffsetX = isFiniteFloat(jitterX) ? jitterX : 0.0f;
                fi.jitterOffsetY = isFiniteFloat(jitterY) ? jitterY : 0.0f;
                fi.shouldResetHistory = (resetHistory == JNI_TRUE) ? YES : NO;

                if (@available(macOS 27.0, *)) {
                    simd_float4x4 w2v = matrix_identity_float4x4;
                    simd_float4x4 v2c = matrix_identity_float4x4;
                    if (worldToView16 != nullptr && env->GetArrayLength(worldToView16) >= 16) {
                        jfloat buf[16];
                        env->GetFloatArrayRegion(worldToView16, 0, 16, buf);
                        w2v = loadColumnMajorMat4(buf);
                    }
                    if (viewToClip16 != nullptr && env->GetArrayLength(viewToClip16) >= 16) {
                        jfloat buf[16];
                        env->GetFloatArrayRegion(viewToClip16, 0, 16, buf);
                        v2c = loadColumnMajorMat4(buf);
                    }
                    fi.worldToViewMatrix = w2v;
                    fi.viewToClipMatrix = v2c;
                }

                // 在借用的 MoltenVK 队列上创建命令缓冲：先等待 Vulkan 写入完成，再编码插值，最后发信号唤醒 Vulkan Blit
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (cb == nil) {
                    return JNI_FALSE;
                }
                cb.label = @"XiaoAi MetalFX Frame Interpolate";

                if (sharedEvent != nil && waitValue > 0) {
                    [cb encodeWaitForEvent:sharedEvent value:static_cast<uint64_t>(waitValue)];
                }

                [fi encodeToCommandBuffer:cb];

                if (sharedEvent != nil && signalValue > 0) {
                    [cb encodeSignalEvent:sharedEvent value:static_cast<uint64_t>(signalValue)];
                }

                // 按值捕获 shared_ptr<atomic<float>>，即使句柄在 GPU 执行期间被销毁也绝无悬空指针风险
                std::shared_ptr<std::atomic<float>> gpuMsRef = handle->lastGpuMs;
                [cb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
                    if (completedCb.status == MTLCommandBufferStatusError) {
                        std::fprintf(stderr, "[XiaoAiMetalFX] 命令缓冲执行出错: %s\n",
                                     completedCb.error ? completedCb.error.localizedDescription.UTF8String : "unknown");
                        return;
                    }
                    CFTimeInterval start = completedCb.GPUStartTime;
                    CFTimeInterval end = completedCb.GPUEndTime;
                    if (end > start && start > 0.0) {
                        gpuMsRef->store(static_cast<float>((end - start) * 1000.0), std::memory_order_relaxed);
                    }
                }];

                [cb commit];
                return JNI_TRUE;
            } @catch (NSException* ex) {
                std::fprintf(stderr, "[XiaoAiMetalFX] nativeEncodeInterpolate 捕获异常: %s\n",
                             ex.reason ? ex.reason.UTF8String : "unknown");
                return JNI_FALSE;
            }
        }
        return JNI_FALSE;
    }
}

JNIEXPORT jfloat JNICALL
Java_com_xiaoai_metalfx_nativebridge_MetalFxNative_nativeGetLastGpuMs(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong interpPtr) {
    if (interpPtr == 0) {
        return 0.0f;
    }
    auto* handle = reinterpret_cast<XiaoAiInterpolatorHandle*>(static_cast<uintptr_t>(interpPtr));
    return handle->lastGpuMs ? handle->lastGpuMs->load(std::memory_order_relaxed) : 0.0f;
}

JNIEXPORT void JNICALL
Java_com_xiaoai_metalfx_nativebridge_MetalFxNative_nativeDestroyInterpolator(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong interpPtr) {
    if (interpPtr == 0) {
        return;
    }
    @autoreleasepool {
        auto* handle = reinterpret_cast<XiaoAiInterpolatorHandle*>(static_cast<uintptr_t>(interpPtr));
        if (@available(macOS 26.0, *)) {
            if (handle->interpolator != nil) {
                // 主动解除全部借用纹理的强引用，便于 Vulkan 侧立即安全回收旧分辨率图像
                handle->interpolator.prevColorTexture = nil;
                handle->interpolator.colorTexture = nil;
                handle->interpolator.depthTexture = nil;
                handle->interpolator.motionTexture = nil;
                handle->interpolator.uiTexture = nil;
                handle->interpolator.outputTexture = nil;
                handle->interpolator = nil;
            }
        }
        delete handle;
    }
}

} // extern "C"
