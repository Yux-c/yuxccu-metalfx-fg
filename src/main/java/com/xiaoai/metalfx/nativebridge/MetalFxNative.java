package com.xiaoai.metalfx.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Apple Silicon 原生 MetalFX（{@code MTLFXFrameInterpolator}）JNI 桥接层。
 * 负责安全提取并加载 JAR 内嵌的 macOS arm64 动态库 {@code libxiaoai_metalfx.dylib}，
 * 并向 Vulkan 管线层暴露零拷贝 {@code MTLTexture} / {@code MTLSharedEvent} 2x 帧插值原语。
 */
public final class MetalFxNative {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Native");

    /** 标准 Apple Metal 像素格式枚举值（严格对应 MTLPixelFormat） */
    public static final int MTL_PIXEL_FORMAT_RGBA8_UNORM = 70;
    public static final int MTL_PIXEL_FORMAT_BGRA8_UNORM = 80;
    public static final int MTL_PIXEL_FORMAT_R32_FLOAT = 55;
    public static final int MTL_PIXEL_FORMAT_RG16_FLOAT = 65;

    private static final String RESOURCE_PATH = "/natives/macos-arm64/libxiaoai_metalfx.dylib";

    private static volatile boolean attemptedLoad = false;
    private static volatile boolean loaded = false;

    static {
        // 类初始化时自动尝试加载原生库，避免调用方直接调用 native 方法时触发 UnsatisfiedLinkError
        isLoaded();
    }

    private MetalFxNative() {}

    /**
     * 检查并按需加载原生 macOS arm64 MetalFX JNI 库。
     * 在非 macOS、非 arm64 或加载失败时安静返回 false，确保绝不拖垮客户端启动。
     */
    public static boolean isLoaded() {
        if (attemptedLoad) {
            return loaded;
        }
        synchronized (MetalFxNative.class) {
            if (attemptedLoad) {
                return loaded;
            }
            attemptedLoad = true;
            if (!isMacOsArm64()) {
                LOGGER.info("[XiaoAiMetalFX] 非 macOS arm64 平台，跳过原生 MetalFX 动态库加载");
                return false;
            }
            loaded = loadBundledLibrary();
            return loaded;
        }
    }

    private static boolean isMacOsArm64() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        return os.contains("mac") && (arch.equals("aarch64") || arch.equals("arm64"));
    }

    private static boolean loadBundledLibrary() {
        // 支持开发/测试时通过系统属性直接指向本地 dylib，便于离线回归验证
        String overridePath = System.getProperty("xiaoai.metalfx.libpath");
        if (overridePath != null && !overridePath.isBlank()) {
            try {
                System.load(overridePath);
                LOGGER.info("[XiaoAiMetalFX] 已通过自定义路径加载原生库: {}", overridePath);
                return true;
            } catch (Throwable t) {
                LOGGER.warn("[XiaoAiMetalFX] 加载自定义原生库失败 ({}): {}", overridePath, t.getMessage());
            }
        }

        try (InputStream in = MetalFxNative.class.getResourceAsStream(RESOURCE_PATH)) {
            if (in == null) {
                LOGGER.warn("[XiaoAiMetalFX] 未找到内嵌原生库资源: {}", RESOURCE_PATH);
                return false;
            }
            Path tempLib = Files.createTempFile("libxiaoai_metalfx_", ".dylib");
            tempLib.toFile().deleteOnExit();
            Files.copy(in, tempLib, StandardCopyOption.REPLACE_EXISTING);
            System.load(tempLib.toAbsolutePath().toString());
            LOGGER.info("[XiaoAiMetalFX] 成功加载 Apple Silicon 原生 MetalFX 动态库");
            return true;
        } catch (IOException | UnsatisfiedLinkError | SecurityException e) {
            LOGGER.warn("[XiaoAiMetalFX] 提取或加载原生 MetalFX 动态库失败，将安全禁用帧生成: {}", e.getMessage());
            return false;
        }
    }

    /** 查询指定 id<MTLDevice> 是否支持 MTLFXFrameInterpolator（需要 Apple Silicon + macOS 26.0+） */
    public static native boolean nativeIsSupported(long mtlDevicePtr);

    /**
     * 在给定 id<MTLDevice> 上创建独立的 MTLFXFrameInterpolator 实例。
     * 返回非零原生句柄；若系统版本不足、格式不兼容或硬件不支持则返回 0。
     */
    public static native long nativeCreateInterpolator(
            long mtlDevicePtr,
            int inW,
            int inH,
            int outW,
            int outH,
            int colorMtlFmt,
            int depthMtlFmt,
            int motionMtlFmt,
            int uiMtlFmt,
            int outMtlFmt,
            boolean uiComposited,
            boolean depthReversed
    );

    /**
     * 在借用的 MoltenVK id<MTLCommandQueue> 上编码单帧 2x 帧插值命令：
     * wait(MTLSharedEvent, waitValue) -> MTLFXFrameInterpolator.encodeToCommandBuffer -> signal(MTLSharedEvent, signalValue)。
     */
    public static native boolean nativeEncodeInterpolate(
            long interpPtr,
            long mtlQueuePtr,
            long sharedEventPtr,
            long waitValue,
            long signalValue,
            long prevColorTexPtr,
            long currColorTexPtr,
            long depthTexPtr,
            long motionTexPtr,
            long uiTexPtr,
            long outTexPtr,
            float deltaTime,
            float nearPlane,
            float farPlane,
            float fovDeg,
            float aspect,
            float jitterX,
            float jitterY,
            float[] worldToView16,
            float[] viewToClip16,
            boolean resetHistory
    );

    /** 返回最近一次已完成插值命令缓冲的实测 Apple GPU 耗时（毫秒，线程安全无锁读取） */
    public static native float nativeGetLastGpuMs(long interpPtr);

    /** 释放 MTLFXFrameInterpolator 原生句柄并清空其持有的全部纹理引用 */
    public static native void nativeDestroyInterpolator(long interpPtr);
}
