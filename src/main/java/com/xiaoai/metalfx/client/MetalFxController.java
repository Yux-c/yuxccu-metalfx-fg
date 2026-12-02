package com.xiaoai.metalfx.client;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.device.GpuSurface;
import com.mojang.renderpearl.api.device.SurfaceException;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.api.CommandEncoderBackend;
import com.mojang.renderpearl.backend.api.GpuDeviceBackend;
import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanConst;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuSurface;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;
import com.mojang.renderpearl.frontend.FrontendGpuSurface;
import com.xiaoai.metalfx.bridge.VitrailVoxyMatrixBridge;
import com.xiaoai.metalfx.bridge.VitrailVoxyMatrixBridge.ExtractedFrame;
import com.xiaoai.metalfx.client.MetalFxConfig.FgScalePreset;
import com.xiaoai.metalfx.mixin.AccessorFrontendGpuDevice;
import com.xiaoai.metalfx.mixin.AccessorFrontendGpuSurface;
import com.xiaoai.metalfx.mixin.AccessorVulkanCommandEncoder;
import com.xiaoai.metalfx.mixin.AccessorVulkanGpuSurface;
import com.xiaoai.metalfx.nativebridge.MetalFxNative;
import com.xiaoai.metalfx.vulkan.VulkanMetalFxPipeline;
import com.xiaoai.metalfx.vulkan.VulkanMetalFxPipeline.FrameParams;
import com.xiaoai.metalfx.vulkan.VulkanMetalFxPipeline.MotionParams;
import it.unimi.dsi.fastutil.longs.LongList;
import net.minecraft.client.Minecraft;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * MetalFX 2x 帧生成（{@code MTLFXFrameInterpolator}）统一协调器（v1.0.0）：
 * <ul>
 *   <li>在世界渲染完成、GUI 绘制之前零额外提交地捕获纯净世界帧并生成深度/运动矢量（自动兼容原版、Vitrail 光影与 Voxy 512c 远景）；</li>
 *   <li>在每真实帧唯一的 {@code encoder.submit()} 之前录制 {@code realCopyImages[3]} 纯 DMA 备份与 {@code flip_blit.comp} UI 捕获；</li>
 *   <li>紧随主提交后通过 {@code vkQueueSubmit2KHR} 直写交换链完成 Present #1（插值帧 N-0.5）与 Present #2（满分辨率真实帧 N）。</li>
 * </ul>
 */
public final class MetalFxController {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Ctrl");

    private static final VitrailVoxyMatrixBridge MATRIX_BRIDGE = new VitrailVoxyMatrixBridge();
    private static final ExtractedFrame EXTRACTED = new ExtractedFrame();
    private static final MotionParams MOTION_PARAMS = new MotionParams();
    private static final FrameParams FRAME_PARAMS = new FrameParams();

    // 复用的 16 元素列主序矩阵数组，避免每帧产生 GC 垃圾
    private static final float[] MAT_CURR_INV_VP = new float[16];
    private static final float[] MAT_CURR_VP = new float[16];
    private static final float[] MAT_PREV_VP = new float[16];
    private static final float[] MAT_VX_CURR_INV_VP = new float[16];
    private static final float[] MAT_VX_PREV_VP = new float[16];

    private static VulkanMetalFxPipeline pipeline;
    private static boolean pipelineInitAttempted = false;

    // 跨阶段帧状态：世界捕获标记、上一帧世界历史标记、主提交后双呈现标记与历史重置标记
    private static boolean capturedWorldThisFrame = false;
    private static boolean hasValidWorldHistory = false;
    private static boolean pendingDoublePresent = false;
    private static GpuTextureView pendingFallbackColorView = null;
    private static volatile boolean pendingHistoryReset = true;
    private static long lastCaptureNanos = 0L;

    private MetalFxController() {
    }

    /** 供帧生成热键（< / >）/暂停菜单/异常恢复调用，强制下一游戏帧重置帧生成插值历史 */
    public static void requestHistoryReset() {
        pendingHistoryReset = true;
        hasValidWorldHistory = false;
        MATRIX_BRIDGE.resetHistoryState();
        if (pipeline != null) {
            pipeline.invalidateHistory();
        }
    }

    /** 查询当前是否存在激活中的 Vitrail 光影包（含首帧尚未写出 depthtex0 的阶段） */
    public static boolean isVitrailPackActive() {
        return MATRIX_BRIDGE.isVitrailPackActive();
    }

    /** 查询当前是否由 Vitrail PackDepth.scene() 提供世界深度 */
    public static boolean isVitrailDepthActive() {
        return MATRIX_BRIDGE.isVitrailPackDepthActive();
    }

    /**
     * 在世界渲染完毕、HUD/GUI 尚未绘制前调用：
     * 零额外队列提交地录制世界颜色、深度合并与运动矢量计算着色器。
     */
    public static void onAfterWorldRender(Minecraft mc, RenderTarget mainRenderTarget) {
        capturedWorldThisFrame = false;

        boolean hasOpenScreen = mc != null && mc.gui != null && mc.gui.screen() != null;
        if (mc == null || mc.level == null || hasOpenScreen || mainRenderTarget == null) {
            if (hasValidWorldHistory) {
                requestHistoryReset();
            }
            return;
        }

        if (!MetalFxConfig.isEnabled()) {
            if (hasValidWorldHistory) {
                requestHistoryReset();
            }
            return;
        }

        VulkanMetalFxPipeline pipe = ensurePipeline();
        if (pipe == null || !pipe.isSupported()) {
            return;
        }

        GpuTexture mainColorRaw = mainRenderTarget.getColorTexture();
        GpuTextureView mainColorViewRaw = mainRenderTarget.getColorTextureView();
        if (!(mainColorRaw instanceof VulkanGpuTexture mainColorTex)
                || mainColorTex.isClosed()
                || !(mainColorViewRaw instanceof VulkanGpuTextureView mainColorVkView)
                || mainColorVkView.vkImageView() == 0L) {
            return;
        }

        // 提取 Vitrail / Voxy / 原版深度视图与重投影矩阵
        if (!MATRIX_BRIDGE.extract(mc, mainRenderTarget, EXTRACTED)) {
            requestHistoryReset();
            return;
        }

        int outW = mainColorTex.getWidth(0);
        int outH = mainColorTex.getHeight(0);
        int inW = EXTRACTED.vanillaDepthW;
        int inH = EXTRACTED.vanillaDepthH;
        if (outW <= 0 || outH <= 0 || inW <= 0 || inH <= 0) {
            return;
        }

        // 按当前 < / > 5 档预设读取缩放比例（防御性二次校验 OFF，杜绝多线程切换瞬间 scale==0）
        FgScalePreset preset = MetalFxConfig.getScalePreset();
        if (preset.isOff()) {
            if (hasValidWorldHistory) {
                requestHistoryReset();
            }
            return;
        }
        int fgOutW = computeFgTargetDim(outW, preset.scale());
        int fgOutH = computeFgTargetDim(outH, preset.scale());
        // 75% 精确 1:1 对齐：若缩放目标与深度分辨率（如 Vitrail 75% 2268×1423）相差 <= 2 像素，直接对齐消除 1px 竖向模糊并解锁融合单 Pass 捕获
        if (Math.abs(fgOutW - inW) <= 2 && Math.abs(fgOutH - inH) <= 2 && inW <= outW && inH <= outH) {
            fgOutW = inW;
            fgOutH = inH;
        }

        int mainVkFormat = VulkanConst.toVk(mainColorTex.getFormat());
        if (!pipe.ensureResources(inW, inH, fgOutW, fgOutH, outW, outH, mainVkFormat) || !pipe.isReady()) {
            MetalFxConfig.setUnavailableReason("MetalFX 管线资源初始化失败");
            requestHistoryReset();
            return;
        }
        MetalFxConfig.setActiveFgResolution(pipe.getCurrentFgOutWidth(), pipe.getCurrentFgOutHeight());

        VulkanCommandEncoder vkEncoder = unwrapVulkanEncoder(RenderSystem.tryGetDevice());
        if (vkEncoder == null) {
            return;
        }
        VkCommandBuffer cb = ((AccessorVulkanCommandEncoder) vkEncoder).xiaoai$commandBuffer();
        if (cb == null) {
            return;
        }

        populateMotionAndFrameParams(outW, outH);

        try {
            pipe.recordAfterWorldCapture(
                    cb,
                    mainColorTex.vkImage(),
                    mainColorVkView.vkImageView(),
                    outW,
                    outH,
                    EXTRACTED.vanillaDepthVkView,
                    inW,
                    inH,
                    EXTRACTED.vanillaDepthReversed,
                    EXTRACTED.hasVoxy ? EXTRACTED.voxyDepthVkView : 0L,
                    EXTRACTED.voxyDepthW,
                    EXTRACTED.voxyDepthH,
                    MOTION_PARAMS
            );
            capturedWorldThisFrame = true;
            MetalFxConfig.setActiveDepthSource(EXTRACTED.depthSourceLabel);
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 录制世界捕获与运动矢量计算失败，本帧回退单帧呈现: {}", t.getMessage());
            requestHistoryReset();
        }
    }

    /**
     * 拦截 {@code Minecraft.renderFrame} 中的 {@code windowSurface.blitFromTexture(encoder, mainColorView)}：
     * <ul>
     *   <li>若开启帧生成且具备有效历史与合法 Vulkan 交换链状态：调用 {@code prepareUiCaptureAndSignal}
     *       在单次主提交内完成 {@code mainColor -> realCopyImages[slot]} 纯 DMA 拷贝与 {@code flip_blit.comp} UI 捕获，
     *       跳过原版 Blit，交由主 {@code encoder.submit()} 后的 {@link #onAfterMainSubmit} 完成直写双呈现；</li>
     *   <li>其余情况零额外提交直接透传原版单帧呈现。</li>
     * </ul>
     */
    public static void handleSwapchainBlit(
            GpuSurface windowSurface,
            CommandEncoder encoder,
            GpuTextureView mainColorView,
            Operation<Void> originalBlit
    ) {
        pendingDoublePresent = false;
        pendingFallbackColorView = null;

        Minecraft mc = Minecraft.getInstance();
        boolean hasOpenScreen = mc != null && mc.gui != null && mc.gui.screen() != null;
        boolean canRunFg = capturedWorldThisFrame
                && MetalFxConfig.isEnabled()
                && pipeline != null
                && pipeline.isReady()
                && mc != null
                && mc.level != null
                && !hasOpenScreen
                && windowSurface != null
                && windowSurface.isAcquired();
        capturedWorldThisFrame = false;

        if (!canRunFg) {
            originalBlit.call(windowSurface, encoder, mainColorView);
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        // 首帧或历史重置帧：原样单帧呈现，同时将本帧世界色推进为下一帧的 prevWorldColor
        if (FRAME_PARAMS.resetHistory || !hasValidWorldHistory) {
            originalBlit.call(windowSurface, encoder, mainColorView);
            pipeline.swapWorldHistory();
            hasValidWorldHistory = true;
            pendingHistoryReset = false;
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        VulkanCommandEncoder vkEncoder = unwrapVulkanEncoder(encoder);
        GpuTexture mainColorRaw = mainColorView != null ? mainColorView.texture() : null;
        if (!(mainColorRaw instanceof VulkanGpuTexture mainColorTex)
                || mainColorTex.isClosed()
                || !(mainColorView instanceof VulkanGpuTextureView mainColorVkView)
                || mainColorVkView.vkImageView() == 0L
                || vkEncoder == null
                || !hasValidSwapchainState(windowSurface)) {
            originalBlit.call(windowSurface, encoder, mainColorView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        int outW = mainColorTex.getWidth(0);
        int outH = mainColorTex.getHeight(0);
        boolean prepared = false;
        try {
            // 在单次主提交内录制 mainColor DMA 备份 + flip_blit.comp UI 捕获与 waitVal 信号，严禁额外调用 encoder.submit()
            prepared = pipeline.prepareUiCaptureAndSignal(
                    vkEncoder, mainColorTex.vkImage(), mainColorVkView.vkImageView(), outW, outH
            );
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 录制 UI 捕获与时间轴信号异常，本帧回退单帧呈现: {}", t.getMessage());
        }

        if (!prepared) {
            originalBlit.call(windowSurface, encoder, mainColorView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        // 跳过原版 blitFromTexture，等待 Minecraft.renderFrame 执行唯一一次 encoder.submit() 后由 onAfterMainSubmit 接管双呈现
        pendingDoublePresent = true;
        pendingFallbackColorView = mainColorView;
    }

    /**
     * 紧随 {@code Minecraft.renderFrame} 唯一一次 {@code encoder.submit()} 之后调用：
     * 派发 MetalFX 插值并通过 {@code vkQueueSubmit2KHR} 直写交换链完成 Present #1（插值帧 N-0.5）与 Present #2（满分辨率真实帧 N）。
     */
    public static void onAfterMainSubmit(GpuSurface windowSurface) {
        if (!pendingDoublePresent) {
            return;
        }
        pendingDoublePresent = false;
        GpuTextureView fallbackView = pendingFallbackColorView;
        pendingFallbackColorView = null;

        if (pipeline == null || !pipeline.isReady() || windowSurface == null || !windowSurface.isAcquired()) {
            fallbackBlitViaEncoder(windowSurface, fallbackView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        if (!(windowSurface instanceof FrontendGpuSurface)) {
            fallbackBlitViaEncoder(windowSurface, fallbackView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }
        AccessorFrontendGpuSurface frontendSurface = (AccessorFrontendGpuSurface) windowSurface;
        GpuSurfaceBackend backend = frontendSurface.xiaoai$getBackend();
        if (!(backend instanceof VulkanGpuSurface)) {
            fallbackBlitViaEncoder(windowSurface, fallbackView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }
        AccessorVulkanGpuSurface vkSurface = (AccessorVulkanGpuSurface) backend;

        int imgIdx0 = vkSurface.xiaoai$getCurrentImageIndex();
        LongList images0 = vkSurface.xiaoai$getSwapchainImages();
        long[] acqSems0 = vkSurface.xiaoai$getAcquireSemaphores();
        long[] presSems0 = vkSurface.xiaoai$getPresentSemaphores();
        int curAcq0 = vkSurface.xiaoai$getCurrentAcquireSemaphore();
        int swapW0 = vkSurface.xiaoai$getSwapchainWidth();
        int swapH0 = vkSurface.xiaoai$getSwapchainHeight();

        if (imgIdx0 < 0 || images0 == null || imgIdx0 >= images0.size()
                || acqSems0 == null || curAcq0 < 0 || curAcq0 >= acqSems0.length
                || presSems0 == null || imgIdx0 >= presSems0.length
                || swapW0 <= 0 || swapH0 <= 0) {
            fallbackBlitViaEncoder(windowSurface, fallbackView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        long swapImg0 = images0.getLong(imgIdx0);
        long acqSem0 = acqSems0[curAcq0];
        long presSem0 = presSems0[imgIdx0];

        boolean ok = false;
        boolean threwOnFirst = false;
        try {
            // 派发 MetalFX 插值并将结果直写交换链图像 0；若 MetalFX 编码失败，管线内部会直写满分辨率真实帧回退到图像 0
            ok = pipeline.dispatchMetalFxAndPresentFirst(swapImg0, swapW0, swapH0, acqSem0, presSem0, FRAME_PARAMS);
        } catch (Throwable t) {
            threwOnFirst = true;
            LOGGER.warn("[XiaoAiMetalFX] dispatchMetalFxAndPresentFirst 异常: {}", t.getMessage());
        }

        if (threwOnFirst) {
            // 异常中断时图像 0 可能尚未被写入，走原版编码器兜底 Blit 以避免 present() 信号量未触发
            fallbackBlitViaEncoder(windowSurface, fallbackView);
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        // 同步 RenderPearl 前端校验标记，允许后续 windowSurface.present() 通过 hasBlittedTexture 检查
        frontendSurface.xiaoai$setHasBlittedTexture(true);

        if (!ok) {
            // 回退路径已将真实帧 N 写入图像 0 且保持 isAcquired()==true，交由原版 renderFrame 末尾直接 present()
            requestHistoryReset();
            MetalFxConfig.recordPresentStats(1, 0.0f, false);
            return;
        }

        // Present #1：提交插值帧 N-0.5 到显示队列
        windowSurface.present();

        // Present #2：重新获取下一张交换链图像并直写满分辨率真实帧 N（随后由原版 renderFrame 末尾执行 present()）
        int presentedFrames = 1;
        if (!windowSurface.isSuboptimal()) {
            try {
                windowSurface.acquireNextTexture();
                if (windowSurface.isAcquired() && !vkSurface.xiaoai$isSwapchainOutOfDate()) {
                    int imgIdx1 = vkSurface.xiaoai$getCurrentImageIndex();
                    LongList images1 = vkSurface.xiaoai$getSwapchainImages();
                    long[] acqSems1 = vkSurface.xiaoai$getAcquireSemaphores();
                    long[] presSems1 = vkSurface.xiaoai$getPresentSemaphores();
                    int curAcq1 = vkSurface.xiaoai$getCurrentAcquireSemaphore();
                    int swapW1 = vkSurface.xiaoai$getSwapchainWidth();
                    int swapH1 = vkSurface.xiaoai$getSwapchainHeight();

                    if (imgIdx1 >= 0 && images1 != null && imgIdx1 < images1.size()
                            && acqSems1 != null && curAcq1 >= 0 && curAcq1 < acqSems1.length
                            && presSems1 != null && imgIdx1 < presSems1.length
                            && swapW1 > 0 && swapH1 > 0) {
                        long swapImg1 = images1.getLong(imgIdx1);
                        long acqSem1 = acqSems1[curAcq1];
                        long presSem1 = presSems1[imgIdx1];
                        if (pipeline.submitDirectRealFramePresent(swapImg1, swapW1, swapH1, acqSem1, presSem1)) {
                            frontendSurface.xiaoai$setHasBlittedTexture(true);
                            presentedFrames = 2;
                        } else {
                            // 直写第二呈现失败但图像已获取：用原版编码器兜底写入真实帧，防止 renderFrame 末尾 present() 触发未 Blit 异常
                            pipeline.markSinglePresentSlotDone();
                            fallbackBlitViaEncoder(windowSurface, fallbackView);
                            presentedFrames = 2;
                            requestHistoryReset();
                        }
                    } else {
                        pipeline.markSinglePresentSlotDone();
                        fallbackBlitViaEncoder(windowSurface, fallbackView);
                        requestHistoryReset();
                    }
                } else {
                    pipeline.markSinglePresentSlotDone();
                    requestHistoryReset();
                }
            } catch (SurfaceException | IllegalStateException e) {
                // 窗口缩放、全屏切换或交换链过期时优雅降级，由下一帧自动重建交换链，绝不崩溃
                LOGGER.debug("[XiaoAiMetalFX] 第二次获取交换链图像时表面状态变更，本帧跳过第二呈现并重置历史: {}", e.getMessage());
                pipeline.markSinglePresentSlotDone();
                requestHistoryReset();
            }
        } else {
            // 交换链已处于 suboptimal 状态，交还给原版下一帧重建
            pipeline.markSinglePresentSlotDone();
            requestHistoryReset();
        }

        pipeline.swapWorldHistory();
        MetalFxConfig.recordPresentStats(presentedFrames, pipeline.getLastGpuMs(), presentedFrames == 2);
    }

    /** 客户端退出时释放全部 Vulkan/MetalFX 原生句柄 */
    public static void shutdown() {
        pendingDoublePresent = false;
        pendingFallbackColorView = null;
        capturedWorldThisFrame = false;
        hasValidWorldHistory = false;

        if (pipeline != null) {
            try {
                pipeline.close();
            } catch (Throwable ignored) {
            }
            pipeline = null;
        }
        pipelineInitAttempted = false;
    }

    private static int computeFgTargetDim(int fullDim, float scale) {
        return Math.min(fullDim, Math.max(64, (Math.round(fullDim * scale) + 1) & ~1));
    }

    private static void populateMotionAndFrameParams(int outW, int outH) {
        EXTRACTED.currInvViewProj.get(MAT_CURR_INV_VP);
        EXTRACTED.currViewProj.get(MAT_CURR_VP);
        EXTRACTED.prevViewProj.get(MAT_PREV_VP);
        MOTION_PARAMS.currInvViewProj = MAT_CURR_INV_VP;
        MOTION_PARAMS.currViewProj = MAT_CURR_VP;
        MOTION_PARAMS.prevViewProj = MAT_PREV_VP;

        if (EXTRACTED.hasVoxy) {
            EXTRACTED.vxCurrInvViewProj.get(MAT_VX_CURR_INV_VP);
            EXTRACTED.vxPrevViewProj.get(MAT_VX_PREV_VP);
            MOTION_PARAMS.vxCurrInvViewProj = MAT_VX_CURR_INV_VP;
            MOTION_PARAMS.vxPrevViewProj = MAT_VX_PREV_VP;
        } else {
            MOTION_PARAMS.vxCurrInvViewProj = null;
            MOTION_PARAMS.vxPrevViewProj = null;
        }

        MOTION_PARAMS.camDeltaX = EXTRACTED.camDeltaX;
        MOTION_PARAMS.camDeltaY = EXTRACTED.camDeltaY;
        MOTION_PARAMS.camDeltaZ = EXTRACTED.camDeltaZ;
        MOTION_PARAMS.playerDeltaX = EXTRACTED.playerDeltaX;
        MOTION_PARAMS.playerDeltaY = EXTRACTED.playerDeltaY;
        MOTION_PARAMS.playerDeltaZ = EXTRACTED.playerDeltaZ;
        MOTION_PARAMS.hasPlayerAabb = EXTRACTED.hasPlayerAabb;
        MOTION_PARAMS.playerAabbMinX = EXTRACTED.playerAabbMinX;
        MOTION_PARAMS.playerAabbMinY = EXTRACTED.playerAabbMinY;
        MOTION_PARAMS.playerAabbMinZ = EXTRACTED.playerAabbMinZ;
        MOTION_PARAMS.playerAabbMaxX = EXTRACTED.playerAabbMaxX;
        MOTION_PARAMS.playerAabbMaxY = EXTRACTED.playerAabbMaxY;
        MOTION_PARAMS.playerAabbMaxZ = EXTRACTED.playerAabbMaxZ;
        MOTION_PARAMS.hasVoxy = EXTRACTED.hasVoxy;
        MOTION_PARAMS.isFirstPerson = EXTRACTED.isFirstPerson;
        MOTION_PARAMS.handDepthThreshold = EXTRACTED.handDepthThreshold;
        MOTION_PARAMS.vanillaClipOpenGL = EXTRACTED.vanillaClipOpenGL;
        MOTION_PARAMS.voxyClipOpenGL = true;
        MOTION_PARAMS.nearPlane = EXTRACTED.nearPlane;
        MOTION_PARAMS.farPlane = EXTRACTED.farPlane;

        // 计算真实帧时间间隔（秒），钳制至合理区间防止卡顿后异常外推
        long nowNanos = System.nanoTime();
        float dt = (lastCaptureNanos > 0L)
                ? (float) ((nowNanos - lastCaptureNanos) * 1.0e-9)
                : (1.0f / 60.0f);
        lastCaptureNanos = nowNanos;
        if (!Float.isFinite(dt) || dt < 0.001f || dt > 0.25f) {
            dt = 1.0f / 60.0f;
        }

        boolean resetThisFrame = pendingHistoryReset || EXTRACTED.shouldResetHistory || !hasValidWorldHistory;
        FRAME_PARAMS.deltaTime = dt;
        FRAME_PARAMS.nearPlane = EXTRACTED.nearPlane;
        FRAME_PARAMS.farPlane = EXTRACTED.farPlane;
        FRAME_PARAMS.fovDeg = EXTRACTED.fovDeg;
        FRAME_PARAMS.aspect = (float) outW / (float) outH;
        FRAME_PARAMS.jitterX = EXTRACTED.jitterX;
        FRAME_PARAMS.jitterY = EXTRACTED.jitterY;
        FRAME_PARAMS.worldToView16 = EXTRACTED.worldToView16;
        FRAME_PARAMS.viewToClip16 = EXTRACTED.viewToClip16;
        FRAME_PARAMS.resetHistory = resetThisFrame;
    }

    /** 仅用于极端异常路径：若交换链图像已获取但直写提交失败，经由原版编码器补写一次真实帧以维持呈现状态机一致 */
    private static void fallbackBlitViaEncoder(GpuSurface windowSurface, GpuTextureView colorView) {
        if (windowSurface == null || !windowSurface.isAcquired() || colorView == null) {
            return;
        }
        try {
            GpuDevice dev = RenderSystem.tryGetDevice();
            if (dev == null) {
                return;
            }
            CommandEncoder enc = dev.createCommandEncoder();
            windowSurface.blitFromTexture(enc, colorView);
            enc.submit();
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 兜底编码器回退 Blit 失败: {}", t.getMessage());
        }
    }

    private static boolean hasValidSwapchainState(GpuSurface windowSurface) {
        if (!(windowSurface instanceof FrontendGpuSurface)) {
            return false;
        }
        GpuSurfaceBackend backend = ((AccessorFrontendGpuSurface) windowSurface).xiaoai$getBackend();
        if (!(backend instanceof VulkanGpuSurface)) {
            return false;
        }
        AccessorVulkanGpuSurface vkSurface = (AccessorVulkanGpuSurface) backend;
        if (vkSurface.xiaoai$isSwapchainOutOfDate()) {
            return false;
        }
        int imgIdx = vkSurface.xiaoai$getCurrentImageIndex();
        LongList images = vkSurface.xiaoai$getSwapchainImages();
        long[] acqSems = vkSurface.xiaoai$getAcquireSemaphores();
        long[] presSems = vkSurface.xiaoai$getPresentSemaphores();
        int curAcq = vkSurface.xiaoai$getCurrentAcquireSemaphore();
        return imgIdx >= 0
                && images != null && imgIdx < images.size()
                && acqSems != null && curAcq >= 0 && curAcq < acqSems.length
                && presSems != null && imgIdx < presSems.length
                && vkSurface.xiaoai$getSwapchainWidth() > 0
                && vkSurface.xiaoai$getSwapchainHeight() > 0;
    }

    private static VulkanMetalFxPipeline ensurePipeline() {
        if (pipeline != null) {
            return pipeline;
        }
        if (pipelineInitAttempted) {
            return null;
        }
        pipelineInitAttempted = true;

        if (!MetalFxNative.isLoaded()) {
            MetalFxConfig.setUnavailableReason("原生 MetalFX 库未加载");
            return null;
        }
        if (!VulkanMetalFxPipeline.isDeviceMetalObjectsEnabled()) {
            if (MetalFxConfig.getUnavailableReason() == null) {
                MetalFxConfig.setUnavailableReason("VK_EXT_metal_objects 未启用");
            }
            return null;
        }

        GpuDevice gpuDevice = RenderSystem.tryGetDevice();
        if (!(gpuDevice instanceof FrontendGpuDevice)) {
            MetalFxConfig.setUnavailableReason("非 RenderPearl Vulkan 前端设备");
            return null;
        }
        GpuDeviceBackend backend = ((AccessorFrontendGpuDevice) gpuDevice).xiaoai$getBackend();
        if (!(backend instanceof VulkanDevice vkDevice)) {
            MetalFxConfig.setUnavailableReason("非 Vulkan 渲染后端");
            return null;
        }

        try {
            VulkanMetalFxPipeline created = new VulkanMetalFxPipeline(vkDevice);
            if (!created.isSupported()) {
                created.close();
                MetalFxConfig.setUnavailableReason("当前硬件/系统不支持 MTLFXFrameInterpolator");
                return null;
            }
            pipeline = created;
            MetalFxConfig.setUnavailableReason(null);
            LOGGER.info("[XiaoAiMetalFX] v1.0.0 2x 帧生成管线初始化成功（默认档位 {}，支持原版 + Vitrail + Voxy 512c）",
                    MetalFxConfig.getScalePreset().displayName());
            return pipeline;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 初始化 VulkanMetalFxPipeline 失败，2x 帧生成已禁用: {}", t.getMessage());
            MetalFxConfig.setUnavailableReason("管线初始化异常");
            return null;
        }
    }

    private static VulkanCommandEncoder unwrapVulkanEncoder(GpuDevice device) {
        if (device == null) {
            return null;
        }
        return unwrapVulkanEncoder(device.createCommandEncoder());
    }

    private static VulkanCommandEncoder unwrapVulkanEncoder(CommandEncoder encoder) {
        if (encoder instanceof FrontendCommandEncoder frontend) {
            CommandEncoderBackend backend = frontend.backend();
            if (backend instanceof VulkanCommandEncoder vkEncoder) {
                return vkEncoder;
            }
        }
        return null;
    }
}
