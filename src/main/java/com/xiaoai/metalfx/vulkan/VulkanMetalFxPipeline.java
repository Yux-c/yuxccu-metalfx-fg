package com.xiaoai.metalfx.vulkan;

import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.xiaoai.metalfx.nativebridge.MetalFxNative;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.EXTMetalObjects;
import org.lwjgl.vulkan.KHRSwapchain;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkCommandBufferSubmitInfo;
import org.lwjgl.vulkan.VkCommandPoolCreateInfo;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkExportMetalCommandQueueInfoEXT;
import org.lwjgl.vulkan.VkExportMetalDeviceInfoEXT;
import org.lwjgl.vulkan.VkExportMetalObjectCreateInfoEXT;
import org.lwjgl.vulkan.VkExportMetalObjectsInfoEXT;
import org.lwjgl.vulkan.VkExportMetalSharedEventInfoEXT;
import org.lwjgl.vulkan.VkImageBlit;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryBarrier2;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkSemaphoreCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreSubmitInfo;
import org.lwjgl.vulkan.VkSemaphoreTypeCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreWaitInfo;
import org.lwjgl.vulkan.VkSubmitInfo2;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.LongBuffer;

/**
 * RenderPearl Vulkan（MoltenVK 1.4.2）与 Apple Silicon 原生 MetalFX（{@code MTLFXFrameInterpolator} 2× 帧生成）
 * 零拷贝互联管线（v1.0.0，全覆盖原版 + Vitrail + Voxy 512c）。
 * <p>
 * 核心性能与解耦设计：
 * <ul>
 *   <li><b>单提交零停顿双直呈</b>：每真实帧仅保留 1 次 RenderPearl {@code encoder.submit()}，随后由专属 3 槽直呈命令池通过
 *       {@code vkQueueSubmit2KHR} 直写交换链完成 Present #1（插值帧 N-0.5）与 Present #2（满分辨率真实帧 N）；</li>
 *   <li><b>融合 Compute 捕获</b>：当深度输入与插值输出尺寸一致（50% / 62.5% / 对齐后的 75%）时，
 *       直接在 {@code motion_depth_gen.comp} 内单 Pass 同步输出 {@code depth}/{@code motion}/{@code worldColor}；
 *       UI 捕获与非 1:1 世界色捕获走高速 {@code flip_blit.comp}（~0.089 ms），彻底避开 MoltenVK 高开销 TBDR Blit Pass；</li>
 *   <li><b>3 槽纯 DMA 真实帧快照 ({@code realCopyImages[3]})</b>：在 Frame N 提交内部通过
 *       {@code vkCmdCopyImage}（~0.116 ms）将全分辨率 {@code mainColor} 拷贝至专属环形快照并立即释放 {@code mainColor}，
 *       彻底移除跨帧 {@code mainColor} 信号量等待，令 Frame N+1 与 Present #2 / VSync 完全解耦并行；</li>
 *   <li><b>全套 3 槽环形围栏</b>：严格维护 {@code frameSlotDoneValues[3]} 与 {@code worldColorDoneValues[3]}，
 *       确保异步 {@code mtlQueue} 与双直呈命令池零 UAF、零 WAR/WAW 竞态。</li>
 * </ul>
 */
public final class VulkanMetalFxPipeline implements AutoCloseable {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Pipeline");

    private static final int WORLD_RING_SIZE = 3;
    private static final int FRAME_SLOTS = 3;
    private static final int MIN_SCALED_DIM = 64;
    private static final long TIMELINE_WAIT_TIMEOUT_NS = 2_000_000_000L; // 2 秒安全超时，防止死锁

    private static volatile boolean deviceMetalObjectsEnabled = false;

    private final VulkanDevice device;
    private final VkDevice vkDevice;
    private final VkQueue graphicsQueue;
    private final int graphicsQueueFamily;

    private long mtlDevicePtr = 0L;
    private long mtlQueuePtr = 0L;
    private long timelineSemaphore = VK10.VK_NULL_HANDLE;
    private long sharedEventPtr = 0L;
    private long timelineValue = 0L;
    private long lastSubmittedSignalValue = 0L;

    // 专属 3 槽直呈命令池与双呈现命令缓冲（Present #1 插值帧，Present #2 真实帧）
    private final long[] presentCmdPools = new long[FRAME_SLOTS];
    private final VkCommandBuffer[] presentCb1 = new VkCommandBuffer[FRAME_SLOTS];
    private final VkCommandBuffer[] presentCb2 = new VkCommandBuffer[FRAME_SLOTS];
    // 每个帧槽最近一次 GPU 呈现（含 MetalFX 与 presentCb2）完全结束时的 Timeline 计数值
    private final long[] frameSlotDoneValues = new long[FRAME_SLOTS];
    // 每个世界颜色环形槽最近一次被 MetalFX 读取（作为 currWorld 或 prevWorld）结束时的 Timeline 计数值，防止跨槽 WAR 竞态
    private final long[] worldColorDoneValues = new long[WORLD_RING_SIZE];

    private MotionDepthPass motionDepthPass;

    // 尺寸相关资源（分辨率、预设缩放或主颜色格式变更时安全等待并重建）
    private int curInW = 0;
    private int curInH = 0;
    private int curOutW = 0;
    private int curOutH = 0;
    private int curMainW = 0;
    private int curMainH = 0;
    private int curColorVkFormat = VK10.VK_FORMAT_UNDEFINED;

    private final ExportedMetalImage[] worldColors = new ExportedMetalImage[WORLD_RING_SIZE];
    private final ExportedMetalImage[] depthImages = new ExportedMetalImage[FRAME_SLOTS];
    private final ExportedMetalImage[] motionImages = new ExportedMetalImage[FRAME_SLOTS];
    private final ExportedMetalImage[] uiImages = new ExportedMetalImage[FRAME_SLOTS];
    private final ExportedMetalImage[] interpolatedOuts = new ExportedMetalImage[FRAME_SLOTS];
    // 纯 Vulkan DEVICE_LOCAL 全分辨率真实帧快照（无需 Metal 导出，专供 Present #2 与回退路径直呈）
    private final long[] realCopyImages = new long[FRAME_SLOTS];
    private final long[] realCopyMemories = new long[FRAME_SLOTS];

    private long interpPtr = 0L;

    // 历史与帧槽状态
    private int worldRingHead = 0;
    private int frameSlot = 0;
    private boolean hasValidPrevWorld = false;
    private boolean worldCapturedThisFrame = false;
    private boolean interpolatedThisFrame = false;
    private boolean needsInterpolatorReset = true;

    // 跨 submit() 暂存的本帧 UI 捕获与 Timeline 握手参数
    private boolean uiCapturePrepared = false;
    private long pendingWaitVal = 0L;
    private long pendingSignalVal = 0L;

    private boolean supported = false;
    private boolean closed = false;

    /**
     * 单帧运动矢量与深度合并参数（可变复用对象，零每帧堆分配）。
     */
    public static final class MotionParams {
        /** 当前帧原版 inv(Proj * View)（16 元素列主序，裁剪空间 -> 相机相对世界空间） */
        public float[] currInvViewProj;
        /** 上一帧原版 (Proj * View)（16 元素列主序，上一帧相机相对世界空间 -> 上一帧裁剪空间） */
        public float[] prevViewProj;
        /** 可选：当前帧原版 (Proj * View)，用于 Voxy 远景深度与原版 Reverse-Z 精确无缝衔接 */
        public float[] currViewProj;
        /** 当前帧 Voxy inv(vxProj * vxView)（16 元素列主序，!hasVoxy 时可为 null） */
        public float[] vxCurrInvViewProj;
        /** 上一帧 Voxy (vxProj * vxView)（16 元素列主序，!hasVoxy 时可为 null） */
        public float[] vxPrevViewProj;

        /** 相机世界坐标帧间位移：currCamPos - prevCamPos */
        public float camDeltaX, camDeltaY, camDeltaZ;
        /** 本地玩家世界坐标帧间位移：currPlayerPos - prevPlayerPos（第三人称 YSM 角色去拖影） */
        public float playerDeltaX, playerDeltaY, playerDeltaZ;
        /** 第三人称本地玩家相机相对包围盒下界 */
        public float playerAabbMinX, playerAabbMinY, playerAabbMinZ;
        /** 第三人称本地玩家相机相对包围盒上界 */
        public float playerAabbMaxX, playerAabbMaxY, playerAabbMaxZ;

        public boolean hasVoxy;
        public boolean hasPlayerAabb;
        public boolean isFirstPerson;
        /** 第一人称手持物深度阈值（统一在 Standard-Z [0..1] 空间，0=近 1=远，例如 0.563f） */
        public float handDepthThreshold;

        /** 原版矩阵是否使用 OpenGL [-1,1] 裁剪 Z（false=MC 26.3 Vulkan [0,1]，true=Vitrail OpenGL [-1,1]） */
        public boolean vanillaClipOpenGL = false;
        /** Voxy 矩阵是否使用 OpenGL [-1,1] 裁剪 Z（true=vkxy vxProjGl，false=Vulkan [0,1]） */
        public boolean voxyClipOpenGL = true;

        public float nearPlane = 0.05f;
        public float farPlane = 1024.0f;

        public MotionParams() {
        }
    }

    /**
     * 单帧 MetalFX 插值相机与时间元数据（可变复用对象，零每帧堆分配）。
     */
    public static final class FrameParams {
        /** 与上一真实帧的时间间隔（秒） */
        public float deltaTime;
        public float nearPlane;
        public float farPlane;
        /** 垂直视场角（度） */
        public float fovDeg;
        /** 宽高比（width / height） */
        public float aspect;
        /** TAA/抖动子像素偏移 */
        public float jitterX;
        public float jitterY;
        /** 世界到视图矩阵（16 元素列主序，可为 null -> 单位矩阵） */
        public float[] worldToView16;
        /** 视图到裁剪矩阵（16 元素列主序，Reverse-Z [1..0]，可为 null -> 单位矩阵） */
        public float[] viewToClip16;
        /** 镜头切换/传送/开启首帧时设为 true 以重置历史 */
        public boolean resetHistory;

        public FrameParams() {
        }
    }

    public static boolean isDeviceMetalObjectsEnabled() {
        return deviceMetalObjectsEnabled;
    }

    public static void markDeviceMetalObjectsEnabled(boolean enabled) {
        deviceMetalObjectsEnabled = enabled;
    }

    public VulkanMetalFxPipeline(VulkanDevice device) {
        this.device = device;
        this.vkDevice = (device != null) ? device.vkDevice() : null;
        this.graphicsQueue = (device != null && device.graphicsQueue() != null) ? device.graphicsQueue().vkQueue() : null;
        this.graphicsQueueFamily = (device != null && device.graphicsQueue() != null)
                ? device.graphicsQueue().queueFamilyIndex() : 0;
        if (this.vkDevice == null || this.graphicsQueue == null) {
            return;
        }
        if (!deviceMetalObjectsEnabled) {
            LOGGER.info("[XiaoAiMetalFX] VkDevice 未启用 VK_EXT_metal_objects，管线保持禁用");
            return;
        }
        if (!MetalFxNative.isLoaded()) {
            LOGGER.info("[XiaoAiMetalFX] 原生 MetalFX 动态库未加载，管线保持禁用");
            return;
        }
        this.supported = initDeviceLevelResources();
        if (!this.supported) {
            close();
        }
    }

    private boolean initDeviceLevelResources() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. 导出 id<MTLDevice> 与 id<MTLCommandQueue>（严格使用 .pNext(long address) 链式拼接）
            VkExportMetalCommandQueueInfoEXT queueInfo = VkExportMetalCommandQueueInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(0L)
                    .queue(graphicsQueue);

            VkExportMetalDeviceInfoEXT deviceInfo = VkExportMetalDeviceInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(queueInfo.address());

            VkExportMetalObjectsInfoEXT exportInfo = VkExportMetalObjectsInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(deviceInfo.address());

            EXTMetalObjects.vkExportMetalObjectsEXT(vkDevice, exportInfo);
            mtlDevicePtr = deviceInfo.mtlDevice();
            mtlQueuePtr = queueInfo.mtlCommandQueue();

            if (mtlDevicePtr == 0L || mtlQueuePtr == 0L) {
                LOGGER.warn("[XiaoAiMetalFX] 导出 MTLDevice/MTLCommandQueue 失败 (dev=0x{}, q=0x{})",
                        Long.toHexString(mtlDevicePtr), Long.toHexString(mtlQueuePtr));
                return false;
            }

            if (!MetalFxNative.nativeIsSupported(mtlDevicePtr)) {
                LOGGER.warn("[XiaoAiMetalFX] 当前 Apple GPU 或 macOS 版本不支持 MTLFXFrameInterpolator");
                return false;
            }

            // 2. 创建可导出为 id<MTLSharedEvent> 的 Timeline VkSemaphore（初值 0）
            VkExportMetalObjectCreateInfoEXT exportSemCreate = VkExportMetalObjectCreateInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(0L)
                    .exportObjectType(EXTMetalObjects.VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT);

            VkSemaphoreTypeCreateInfo typeCreate = VkSemaphoreTypeCreateInfo.calloc(stack)
                    .sType$Default()
                    .pNext(exportSemCreate.address())
                    .semaphoreType(VK12.VK_SEMAPHORE_TYPE_TIMELINE)
                    .initialValue(0L);

            VkSemaphoreCreateInfo semCreate = VkSemaphoreCreateInfo.calloc(stack)
                    .sType$Default()
                    .pNext(typeCreate.address());

            LongBuffer pSem = stack.mallocLong(1);
            int res = VK10.vkCreateSemaphore(vkDevice, semCreate, null, pSem);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建可导出 Timeline VkSemaphore 失败 (err={})", res);
                return false;
            }
            timelineSemaphore = pSem.get(0);

            // 3. 导出底层 id<MTLSharedEvent> 供 MetalFX 命令缓冲做 GPU-GPU 零等待同步
            VkExportMetalSharedEventInfoEXT sharedEventInfo = VkExportMetalSharedEventInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(0L)
                    .semaphore(timelineSemaphore);

            VkExportMetalObjectsInfoEXT semExport = VkExportMetalObjectsInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(sharedEventInfo.address());

            EXTMetalObjects.vkExportMetalObjectsEXT(vkDevice, semExport);
            sharedEventPtr = sharedEventInfo.mtlSharedEvent();
            if (sharedEventPtr == 0L) {
                LOGGER.warn("[XiaoAiMetalFX] 导出 id<MTLSharedEvent> 返回空指针");
                return false;
            }

            // 4. 创建 3 槽直呈命令池及双呈现命令缓冲（Present #1 + Present #2）
            for (int i = 0; i < FRAME_SLOTS; i++) {
                VkCommandPoolCreateInfo poolInfo = VkCommandPoolCreateInfo.calloc(stack)
                        .sType$Default()
                        .flags(VK10.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT)
                        .queueFamilyIndex(graphicsQueueFamily);
                LongBuffer pPool = stack.mallocLong(1);
                res = VK10.vkCreateCommandPool(vkDevice, poolInfo, null, pPool);
                if (res != VK10.VK_SUCCESS) {
                    LOGGER.warn("[XiaoAiMetalFX] 创建直呈命令池[{}]失败 (err={})", i, res);
                    return false;
                }
                presentCmdPools[i] = pPool.get(0);

                VkCommandBufferAllocateInfo allocInfo = VkCommandBufferAllocateInfo.calloc(stack)
                        .sType$Default()
                        .commandPool(presentCmdPools[i])
                        .level(VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                        .commandBufferCount(2);
                PointerBuffer pCbs = stack.mallocPointer(2);
                res = VK10.vkAllocateCommandBuffers(vkDevice, allocInfo, pCbs);
                if (res != VK10.VK_SUCCESS) {
                    LOGGER.warn("[XiaoAiMetalFX] 分配直呈命令缓冲[{}]失败 (err={})", i, res);
                    return false;
                }
                presentCb1[i] = new VkCommandBuffer(pCbs.get(0), vkDevice);
                presentCb2[i] = new VkCommandBuffer(pCbs.get(1), vkDevice);
            }

            // 5. 编译并初始化融合计算管线与高速翻转拷贝管线
            motionDepthPass = new MotionDepthPass(vkDevice);
            if (!motionDepthPass.isReady()) {
                LOGGER.warn("[XiaoAiMetalFX] MotionDepthPass 初始化失败，禁用帧生成");
                return false;
            }

            LOGGER.info("[XiaoAiMetalFX] Vulkan <-> MetalFX v1.0.0 2x 帧生成桥接就绪 (MTLDevice=0x{}, MTLQueue=0x{}, SharedEvent=0x{})",
                    Long.toHexString(mtlDevicePtr), Long.toHexString(mtlQueuePtr), Long.toHexString(sharedEventPtr));
            return true;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 初始化设备级 MetalFX 资源异常: {}", t.getMessage());
            return false;
        }
    }

    /**
     * 按深度输入分辨率 ({@code inW × inH})、缩放插值输出分辨率 ({@code fgOutW × fgOutH})、
     * 原生主缓冲分辨率 ({@code mainW × mainH}) 与主颜色格式分配（或复用）全套导出纹理、纯 DMA 真实帧快照与插值器。
     */
    public boolean ensureResources(
            int inW, int inH,
            int fgOutW, int fgOutH,
            int mainW, int mainH,
            int mainColorVkFormat
    ) {
        if (!supported || closed) {
            return false;
        }
        if (inW <= 0 || inH <= 0 || fgOutW <= 0 || fgOutH <= 0 || mainW <= 0 || mainH <= 0) {
            return false;
        }

        int colorMtlFmt = mapColorVkToMtlFormat(mainColorVkFormat);
        int normalizedVkFmt = normalizeColorVkFormat(mainColorVkFormat);
        if (colorMtlFmt == 0 || normalizedVkFmt == VK10.VK_FORMAT_UNDEFINED) {
            LOGGER.warn("[XiaoAiMetalFX] 不支持的主颜色 Vulkan 格式: {}", mainColorVkFormat);
            return false;
        }

        // 严格满足 MTLFXFrameInterpolator 契约：深度/运动输入分辨率不得高于插值输出分辨率
        int safeOutW = Math.max(MIN_SCALED_DIM, fgOutW);
        int safeOutH = Math.max(MIN_SCALED_DIM, fgOutH);
        int effInW = Math.max(MIN_SCALED_DIM, Math.min(inW, safeOutW));
        int effInH = Math.max(MIN_SCALED_DIM, Math.min(inH, safeOutH));

        // 快速路径：全部尺寸与格式未变且插值器存活
        if (interpPtr != 0L
                && curInW == effInW && curInH == effInH
                && curOutW == safeOutW && curOutH == safeOutH
                && curMainW == mainW && curMainH == mainH
                && curColorVkFormat == normalizedVkFmt) {
            return true;
        }

        // 重建前等待已提交的 MetalFX 与直呈任务以及设备空闲，杜绝销毁在飞纹理
        waitAllInFlightForResize();
        releaseSizedResources();

        // worldColors 与 uiImages 携带 STORAGE_BIT（MTLTextureUsageShaderRead | ShaderWrite），供 Compute 着色器直接写入
        int colorInputUsage = VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                | VK10.VK_IMAGE_USAGE_STORAGE_BIT
                | VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        int computeOutputUsage = VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                | VK10.VK_IMAGE_USAGE_STORAGE_BIT
                | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        // outputTexture 必须携带 COLOR_ATTACHMENT_BIT (对应 MTLTextureUsageRenderTarget = 0x4)
        int interpOutUsage = VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                | VK10.VK_IMAGE_USAGE_STORAGE_BIT
                | VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK10.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

        for (int i = 0; i < WORLD_RING_SIZE; i++) {
            worldColors[i] = ExportedMetalImage.create(
                    vkDevice, safeOutW, safeOutH, normalizedVkFmt, colorInputUsage, "worldColor[" + i + "]");
            if (worldColors[i] == null) {
                releaseSizedResources();
                return false;
            }
            worldColorDoneValues[i] = 0L;
        }

        for (int i = 0; i < FRAME_SLOTS; i++) {
            depthImages[i] = ExportedMetalImage.create(
                    vkDevice, effInW, effInH, VK10.VK_FORMAT_R32_SFLOAT, computeOutputUsage, "depth[" + i + "]");
            motionImages[i] = ExportedMetalImage.create(
                    vkDevice, effInW, effInH, VK10.VK_FORMAT_R16G16_SFLOAT, computeOutputUsage, "motion[" + i + "]");
            uiImages[i] = ExportedMetalImage.create(
                    vkDevice, safeOutW, safeOutH, normalizedVkFmt, colorInputUsage, "ui[" + i + "]");
            interpolatedOuts[i] = ExportedMetalImage.create(
                    vkDevice, safeOutW, safeOutH, normalizedVkFmt, interpOutUsage, "interpOut[" + i + "]");

            if (depthImages[i] == null || motionImages[i] == null
                    || uiImages[i] == null || interpolatedOuts[i] == null
                    || !createRealCopyImage(i, mainW, mainH, normalizedVkFmt)) {
                releaseSizedResources();
                return false;
            }
            frameSlotDoneValues[i] = 0L;
        }

        interpPtr = MetalFxNative.nativeCreateInterpolator(
                mtlDevicePtr,
                effInW, effInH,
                safeOutW, safeOutH,
                colorMtlFmt,
                MetalFxNative.MTL_PIXEL_FORMAT_R32_FLOAT,
                MetalFxNative.MTL_PIXEL_FORMAT_RG16_FLOAT,
                colorMtlFmt,
                colorMtlFmt,
                true,
                true
        );
        if (interpPtr == 0L) {
            LOGGER.warn("[XiaoAiMetalFX] nativeCreateInterpolator 失败 ({}x{} -> {}x{}, mtlFmt={})",
                    effInW, effInH, safeOutW, safeOutH, colorMtlFmt);
            releaseSizedResources();
            return false;
        }

        curInW = effInW;
        curInH = effInH;
        curOutW = safeOutW;
        curOutH = safeOutH;
        curMainW = mainW;
        curMainH = mainH;
        curColorVkFormat = normalizedVkFmt;
        worldRingHead = 0;
        frameSlot = 0;
        hasValidPrevWorld = false;
        worldCapturedThisFrame = false;
        interpolatedThisFrame = false;
        needsInterpolatorReset = true;
        uiCapturePrepared = false;

        boolean fusedCapture = (effInW == safeOutW && effInH == safeOutH);
        LOGGER.info("[XiaoAiMetalFX] 帧生成资源就绪: in={}x{}, fgOut={}x{}, main={}x{}, fused={}, vkFmt={}, mtlFmt={}",
                effInW, effInH, safeOutW, safeOutH, mainW, mainH, fusedCapture, normalizedVkFmt, colorMtlFmt);
        return true;
    }

    /** 分配纯 Vulkan DEVICE_LOCAL 真实帧快照图像（供 vkCmdCopyImage 0.116ms DMA 拷贝与 Present #2 直呈） */
    private boolean createRealCopyImage(int slot, int width, int height, int vkFormat) {
        long img = VK10.VK_NULL_HANDLE;
        long mem = VK10.VK_NULL_HANDLE;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack)
                    .sType$Default()
                    .imageType(VK10.VK_IMAGE_TYPE_2D)
                    .format(vkFormat)
                    .mipLevels(1)
                    .arrayLayers(1)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK10.VK_IMAGE_TILING_OPTIMAL)
                    .usage(VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.extent().set(width, height, 1);

            LongBuffer pImg = stack.mallocLong(1);
            int res = VK10.vkCreateImage(vkDevice, imageInfo, null, pImg);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 realCopyImages[{}] 失败 (err={})", slot, res);
                return false;
            }
            img = pImg.get(0);

            VkMemoryRequirements memReq = VkMemoryRequirements.calloc(stack);
            VK10.vkGetImageMemoryRequirements(vkDevice, img, memReq);

            int memType = findPrivateDeviceLocalMemoryType(memReq.memoryTypeBits(), stack);
            if (memType < 0) {
                LOGGER.warn("[XiaoAiMetalFX] realCopyImages[{}] 未找到纯 DEVICE_LOCAL 内存类型", slot);
                VK10.vkDestroyImage(vkDevice, img, null);
                return false;
            }

            VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType$Default()
                    .allocationSize(memReq.size())
                    .memoryTypeIndex(memType);
            LongBuffer pMem = stack.mallocLong(1);
            res = VK10.vkAllocateMemory(vkDevice, allocInfo, null, pMem);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 分配 realCopyImages[{}] 显存失败 (err={})", slot, res);
                VK10.vkDestroyImage(vkDevice, img, null);
                return false;
            }
            mem = pMem.get(0);

            res = VK10.vkBindImageMemory(vkDevice, img, mem, 0L);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 绑定 realCopyImages[{}] 显存失败 (err={})", slot, res);
                VK10.vkDestroyImage(vkDevice, img, null);
                VK10.vkFreeMemory(vkDevice, mem, null);
                return false;
            }

            realCopyImages[slot] = img;
            realCopyMemories[slot] = mem;
            return true;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 创建 realCopyImages[{}] 异常: {}", slot, t.getMessage());
            if (img != VK10.VK_NULL_HANDLE) VK10.vkDestroyImage(vkDevice, img, null);
            if (mem != VK10.VK_NULL_HANDLE) VK10.vkFreeMemory(vkDevice, mem, null);
            return false;
        }
    }

    private int findPrivateDeviceLocalMemoryType(int typeBits, MemoryStack stack) {
        VkPhysicalDeviceMemoryProperties memProps = VkPhysicalDeviceMemoryProperties.calloc(stack);
        VK10.vkGetPhysicalDeviceMemoryProperties(vkDevice.getPhysicalDevice(), memProps);
        int count = memProps.memoryTypeCount();
        int forbidden = VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK10.VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
        for (int i = 0; i < count; i++) {
            if ((typeBits & (1 << i)) == 0) continue;
            int flags = memProps.memoryTypes(i).propertyFlags();
            if ((flags & VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 && (flags & forbidden) == 0) {
                return i;
            }
        }
        for (int i = 0; i < count; i++) {
            if ((typeBits & (1 << i)) == 0) continue;
            int flags = memProps.memoryTypes(i).propertyFlags();
            if ((flags & VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                    && (flags & VK10.VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) == 0) {
                return i;
            }
        }
        return -1;
    }

    public int getCurrentFgOutWidth() {
        return curOutW;
    }

    public int getCurrentFgOutHeight() {
        return curOutH;
    }

    public int getCurrentFgInWidth() {
        return curInW;
    }

    public int getCurrentFgInHeight() {
        return curInH;
    }

    /**
     * 在世界渲染完成、HUD/GUI 绘制之前调用（零额外队列提交、零 TBDR Blit Pass）：
     * <ul>
     *   <li>若 {@code curIn == curOut}（50%/62.5%/对齐 75%）：单 Pass 融合计算着色器同步写出 {@code depth}/{@code motion}/{@code currWorld}；</li>
     *   <li>若 {@code curIn != curOut}（100% 原生档位）：先派发高速 {@code flip_blit.comp} 捕获 {@code currWorld}，
     *       再并行派发 {@code motion_depth_gen.comp}（二者输出完全独立，无需中间屏障）。</li>
     * </ul>
     */
    public void recordAfterWorldCapture(
            VkCommandBuffer cb,
            long mainColorVkImage,
            long mainColorVkImageView,
            int mainW,
            int mainH,
            long vanillaDepthVkImageView,
            int vanillaDepthW,
            int vanillaDepthH,
            boolean vanillaDepthReversed,
            long voxyDepthVkImageView,
            int voxyDepthW,
            int voxyDepthH,
            MotionParams params
    ) {
        if (!isReady() || cb == null || mainColorVkImage == VK10.VK_NULL_HANDLE
                || mainColorVkImageView == VK10.VK_NULL_HANDLE
                || vanillaDepthVkImageView == VK10.VK_NULL_HANDLE || params == null) {
            return;
        }
        if (mainW <= 0 || mainH <= 0 || vanillaDepthW <= 0 || vanillaDepthH <= 0) {
            return;
        }

        // 同时等待当前帧槽与目标世界颜色槽（可能曾作为下一帧的 prevWorld 被异步 MetalFX 读取）完成，杜绝跨槽 WAR 竞态
        long waitSlotVal = Math.max(frameSlotDoneValues[frameSlot], worldColorDoneValues[worldRingHead]);
        if (waitSlotVal > 0L) {
            waitTimelineCpu(waitSlotVal);
            if (frameSlotDoneValues[frameSlot] <= waitSlotVal) {
                frameSlotDoneValues[frameSlot] = 0L;
            }
            if (worldColorDoneValues[worldRingHead] <= waitSlotVal) {
                worldColorDoneValues[worldRingHead] = 0L;
            }
        }

        ExportedMetalImage currWorld = worldColors[worldRingHead];
        ExportedMetalImage depthImg = depthImages[frameSlot];
        ExportedMetalImage motionImg = motionImages[frameSlot];

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. 捕获前屏障：等待世界颜色/深度写入对计算着色器采样可见，同时将三张输出图转入 GENERAL 供 storage 写入
            VkMemoryBarrier2.Buffer memBarrier = VkMemoryBarrier2.calloc(1, stack);
            memBarrier.get(0)
                    .sType$Default()
                    .srcStageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR);

            VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillImageBarrier(preBarriers.get(0), currWorld.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR);
            fillImageBarrier(preBarriers.get(1), depthImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR);
            fillImageBarrier(preBarriers.get(2), motionImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR);

            VkDependencyInfo preDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pMemoryBarriers(memBarrier)
                    .pImageMemoryBarriers(preBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb, preDep);

            currWorld.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
            depthImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
            motionImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            // 2. 执行融合单 Pass 或双 Compute 派发（零 vkCmdBlitImage TBDR 开销）；深度降采样时自动开启 2×2 textureGather 防树叶闪烁
            boolean gatherVanillaDepth = (vanillaDepthW > curInW || vanillaDepthH > curInH);
            boolean fused = (curInW == curOutW && curInH == curOutH);
            if (fused) {
                motionDepthPass.record(cb, vanillaDepthVkImageView, vanillaDepthReversed, gatherVanillaDepth,
                        voxyDepthVkImageView, mainColorVkImageView,
                        depthImg, motionImg, currWorld, true, params);
            } else {
                motionDepthPass.recordFlipBlit(cb, mainColorVkImageView, mainW, mainH, currWorld);
                motionDepthPass.record(cb, vanillaDepthVkImageView, vanillaDepthReversed, gatherVanillaDepth,
                        voxyDepthVkImageView, mainColorVkImageView,
                        depthImg, motionImg, currWorld, false, params);
            }

            // 3. 捕获后屏障：全部转为 SHADER_READ_ONLY_OPTIMAL 以备 MetalFX 采样
            VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillImageBarrier(postBarriers.get(0), currWorld.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR);
            fillImageBarrier(postBarriers.get(1), depthImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR);
            fillImageBarrier(postBarriers.get(2), motionImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR);

            VkDependencyInfo postDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(postBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb, postDep);

            currWorld.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            depthImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            motionImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            worldCapturedThisFrame = true;
            uiCapturePrepared = false;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] recordAfterWorldCapture 执行异常: {}", t.getMessage());
            worldCapturedThisFrame = false;
            uiCapturePrepared = false;
        }
    }

    /**
     * 在 {@code windowSurface.blitFromTexture} 阶段、原版唯一的 {@code encoder.submit()} 之前调用：
     * <ol>
     *   <li>通过 0.116ms 纯 DMA {@code vkCmdCopyImage} 将完整 {@code mainColor} 备份至 {@code realCopyImages[frameSlot]}；</li>
     *   <li>通过 0.089ms {@code flip_blit.comp} 将含 HUD 的 {@code mainColor} 翻转缩放写入 {@code uiImages[frameSlot]}；</li>
     *   <li>在屏障中完全释放 {@code mainColor} 供 Frame N+1 立即复用，并挂载 Timeline {@code waitVal}（严禁额外 {@code submit()}）。</li>
     * </ol>
     */
    public boolean prepareUiCaptureAndSignal(
            VulkanCommandEncoder encoder,
            long mainColorVkImage,
            long mainColorVkImageView,
            int mainW,
            int mainH
    ) {
        uiCapturePrepared = false;
        if (!isReady() || !worldCapturedThisFrame || encoder == null
                || mainColorVkImage == VK10.VK_NULL_HANDLE
                || mainColorVkImageView == VK10.VK_NULL_HANDLE
                || mainW <= 0 || mainH <= 0
                || mainW != curMainW || mainH != curMainH) {
            return false;
        }

        int slot = frameSlot;
        ExportedMetalImage uiImg = uiImages[slot];
        ExportedMetalImage outImg = interpolatedOuts[slot];
        long realCopyImg = realCopyImages[slot];
        if (realCopyImg == VK10.VK_NULL_HANDLE) {
            return false;
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBuffer cbUiCopy = encoder.allocateAndBeginTransientCommandBuffer();

            // 1. 前置屏障：确保 HUD 绘制对纯 DMA 拷贝与 Compute 采样均可见，并准备三张目标图像布局
            VkMemoryBarrier2.Buffer hudMemBarrier = VkMemoryBarrier2.calloc(1, stack);
            hudMemBarrier.get(0)
                    .sType$Default()
                    .srcStageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR);

            VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillImageBarrier(preBarriers.get(0), uiImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR);
            fillImageBarrier(preBarriers.get(1), realCopyImg,
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
            fillImageBarrier(preBarriers.get(2), outImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR);

            VkDependencyInfo preDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pMemoryBarriers(hudMemBarrier)
                    .pImageMemoryBarriers(preBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cbUiCopy, preDep);

            // 2. 纯 DMA 1:1 原始拷贝：mainColor (GENERAL) -> realCopyImages[slot] (TRANSFER_DST_OPTIMAL)
            VkImageCopy.Buffer copyRegion = VkImageCopy.calloc(1, stack);
            VkImageCopy region = copyRegion.get(0);
            region.srcSubresource()
                    .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                    .mipLevel(0)
                    .baseArrayLayer(0)
                    .layerCount(1);
            region.srcOffset().set(0, 0, 0);
            region.dstSubresource()
                    .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                    .mipLevel(0)
                    .baseArrayLayer(0)
                    .layerCount(1);
            region.dstOffset().set(0, 0, 0);
            region.extent().set(curMainW, curMainH, 1);
            VK10.vkCmdCopyImage(cbUiCopy,
                    mainColorVkImage, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    realCopyImg, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    copyRegion);

            // 3. 高速 Compute Y 翻转缩放：mainColor -> uiImg (curOutW × curOutH)
            motionDepthPass.recordFlipBlit(cbUiCopy, mainColorVkImageView, mainW, mainH, uiImg);

            // 4. 后置屏障：uiImg -> SHADER_READ_ONLY、realCopyImg -> TRANSFER_SRC，并彻底释放 mainColor 供下一帧无等待写入
            VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillImageBarrier(postBarriers.get(0), uiImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR);
            fillImageBarrier(postBarriers.get(1), realCopyImg,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR);
            fillImageBarrier(postBarriers.get(2), mainColorVkImage,
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR);

            VkDependencyInfo postDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(postBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cbUiCopy, postDep);

            int endRes = VK10.vkEndCommandBuffer(cbUiCopy);
            if (endRes != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 结束 UI+DMA 捕获命令缓冲失败 (err={})", endRes);
                return false;
            }

            uiImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            outImg.setCurrentLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            long waitVal = ++timelineValue;
            long signalVal = ++timelineValue;

            encoder.execute(cbUiCopy);
            encoder.signalSemaphore(timelineSemaphore, waitVal, KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);

            pendingWaitVal = waitVal;
            pendingSignalVal = signalVal;
            // 不在原版 encoder.submit() 实际执行前更新 lastSubmittedSignalValue，避免中间异常时关闭等待 2s 超时
            uiCapturePrepared = true;
            return true;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] prepareUiCaptureAndSignal 执行异常: {}", t.getMessage());
            uiCapturePrepared = false;
            return false;
        }
    }

    /**
     * 在原版唯一 {@code encoder.submit()} 返回后立即调用：
     * <ol>
     *   <li>提交原生 Apple {@code MTLFXFrameInterpolator}（GPU 等待 {@code waitVal} -> 插值 -> 发出 {@code signalVal}）；</li>
     *   <li>通过 {@code presentCb1[frameSlot]} + {@code vkQueueSubmit2KHR} 将顶向下插值图无 Y 翻转直呈至 {@code swapchainImage0}（Present #1）；</li>
     *   <li>若原生插值返回 {@code false}，立即从 {@code realCopyImages[slot]} 在 {@code swapchainImage0} 上执行全分辨率真实帧回退 Blit 并返回 {@code false}。</li>
     * </ol>
     */
    public boolean dispatchMetalFxAndPresentFirst(
            long swapchainImage0,
            int swapW,
            int swapH,
            long acquireSem0,
            long presentSem0,
            FrameParams frameParams
    ) {
        // 原版唯一 encoder.submit() 已于进入本方法前执行，此时方可安全登记 pendingWaitVal 为已提交信号
        if (uiCapturePrepared && pendingWaitVal > 0L) {
            lastSubmittedSignalValue = Math.max(lastSubmittedSignalValue, pendingWaitVal);
        }

        if (!isReady() || !uiCapturePrepared || swapchainImage0 == VK10.VK_NULL_HANDLE
                || swapW <= 0 || swapH <= 0 || acquireSem0 == VK10.VK_NULL_HANDLE
                || presentSem0 == VK10.VK_NULL_HANDLE || frameParams == null) {
            uiCapturePrepared = false;
            needsInterpolatorReset = true;
            throw new IllegalStateException("dispatchMetalFxAndPresentFirst invalid state/args");
        }

        int slot = frameSlot;
        ExportedMetalImage currWorld = worldColors[worldRingHead];
        ExportedMetalImage prevWorld = hasValidPrevWorld
                ? worldColors[(worldRingHead + WORLD_RING_SIZE - 1) % WORLD_RING_SIZE]
                : currWorld;
        ExportedMetalImage depthImg = depthImages[slot];
        ExportedMetalImage motionImg = motionImages[slot];
        ExportedMetalImage uiImg = uiImages[slot];
        ExportedMetalImage outImg = interpolatedOuts[slot];

        // 防御性保证本槽位命令池已空闲后再重置
        if (frameSlotDoneValues[slot] > 0L) {
            waitTimelineCpu(frameSlotDoneValues[slot]);
            frameSlotDoneValues[slot] = 0L;
        }

        boolean resetHistory = frameParams.resetHistory || !hasValidPrevWorld || needsInterpolatorReset;
        boolean metalOk = MetalFxNative.nativeEncodeInterpolate(
                interpPtr,
                mtlQueuePtr,
                sharedEventPtr,
                pendingWaitVal,
                pendingSignalVal,
                prevWorld.mtlTexturePtr(),
                currWorld.mtlTexturePtr(),
                depthImg.mtlTexturePtr(),
                motionImg.mtlTexturePtr(),
                uiImg.mtlTexturePtr(),
                outImg.mtlTexturePtr(),
                frameParams.deltaTime,
                frameParams.nearPlane,
                frameParams.farPlane,
                frameParams.fovDeg,
                frameParams.aspect,
                frameParams.jitterX,
                frameParams.jitterY,
                frameParams.worldToView16,
                frameParams.viewToClip16,
                resetHistory
        );

        if (!metalOk) {
            LOGGER.warn("[XiaoAiMetalFX] nativeEncodeInterpolate 返回 false，从 realCopyImages[{}] 回退直呈真实帧", slot);
            needsInterpolatorReset = true;
            interpolatedThisFrame = false;
            boolean fallbackSubmitted = submitFallbackRealFrameOnSlot0(slot, swapchainImage0, swapW, swapH, acquireSem0, presentSem0);
            uiCapturePrepared = false;
            if (!fallbackSubmitted) {
                throw new IllegalStateException("Fallback real-frame direct blit failed to submit");
            }
            return false;
        }

        needsInterpolatorReset = false;
        interpolatedThisFrame = true;

        // 异步 mtlQueue 任务已提交：立即记录帧槽与双世界色槽围栏，确保零 UAF/WAR
        frameSlotDoneValues[slot] = pendingSignalVal;
        lastSubmittedSignalValue = Math.max(lastSubmittedSignalValue, pendingSignalVal);
        int currWorldIdx = worldRingHead;
        int prevWorldIdx = hasValidPrevWorld ? ((worldRingHead + WORLD_RING_SIZE - 1) % WORLD_RING_SIZE) : currWorldIdx;
        worldColorDoneValues[currWorldIdx] = Math.max(worldColorDoneValues[currWorldIdx], pendingSignalVal);
        worldColorDoneValues[prevWorldIdx] = Math.max(worldColorDoneValues[prevWorldIdx], pendingSignalVal);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 重置本槽位命令池（仅此处重置一次，随后的 presentCb2 共用同一已重置命令池）
            int res = VK10.vkResetCommandPool(vkDevice, presentCmdPools[slot], 0);
            if (res != VK10.VK_SUCCESS) {
                uiCapturePrepared = false;
                throw new IllegalStateException("vkResetCommandPool[" + slot + "] failed: " + res);
            }

            VkCommandBuffer cb1 = presentCb1[slot];
            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType$Default()
                    .flags(VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            res = VK10.vkBeginCommandBuffer(cb1, beginInfo);
            if (res != VK10.VK_SUCCESS) {
                uiCapturePrepared = false;
                throw new IllegalStateException("vkBeginCommandBuffer(cb1) failed: " + res);
            }

            // 1. 屏障：outImg (GENERAL -> TRANSFER_SRC) 与 swapchainImage0 (UNDEFINED -> TRANSFER_DST)
            VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(2, stack);
            fillImageBarrier(preBarriers.get(0), outImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR);
            fillImageBarrier(preBarriers.get(1), swapchainImage0,
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);

            VkDependencyInfo preDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(preBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb1, preDep);

            // 2. 顶向下直接硬件 Blit（无 Y 翻转；1:1 走 NEAREST，缩放档走 LINEAR 双线性上采样）
            recordDirectBlit(stack, cb1,
                    outImg.vkImage(), VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curOutW, curOutH,
                    swapchainImage0, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, swapW, swapH);

            // 3. 屏障：swapchainImage0 -> PRESENT_SRC_KHR，outImg 恢复 GENERAL
            VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(2, stack);
            fillImageBarrier(postBarriers.get(0), swapchainImage0,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR);
            fillImageBarrier(postBarriers.get(1), outImg.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR);

            VkDependencyInfo postDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(postBarriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb1, postDep);

            res = VK10.vkEndCommandBuffer(cb1);
            if (res != VK10.VK_SUCCESS) {
                uiCapturePrepared = false;
                throw new IllegalStateException("vkEndCommandBuffer(cb1) failed: " + res);
            }

            // 4. 直接提交至 graphicsQueue：等待 MetalFX signalVal + acquireSem0，发出 presentSem0 + present1DoneVal
            long present1DoneVal = ++timelineValue;
            VkSemaphoreSubmitInfo.Buffer waits = VkSemaphoreSubmitInfo.calloc(2, stack);
            waits.get(0).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(pendingSignalVal)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            waits.get(1).sType$Default()
                    .semaphore(acquireSem0)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);

            VkCommandBufferSubmitInfo.Buffer cbInfos = VkCommandBufferSubmitInfo.calloc(1, stack);
            cbInfos.get(0).sType$Default().commandBuffer(cb1);

            VkSemaphoreSubmitInfo.Buffer signals = VkSemaphoreSubmitInfo.calloc(2, stack);
            signals.get(0).sType$Default()
                    .semaphore(presentSem0)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);
            signals.get(1).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(present1DoneVal)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);

            VkSubmitInfo2.Buffer submitInfos = VkSubmitInfo2.calloc(1, stack);
            submitInfos.get(0).sType$Default()
                    .pWaitSemaphoreInfos(waits)
                    .pCommandBufferInfos(cbInfos)
                    .pSignalSemaphoreInfos(signals);

            res = KHRSynchronization2.vkQueueSubmit2KHR(graphicsQueue, submitInfos, VK10.VK_NULL_HANDLE);
            if (res != VK10.VK_SUCCESS) {
                uiCapturePrepared = false;
                throw new IllegalStateException("vkQueueSubmit2KHR(Present #1) failed: " + res);
            }

            frameSlotDoneValues[slot] = present1DoneVal;
            lastSubmittedSignalValue = Math.max(lastSubmittedSignalValue, present1DoneVal);
            return true;
        } catch (RuntimeException re) {
            uiCapturePrepared = false;
            throw re;
        } catch (Throwable t) {
            uiCapturePrepared = false;
            throw new IllegalStateException("dispatchMetalFxAndPresentFirst failed", t);
        }
    }

    /**
     * 在 Present #1 与二次 {@code windowSurface.acquireNextTexture()} 后调用：
     * 使用与 {@code presentCb1} 同槽位命令池的 {@code presentCb2[frameSlot]}（绝不重复重置命令池），
     * 从本槽专属 DMA 快照 {@code realCopyImages[frameSlot]}（绝不触碰 {@code mainColor}）垂直翻转直呈至
     * {@code swapchainImage1}（Present #2）。
     */
    public boolean submitDirectRealFramePresent(
            long swapchainImage1,
            int swapW,
            int swapH,
            long acquireSem1,
            long presentSem1
    ) {
        int slot = frameSlot;
        long realCopyImg = realCopyImages[slot];
        if (!isReady() || !uiCapturePrepared || swapchainImage1 == VK10.VK_NULL_HANDLE
                || realCopyImg == VK10.VK_NULL_HANDLE
                || swapW <= 0 || swapH <= 0 || acquireSem1 == VK10.VK_NULL_HANDLE
                || presentSem1 == VK10.VK_NULL_HANDLE) {
            uiCapturePrepared = false;
            return false;
        }

        // 串联等待 Present #1 完成值（>= pendingSignalVal），确保同槽双呈现严格顺序退出命令池
        long waitValForP2 = Math.max(pendingSignalVal, frameSlotDoneValues[slot]);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBuffer cb2 = presentCb2[slot];
            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType$Default()
                    .flags(VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            int res = VK10.vkBeginCommandBuffer(cb2, beginInfo);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkBeginCommandBuffer(cb2) 失败 (err={})", res);
                uiCapturePrepared = false;
                return false;
            }

            // 1. 屏障：swapchainImage1 (UNDEFINED -> TRANSFER_DST_OPTIMAL)
            VkImageMemoryBarrier2.Buffer preBarrier = VkImageMemoryBarrier2.calloc(1, stack);
            fillImageBarrier(preBarrier.get(0), swapchainImage1,
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);

            VkDependencyInfo preDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(preBarrier);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb2, preDep);

            // 2. Y 轴翻转全分辨率直呈 Blit（从 realCopyImages[slot] TRANSFER_SRC_OPTIMAL -> swapchainImage1，1:1 走 NEAREST）
            recordFlippedBlit(stack, cb2,
                    realCopyImg, VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curMainW, curMainH,
                    swapchainImage1, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, swapW, swapH);

            // 3. 屏障：swapchainImage1 (TRANSFER_DST_OPTIMAL -> PRESENT_SRC_KHR)
            VkImageMemoryBarrier2.Buffer postBarrier = VkImageMemoryBarrier2.calloc(1, stack);
            fillImageBarrier(postBarrier.get(0), swapchainImage1,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR);

            VkDependencyInfo postDep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pImageMemoryBarriers(postBarrier);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb2, postDep);

            res = VK10.vkEndCommandBuffer(cb2);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkEndCommandBuffer(cb2) 失败 (err={})", res);
                uiCapturePrepared = false;
                return false;
            }

            // 4. 提交至 graphicsQueue：等待 waitValForP2 + acquireSem1，发出 presentSem1 + doneVal
            long doneVal = ++timelineValue;
            VkSemaphoreSubmitInfo.Buffer waits = VkSemaphoreSubmitInfo.calloc(2, stack);
            waits.get(0).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(waitValForP2)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            waits.get(1).sType$Default()
                    .semaphore(acquireSem1)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);

            VkCommandBufferSubmitInfo.Buffer cbInfos = VkCommandBufferSubmitInfo.calloc(1, stack);
            cbInfos.get(0).sType$Default().commandBuffer(cb2);

            VkSemaphoreSubmitInfo.Buffer signals = VkSemaphoreSubmitInfo.calloc(2, stack);
            signals.get(0).sType$Default()
                    .semaphore(presentSem1)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);
            signals.get(1).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(doneVal)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);

            VkSubmitInfo2.Buffer submitInfos = VkSubmitInfo2.calloc(1, stack);
            submitInfos.get(0).sType$Default()
                    .pWaitSemaphoreInfos(waits)
                    .pCommandBufferInfos(cbInfos)
                    .pSignalSemaphoreInfos(signals);

            res = KHRSynchronization2.vkQueueSubmit2KHR(graphicsQueue, submitInfos, VK10.VK_NULL_HANDLE);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkQueueSubmit2KHR(Present #2) 失败 (err={})", res);
                uiCapturePrepared = false;
                return false;
            }

            frameSlotDoneValues[slot] = doneVal;
            lastSubmittedSignalValue = Math.max(lastSubmittedSignalValue, doneVal);
            uiCapturePrepared = false;
            return true;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] submitDirectRealFramePresent 执行异常: {}", t.getMessage());
            uiCapturePrepared = false;
            return false;
        }
    }

    /**
     * 当 Present #2 因交换链 suboptimal 或二次 acquire 异常被跳过时调用：
     * {@code presentCb1} 已同步发出 {@code present1DoneVal} 写入 {@code frameSlotDoneValues[frameSlot]}，
     * 只需清理暂存状态即可安全复用命令池与快照。
     */
    public void markSinglePresentSlotDone() {
        uiCapturePrepared = false;
    }

    /** MetalFX 编码失败时的安全兜底：从 realCopyImages[slot] 直接在 swapchainImage0 上提交全分辨率真实帧 Blit */
    private boolean submitFallbackRealFrameOnSlot0(
            int slot,
            long swapchainImage0,
            int swapW,
            int swapH,
            long acquireSem0,
            long presentSem0
    ) {
        long realCopyImg = realCopyImages[slot];
        if (realCopyImg == VK10.VK_NULL_HANDLE) {
            return false;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int res = VK10.vkResetCommandPool(vkDevice, presentCmdPools[slot], 0);
            if (res != VK10.VK_SUCCESS) {
                return false;
            }
            VkCommandBuffer cb1 = presentCb1[slot];
            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType$Default()
                    .flags(VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            if (VK10.vkBeginCommandBuffer(cb1, beginInfo) != VK10.VK_SUCCESS) {
                return false;
            }

            VkImageMemoryBarrier2.Buffer preBarrier = VkImageMemoryBarrier2.calloc(1, stack);
            fillImageBarrier(preBarrier.get(0), swapchainImage0,
                    VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb1, VkDependencyInfo.calloc(stack).sType$Default().pImageMemoryBarriers(preBarrier));

            recordFlippedBlit(stack, cb1,
                    realCopyImg, VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curMainW, curMainH,
                    swapchainImage0, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, swapW, swapH);

            VkImageMemoryBarrier2.Buffer postBarrier = VkImageMemoryBarrier2.calloc(1, stack);
            fillImageBarrier(postBarrier.get(0), swapchainImage0,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_NONE_KHR, KHRSynchronization2.VK_ACCESS_2_NONE_KHR);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cb1, VkDependencyInfo.calloc(stack).sType$Default().pImageMemoryBarriers(postBarrier));

            if (VK10.vkEndCommandBuffer(cb1) != VK10.VK_SUCCESS) {
                return false;
            }

            long doneVal = ++timelineValue;
            VkSemaphoreSubmitInfo.Buffer waits = VkSemaphoreSubmitInfo.calloc(2, stack);
            waits.get(0).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(pendingWaitVal)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            waits.get(1).sType$Default()
                    .semaphore(acquireSem0)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);

            VkCommandBufferSubmitInfo.Buffer cbInfos = VkCommandBufferSubmitInfo.calloc(1, stack);
            cbInfos.get(0).sType$Default().commandBuffer(cb1);

            VkSemaphoreSubmitInfo.Buffer signals = VkSemaphoreSubmitInfo.calloc(2, stack);
            signals.get(0).sType$Default()
                    .semaphore(presentSem0)
                    .value(0L)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);
            signals.get(1).sType$Default()
                    .semaphore(timelineSemaphore)
                    .value(doneVal)
                    .stageMask(KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR);

            VkSubmitInfo2.Buffer submitInfos = VkSubmitInfo2.calloc(1, stack);
            submitInfos.get(0).sType$Default()
                    .pWaitSemaphoreInfos(waits)
                    .pCommandBufferInfos(cbInfos)
                    .pSignalSemaphoreInfos(signals);

            if (KHRSynchronization2.vkQueueSubmit2KHR(graphicsQueue, submitInfos, VK10.VK_NULL_HANDLE) == VK10.VK_SUCCESS) {
                frameSlotDoneValues[slot] = doneVal;
                lastSubmittedSignalValue = Math.max(lastSubmittedSignalValue, doneVal);
                return true;
            }
            return false;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 回退直呈真实帧异常: {}", t.getMessage());
            return false;
        }
    }

    /** 在本真实帧呈现结束后推进 3 槽历史与帧槽索引，将本帧世界颜色升格为下一帧的 prevWorldColor */
    public void swapWorldHistory() {
        if (!worldCapturedThisFrame) {
            return;
        }
        // 若本帧跳过了插值编码（例如首帧、暂停恢复或异常回退），强制下一次插值重置 MetalFX 内部光流历史
        if (!interpolatedThisFrame) {
            needsInterpolatorReset = true;
        }
        hasValidPrevWorld = true;
        worldRingHead = (worldRingHead + 1) % WORLD_RING_SIZE;
        // FRAME_SLOTS = 3 非 2 的幂，必须使用取模运算推进槽位
        frameSlot = (frameSlot + 1) % FRAME_SLOTS;
        worldCapturedThisFrame = false;
        interpolatedThisFrame = false;
        uiCapturePrepared = false;
    }

    /** 主动使历史颜色失效（例如维度切换、瞬移、档位切换后调用） */
    public void invalidateHistory() {
        hasValidPrevWorld = false;
        worldCapturedThisFrame = false;
        interpolatedThisFrame = false;
        uiCapturePrepared = false;
        needsInterpolatorReset = true;
    }

    public float getLastGpuMs() {
        return (interpPtr != 0L) ? MetalFxNative.nativeGetLastGpuMs(interpPtr) : 0.0f;
    }

    /** 查询当前设备是否已成功完成 VK_EXT_metal_objects 导出与 MetalFX 帧生成硬件支持校验 */
    public boolean isSupported() {
        return supported && !closed;
    }

    public boolean isReady() {
        return supported && !closed && interpPtr != 0L
                && interpolatedOuts[0] != null
                && realCopyImages[0] != VK10.VK_NULL_HANDLE
                && presentCmdPools[0] != VK10.VK_NULL_HANDLE;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        supported = false;

        waitAllInFlightForResize();
        releaseSizedResources();

        for (int i = 0; i < WORLD_RING_SIZE; i++) {
            worldColorDoneValues[i] = 0L;
        }
        for (int i = 0; i < FRAME_SLOTS; i++) {
            if (presentCmdPools[i] != VK10.VK_NULL_HANDLE && vkDevice != null) {
                VK10.vkDestroyCommandPool(vkDevice, presentCmdPools[i], null);
                presentCmdPools[i] = VK10.VK_NULL_HANDLE;
            }
            presentCb1[i] = null;
            presentCb2[i] = null;
            frameSlotDoneValues[i] = 0L;
        }

        if (motionDepthPass != null) {
            motionDepthPass.close();
            motionDepthPass = null;
        }
        if (timelineSemaphore != VK10.VK_NULL_HANDLE && vkDevice != null) {
            VK10.vkDestroySemaphore(vkDevice, timelineSemaphore, null);
            timelineSemaphore = VK10.VK_NULL_HANDLE;
        }
        sharedEventPtr = 0L;
        mtlQueuePtr = 0L;
        mtlDevicePtr = 0L;
    }

    private void releaseSizedResources() {
        if (interpPtr != 0L) {
            MetalFxNative.nativeDestroyInterpolator(interpPtr);
            interpPtr = 0L;
        }
        for (int i = 0; i < WORLD_RING_SIZE; i++) {
            if (worldColors[i] != null) {
                worldColors[i].close();
                worldColors[i] = null;
            }
            worldColorDoneValues[i] = 0L;
        }
        for (int i = 0; i < FRAME_SLOTS; i++) {
            if (depthImages[i] != null) {
                depthImages[i].close();
                depthImages[i] = null;
            }
            if (motionImages[i] != null) {
                motionImages[i].close();
                motionImages[i] = null;
            }
            if (uiImages[i] != null) {
                uiImages[i].close();
                uiImages[i] = null;
            }
            if (interpolatedOuts[i] != null) {
                interpolatedOuts[i].close();
                interpolatedOuts[i] = null;
            }
            if (realCopyImages[i] != VK10.VK_NULL_HANDLE && vkDevice != null) {
                VK10.vkDestroyImage(vkDevice, realCopyImages[i], null);
                realCopyImages[i] = VK10.VK_NULL_HANDLE;
            }
            if (realCopyMemories[i] != VK10.VK_NULL_HANDLE && vkDevice != null) {
                VK10.vkFreeMemory(vkDevice, realCopyMemories[i], null);
                realCopyMemories[i] = VK10.VK_NULL_HANDLE;
            }
            frameSlotDoneValues[i] = 0L;
        }
        curInW = 0;
        curInH = 0;
        curOutW = 0;
        curOutH = 0;
        curMainW = 0;
        curMainH = 0;
        curColorVkFormat = VK10.VK_FORMAT_UNDEFINED;
        hasValidPrevWorld = false;
        worldCapturedThisFrame = false;
        interpolatedThisFrame = false;
        uiCapturePrepared = false;
        needsInterpolatorReset = true;
    }

    private void waitAllInFlightForResize() {
        if (lastSubmittedSignalValue > 0L) {
            waitTimelineCpu(lastSubmittedSignalValue);
        }
        if (vkDevice != null) {
            try {
                VK10.vkDeviceWaitIdle(vkDevice);
            } catch (Throwable ignored) {
                // 设备已关闭时安静跳过
            }
        }
    }

    private void waitTimelineCpu(long targetValue) {
        if (vkDevice == null || timelineSemaphore == VK10.VK_NULL_HANDLE || targetValue <= 0L) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSemaphoreWaitInfo waitInfo = VkSemaphoreWaitInfo.calloc(stack)
                    .sType$Default()
                    .semaphoreCount(1)
                    .pSemaphores(stack.longs(timelineSemaphore))
                    .pValues(stack.longs(targetValue));
            int res = VK12.vkWaitSemaphores(vkDevice, waitInfo, TIMELINE_WAIT_TIMEOUT_NS);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 等待 Timeline 信号 {} 超时或失败 (err={})", targetValue, res);
            }
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] waitTimelineCpu 异常: {}", t.getMessage());
        }
    }

    /** 录制 Y 轴垂直翻转 Blit（专用于全分辨率真实帧快照直呈至交换链，1:1 精确走 NEAREST） */
    private static void recordFlippedBlit(
            MemoryStack stack,
            VkCommandBuffer cb,
            long srcImg, int srcLayout, int srcW, int srcH,
            long dstImg, int dstLayout, int dstW, int dstH
    ) {
        VkImageBlit.Buffer blit = VkImageBlit.calloc(1, stack);
        VkImageBlit region = blit.get(0);
        region.srcSubresource()
                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1);
        region.srcOffsets(0).set(0, 0, 0);
        region.srcOffsets(1).set(srcW, srcH, 1);

        region.dstSubresource()
                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1);
        // 交换 dst Y 起止坐标完成底向上到顶向下硬件垂直翻转
        region.dstOffsets(0).set(0, dstH, 0);
        region.dstOffsets(1).set(dstW, 0, 1);

        int filter = (srcW == dstW && srcH == dstH) ? VK10.VK_FILTER_NEAREST : VK10.VK_FILTER_LINEAR;
        VK10.vkCmdBlitImage(cb, srcImg, srcLayout, dstImg, dstLayout, blit, filter);
    }

    /** 录制顶向下直接硬件 Blit（无 Y 翻转，专用于 MetalFX 插值图直呈至交换链，1:1 走 NEAREST，缩放走 LINEAR） */
    private static void recordDirectBlit(
            MemoryStack stack,
            VkCommandBuffer cb,
            long srcImg, int srcLayout, int srcW, int srcH,
            long dstImg, int dstLayout, int dstW, int dstH
    ) {
        VkImageBlit.Buffer blit = VkImageBlit.calloc(1, stack);
        VkImageBlit region = blit.get(0);
        region.srcSubresource()
                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1);
        region.srcOffsets(0).set(0, 0, 0);
        region.srcOffsets(1).set(srcW, srcH, 1);

        region.dstSubresource()
                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1);
        region.dstOffsets(0).set(0, 0, 0);
        region.dstOffsets(1).set(dstW, dstH, 1);

        int filter = (srcW == dstW && srcH == dstH) ? VK10.VK_FILTER_NEAREST : VK10.VK_FILTER_LINEAR;
        VK10.vkCmdBlitImage(cb, srcImg, srcLayout, dstImg, dstLayout, blit, filter);
    }

    private static void fillImageBarrier(
            VkImageMemoryBarrier2 barrier,
            long image,
            int oldLayout,
            int newLayout,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        barrier.sType$Default()
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(dstStage)
                .dstAccessMask(dstAccess)
                .oldLayout(oldLayout)
                .newLayout(newLayout)
                .srcQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.subresourceRange()
                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
    }

    private static int mapColorVkToMtlFormat(int vkFormat) {
        return switch (vkFormat) {
            case VK10.VK_FORMAT_R8G8B8A8_UNORM, VK10.VK_FORMAT_R8G8B8A8_SRGB -> MetalFxNative.MTL_PIXEL_FORMAT_RGBA8_UNORM;
            case VK10.VK_FORMAT_B8G8R8A8_UNORM, VK10.VK_FORMAT_B8G8R8A8_SRGB -> MetalFxNative.MTL_PIXEL_FORMAT_BGRA8_UNORM;
            default -> 0;
        };
    }

    private static int normalizeColorVkFormat(int vkFormat) {
        return switch (vkFormat) {
            case VK10.VK_FORMAT_R8G8B8A8_UNORM, VK10.VK_FORMAT_R8G8B8A8_SRGB -> VK10.VK_FORMAT_R8G8B8A8_UNORM;
            case VK10.VK_FORMAT_B8G8R8A8_UNORM, VK10.VK_FORMAT_B8G8R8A8_SRGB -> VK10.VK_FORMAT_B8G8R8A8_UNORM;
            default -> VK10.VK_FORMAT_UNDEFINED;
        };
    }
}
