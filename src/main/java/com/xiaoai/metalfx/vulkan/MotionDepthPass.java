package com.xiaoai.metalfx.vulkan;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkSamplerCreateInfo;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkWriteDescriptorSet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;

/**
 * 运动矢量/深度合并计算管线（{@code motion_depth_gen.comp}，支持融合世界颜色捕获）与
 * 高速 Compute Y 翻转缩放拷贝管线（{@code flip_blit.comp}）。
 * <p>
 * 运动管线采用 4 槽持久化映射 UBO 与 4 槽预分配标准描述符集；
 * 翻转拷贝管线采用 6 槽预分配描述符集（满足每帧至多 2 次调用 × 3 帧在飞零冲突）。
 */
final class MotionDepthPass implements AutoCloseable {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-MotionPass");

    private static final String MOTION_SHADER_RESOURCE = "/assets/yuxccu_metalfx_fg/shaders/motion_depth_gen.comp";
    private static final String FLIP_SHADER_RESOURCE = "/assets/yuxccu_metalfx_fg/shaders/flip_blit.comp";

    // 4 槽持久化映射 UBO + 4 槽运动描述符集（> 3 帧在飞），6 槽翻转拷贝描述符集（每帧最多 2 次 × 3 帧在飞）
    private static final int MOTION_RING_SLOTS = 4;
    private static final int FLIP_RING_SLOTS = 6;
    // 与 motion_depth_gen.comp 中 std140 MotionUniform 布局严格对应（400 字节）
    private static final int UBO_SIZE_BYTES = 400;
    private static final int FLIP_PUSH_CONST_BYTES = 16;

    private static final int FLIP_MODE_YFLIP_BILINEAR = 0;
    private static final int FLIP_MODE_YFLIP_EXACT    = 1;

    private static final int FLAG_VANILLA_DEPTH_REVERSED = 1;
    private static final int FLAG_HAS_VOXY               = 2;
    private static final int FLAG_HAS_PLAYER_AABB        = 4;
    private static final int FLAG_IS_FIRST_PERSON        = 8;
    private static final int FLAG_VANILLA_CLIP_OPENGL    = 16;
    private static final int FLAG_VOXY_CLIP_OPENGL       = 32;
    private static final int FLAG_WRITE_WORLD_COLOR      = 64;
    private static final int FLAG_GATHER_VANILLA_DEPTH   = 128;

    private static final float[] IDENTITY_MAT4 = {
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f
    };

    private final VkDevice vkDevice;
    private long nearestSampler = VK10.VK_NULL_HANDLE;
    private long linearSampler = VK10.VK_NULL_HANDLE;
    private long descriptorPool = VK10.VK_NULL_HANDLE;

    // 运动矢量与深度合并管线（bindings 0..6）
    private long motionDsl = VK10.VK_NULL_HANDLE;
    private long motionPipelineLayout = VK10.VK_NULL_HANDLE;
    private long motionPipeline = VK10.VK_NULL_HANDLE;
    private final long[] motionDescSets = new long[MOTION_RING_SLOTS];
    private final long[] uboBuffers = new long[MOTION_RING_SLOTS];
    private final long[] uboMemories = new long[MOTION_RING_SLOTS];
    private final long[] uboMappedAddrs = new long[MOTION_RING_SLOTS];

    // 高速 Compute Y 翻转缩放拷贝管线（bindings 0..1 + 16B push constants）
    private long flipDsl = VK10.VK_NULL_HANDLE;
    private long flipPipelineLayout = VK10.VK_NULL_HANDLE;
    private long flipPipeline = VK10.VK_NULL_HANDLE;
    private final long[] flipDescSets = new long[FLIP_RING_SLOTS];

    private int motionRingCursor = 0;
    private int flipRingCursor = 0;
    private boolean initialized = false;
    private boolean closed = false;

    MotionDepthPass(VkDevice vkDevice) {
        this.vkDevice = vkDevice;
        this.initialized = init();
        if (!this.initialized) {
            close();
        }
    }

    boolean isReady() {
        return initialized && !closed
                && motionPipeline != VK10.VK_NULL_HANDLE
                && flipPipeline != VK10.VK_NULL_HANDLE;
    }

    private boolean init() {
        String motionSrc = loadShaderSource(MOTION_SHADER_RESOURCE);
        String flipSrc = loadShaderSource(FLIP_SHADER_RESOURCE);
        if (motionSrc == null || flipSrc == null) {
            return false;
        }
        byte[] motionSpv = compileComputeSpirv(motionSrc, "motion_depth_gen.comp");
        byte[] flipSpv = compileComputeSpirv(flipSrc, "flip_blit.comp");
        if (motionSpv == null || motionSpv.length == 0 || flipSpv == null || flipSpv.length == 0) {
            return false;
        }

        long motionMod = VK10.VK_NULL_HANDLE;
        long flipMod = VK10.VK_NULL_HANDLE;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. 创建两个计算着色器模块
            motionMod = createShaderModule(motionSpv, stack);
            flipMod = createShaderModule(flipSpv, stack);
            if (motionMod == VK10.VK_NULL_HANDLE || flipMod == VK10.VK_NULL_HANDLE) {
                return false;
            }

            // 2. 创建 NEAREST（深度采样）与 LINEAR（主颜色双线性降采样）采样器
            nearestSampler = createClampSampler(VK10.VK_FILTER_NEAREST, stack);
            linearSampler = createClampSampler(VK10.VK_FILTER_LINEAR, stack);
            if (nearestSampler == VK10.VK_NULL_HANDLE || linearSampler == VK10.VK_NULL_HANDLE) {
                return false;
            }

            // 3. 创建 motion_depth_gen 描述符集布局（0/1: 深度采样, 2/3: 深度/运动写出, 4: UBO, 5: 主颜色采样, 6: 融合世界色写出）
            VkDescriptorSetLayoutBinding.Buffer mBindings = VkDescriptorSetLayoutBinding.calloc(7, stack);
            mBindings.get(0).binding(0).descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(1).binding(1).descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(2).binding(2).descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(3).binding(3).descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(4).binding(4).descriptorType(VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(5).binding(5).descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            mBindings.get(6).binding(6).descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);

            LongBuffer pDsl = stack.mallocLong(1);
            int res = VK10.vkCreateDescriptorSetLayout(vkDevice,
                    VkDescriptorSetLayoutCreateInfo.calloc(stack).sType$Default().pBindings(mBindings), null, pDsl);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 motion DescriptorSetLayout 失败 (err={})", res);
                return false;
            }
            motionDsl = pDsl.get(0);

            LongBuffer pPl = stack.mallocLong(1);
            res = VK10.vkCreatePipelineLayout(vkDevice,
                    VkPipelineLayoutCreateInfo.calloc(stack).sType$Default().pSetLayouts(stack.longs(motionDsl)), null, pPl);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 motion PipelineLayout 失败 (err={})", res);
                return false;
            }
            motionPipelineLayout = pPl.get(0);

            // 4. 创建 flip_blit 描述符集布局（0: 源图采样, 1: 目标图写出）+ 16 字节 PushConstant 管线布局
            VkDescriptorSetLayoutBinding.Buffer fBindings = VkDescriptorSetLayoutBinding.calloc(2, stack);
            fBindings.get(0).binding(0).descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            fBindings.get(1).binding(1).descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(1).stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);

            res = VK10.vkCreateDescriptorSetLayout(vkDevice,
                    VkDescriptorSetLayoutCreateInfo.calloc(stack).sType$Default().pBindings(fBindings), null, pDsl);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 flip_blit DescriptorSetLayout 失败 (err={})", res);
                return false;
            }
            flipDsl = pDsl.get(0);

            VkPushConstantRange.Buffer pushRanges = VkPushConstantRange.calloc(1, stack);
            pushRanges.get(0)
                    .stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                    .offset(0)
                    .size(FLIP_PUSH_CONST_BYTES);

            res = VK10.vkCreatePipelineLayout(vkDevice,
                    VkPipelineLayoutCreateInfo.calloc(stack).sType$Default()
                            .pSetLayouts(stack.longs(flipDsl))
                            .pPushConstantRanges(pushRanges),
                    null, pPl);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 flip_blit PipelineLayout 失败 (err={})", res);
                return false;
            }
            flipPipelineLayout = pPl.get(0);

            // 5. 批量创建两条计算管线
            VkComputePipelineCreateInfo.Buffer pipeInfos = VkComputePipelineCreateInfo.calloc(2, stack);
            ByteBuffer entryName = stack.UTF8("main");
            pipeInfos.get(0)
                    .sType$Default()
                    .stage(VkPipelineShaderStageCreateInfo.calloc(stack)
                            .sType$Default()
                            .stage(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                            .module(motionMod)
                            .pName(entryName))
                    .layout(motionPipelineLayout);
            pipeInfos.get(1)
                    .sType$Default()
                    .stage(VkPipelineShaderStageCreateInfo.calloc(stack)
                            .sType$Default()
                            .stage(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                            .module(flipMod)
                            .pName(entryName))
                    .layout(flipPipelineLayout);

            LongBuffer pPipes = stack.mallocLong(2);
            res = VK10.vkCreateComputePipelines(vkDevice, VK10.VK_NULL_HANDLE, pipeInfos, null, pPipes);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkCreateComputePipelines 失败 (err={})", res);
                return false;
            }
            motionPipeline = pPipes.get(0);
            flipPipeline = pPipes.get(1);

            // 6. 创建共享描述符池（4 个 motion 集 + 6 个 flip_blit 集）
            VkDescriptorPoolSize.Buffer poolSizes = VkDescriptorPoolSize.calloc(3, stack);
            poolSizes.get(0).type(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(3 * MOTION_RING_SLOTS + FLIP_RING_SLOTS);
            poolSizes.get(1).type(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(3 * MOTION_RING_SLOTS + FLIP_RING_SLOTS);
            poolSizes.get(2).type(VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                    .descriptorCount(MOTION_RING_SLOTS);

            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType$Default()
                    .maxSets(MOTION_RING_SLOTS + FLIP_RING_SLOTS)
                    .pPoolSizes(poolSizes);
            LongBuffer pPool = stack.mallocLong(1);
            res = VK10.vkCreateDescriptorPool(vkDevice, poolInfo, null, pPool);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkCreateDescriptorPool 失败 (err={})", res);
                return false;
            }
            descriptorPool = pPool.get(0);

            // 分配 motion 描述符集
            LongBuffer mLayouts = stack.mallocLong(MOTION_RING_SLOTS);
            for (int i = 0; i < MOTION_RING_SLOTS; i++) {
                mLayouts.put(i, motionDsl);
            }
            LongBuffer pMSets = stack.mallocLong(MOTION_RING_SLOTS);
            res = VK10.vkAllocateDescriptorSets(vkDevice,
                    VkDescriptorSetAllocateInfo.calloc(stack).sType$Default()
                            .descriptorPool(descriptorPool).pSetLayouts(mLayouts), pMSets);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 分配 motion 描述符集失败 (err={})", res);
                return false;
            }
            for (int i = 0; i < MOTION_RING_SLOTS; i++) {
                motionDescSets[i] = pMSets.get(i);
            }

            // 分配 flip_blit 描述符集
            LongBuffer fLayouts = stack.mallocLong(FLIP_RING_SLOTS);
            for (int i = 0; i < FLIP_RING_SLOTS; i++) {
                fLayouts.put(i, flipDsl);
            }
            LongBuffer pFSets = stack.mallocLong(FLIP_RING_SLOTS);
            res = VK10.vkAllocateDescriptorSets(vkDevice,
                    VkDescriptorSetAllocateInfo.calloc(stack).sType$Default()
                            .descriptorPool(descriptorPool).pSetLayouts(fLayouts), pFSets);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 分配 flip_blit 描述符集失败 (err={})", res);
                return false;
            }
            for (int i = 0; i < FLIP_RING_SLOTS; i++) {
                flipDescSets[i] = pFSets.get(i);
            }

            // 7. 分配并持久映射 4 槽 HOST_VISIBLE | HOST_COHERENT UBO
            for (int i = 0; i < MOTION_RING_SLOTS; i++) {
                if (!createMappedUbo(i, stack)) {
                    return false;
                }
            }

            LOGGER.info("[XiaoAiMetalFX] 计算管线初始化完成 (motion SPIR-V {} B, flip_blit SPIR-V {} B)",
                    motionSpv.length, flipSpv.length);
            return true;
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 初始化 MotionDepthPass 异常: {}", t.getMessage());
            return false;
        } finally {
            if (motionMod != VK10.VK_NULL_HANDLE) {
                VK10.vkDestroyShaderModule(vkDevice, motionMod, null);
            }
            if (flipMod != VK10.VK_NULL_HANDLE) {
                VK10.vkDestroyShaderModule(vkDevice, flipMod, null);
            }
        }
    }

    private long createShaderModule(byte[] spirv, MemoryStack stack) {
        ByteBuffer spvBuf = MemoryUtil.memAlloc(spirv.length);
        try {
            spvBuf.put(spirv).flip();
            VkShaderModuleCreateInfo moduleInfo = VkShaderModuleCreateInfo.calloc(stack)
                    .sType$Default()
                    .pCode(spvBuf);
            LongBuffer pMod = stack.mallocLong(1);
            int res = VK10.vkCreateShaderModule(vkDevice, moduleInfo, null, pMod);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] vkCreateShaderModule 失败 (err={})", res);
                return VK10.VK_NULL_HANDLE;
            }
            return pMod.get(0);
        } finally {
            MemoryUtil.memFree(spvBuf);
        }
    }

    private long createClampSampler(int filter, MemoryStack stack) {
        VkSamplerCreateInfo samplerInfo = VkSamplerCreateInfo.calloc(stack)
                .sType$Default()
                .magFilter(filter)
                .minFilter(filter)
                .mipmapMode(VK10.VK_SAMPLER_MIPMAP_MODE_NEAREST)
                .addressModeU(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                .addressModeV(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                .addressModeW(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                .mipLodBias(0.0f)
                .anisotropyEnable(false)
                .compareEnable(false)
                .minLod(0.0f)
                .maxLod(0.0f)
                .borderColor(VK10.VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK)
                .unnormalizedCoordinates(false);

        LongBuffer pSampler = stack.mallocLong(1);
        int res = VK10.vkCreateSampler(vkDevice, samplerInfo, null, pSampler);
        if (res != VK10.VK_SUCCESS) {
            LOGGER.warn("[XiaoAiMetalFX] vkCreateSampler(filter={}) 失败 (err={})", filter, res);
            return VK10.VK_NULL_HANDLE;
        }
        return pSampler.get(0);
    }

    private boolean createMappedUbo(int slot, MemoryStack stack) {
        VkBufferCreateInfo bufInfo = VkBufferCreateInfo.calloc(stack)
                .sType$Default()
                .size(UBO_SIZE_BYTES)
                .usage(VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
                .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE);

        LongBuffer pBuf = stack.mallocLong(1);
        int res = VK10.vkCreateBuffer(vkDevice, bufInfo, null, pBuf);
        if (res != VK10.VK_SUCCESS) {
            LOGGER.warn("[XiaoAiMetalFX] 创建 UBO[{}] 失败 (err={})", slot, res);
            return false;
        }
        uboBuffers[slot] = pBuf.get(0);

        VkMemoryRequirements memReq = VkMemoryRequirements.calloc(stack);
        VK10.vkGetBufferMemoryRequirements(vkDevice, uboBuffers[slot], memReq);

        int memType = findHostCoherentMemoryType(memReq.memoryTypeBits(), stack);
        if (memType < 0) {
            LOGGER.warn("[XiaoAiMetalFX] 未找到 HOST_VISIBLE|HOST_COHERENT 内存类型");
            return false;
        }

        VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                .sType$Default()
                .allocationSize(memReq.size())
                .memoryTypeIndex(memType);
        LongBuffer pMem = stack.mallocLong(1);
        res = VK10.vkAllocateMemory(vkDevice, allocInfo, null, pMem);
        if (res != VK10.VK_SUCCESS) {
            LOGGER.warn("[XiaoAiMetalFX] 分配 UBO[{}] 内存失败 (err={})", slot, res);
            return false;
        }
        uboMemories[slot] = pMem.get(0);

        res = VK10.vkBindBufferMemory(vkDevice, uboBuffers[slot], uboMemories[slot], 0L);
        if (res != VK10.VK_SUCCESS) {
            LOGGER.warn("[XiaoAiMetalFX] 绑定 UBO[{}] 内存失败 (err={})", slot, res);
            return false;
        }

        PointerBuffer pMapped = stack.mallocPointer(1);
        res = VK10.vkMapMemory(vkDevice, uboMemories[slot], 0L, UBO_SIZE_BYTES, 0, pMapped);
        if (res != VK10.VK_SUCCESS) {
            LOGGER.warn("[XiaoAiMetalFX] 映射 UBO[{}] 失败 (err={})", slot, res);
            return false;
        }
        uboMappedAddrs[slot] = pMapped.get(0);
        return true;
    }

    private int findHostCoherentMemoryType(int typeBits, MemoryStack stack) {
        VkPhysicalDeviceMemoryProperties props = VkPhysicalDeviceMemoryProperties.calloc(stack);
        VK10.vkGetPhysicalDeviceMemoryProperties(vkDevice.getPhysicalDevice(), props);
        int required = VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (int i = 0; i < props.memoryTypeCount(); i++) {
            if ((typeBits & (1 << i)) != 0 && (props.memoryTypes(i).propertyFlags() & required) == required) {
                return i;
            }
        }
        return -1;
    }

    /**
     * 写入本帧 UBO，更新当前槽位描述符（bindings 0..6）并派发 {@code motion_depth_gen.comp}。
     * 当 {@code writeWorldColor == true} 时，在同一次派发中融合完成 {@code mainColor -> outWorldColor} 的 Y 翻转降采样写出；
     * 当 {@code gatherVanillaDepth == true} 时，对原版深度启用 2×2 {@code textureGather} 最近表面筛选以抑制树叶细缝闪烁。
     */
    void record(
            VkCommandBuffer cb,
            long vanillaDepthView,
            boolean vanillaDepthReversed,
            boolean gatherVanillaDepth,
            long voxyDepthView,
            long mainColorView,
            ExportedMetalImage outDepth,
            ExportedMetalImage outMotion,
            ExportedMetalImage outWorldColor,
            boolean writeWorldColor,
            VulkanMetalFxPipeline.MotionParams params
    ) {
        if (!isReady() || cb == null || vanillaDepthView == VK10.VK_NULL_HANDLE
                || outDepth == null || outMotion == null || outWorldColor == null || params == null) {
            return;
        }

        int slot = motionRingCursor;
        motionRingCursor = (motionRingCursor + 1) % MOTION_RING_SLOTS;

        int outW = outDepth.width();
        int outH = outDepth.height();
        boolean useVoxy = params.hasVoxy
                && voxyDepthView != VK10.VK_NULL_HANDLE
                && params.vxCurrInvViewProj != null && params.vxCurrInvViewProj.length >= 16
                && params.vxPrevViewProj != null && params.vxPrevViewProj.length >= 16;
        boolean doWriteWorld = writeWorldColor && mainColorView != VK10.VK_NULL_HANDLE;

        writeUniform(slot, outW, outH, vanillaDepthReversed, gatherVanillaDepth, useVoxy, doWriteWorld, params);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 始终绑定有效视图，避免校验层报告空描述符
            long effectiveVoxyView = useVoxy ? voxyDepthView : vanillaDepthView;
            long effectiveMainColorView = (mainColorView != VK10.VK_NULL_HANDLE) ? mainColorView : vanillaDepthView;

            VkDescriptorImageInfo.Buffer vanillaImg = VkDescriptorImageInfo.calloc(1, stack);
            vanillaImg.get(0)
                    .sampler(nearestSampler)
                    .imageView(vanillaDepthView)
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorImageInfo.Buffer voxyImg = VkDescriptorImageInfo.calloc(1, stack);
            voxyImg.get(0)
                    .sampler(nearestSampler)
                    .imageView(effectiveVoxyView)
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorImageInfo.Buffer outDepthInfo = VkDescriptorImageInfo.calloc(1, stack);
            outDepthInfo.get(0)
                    .sampler(VK10.VK_NULL_HANDLE)
                    .imageView(outDepth.vkImageView())
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorImageInfo.Buffer outMotionInfo = VkDescriptorImageInfo.calloc(1, stack);
            outMotionInfo.get(0)
                    .sampler(VK10.VK_NULL_HANDLE)
                    .imageView(outMotion.vkImageView())
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorBufferInfo.Buffer uboInfo = VkDescriptorBufferInfo.calloc(1, stack);
            uboInfo.get(0)
                    .buffer(uboBuffers[slot])
                    .offset(0L)
                    .range(UBO_SIZE_BYTES);

            VkDescriptorImageInfo.Buffer mainColorInfo = VkDescriptorImageInfo.calloc(1, stack);
            mainColorInfo.get(0)
                    .sampler(linearSampler)
                    .imageView(effectiveMainColorView)
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorImageInfo.Buffer outWorldInfo = VkDescriptorImageInfo.calloc(1, stack);
            outWorldInfo.get(0)
                    .sampler(VK10.VK_NULL_HANDLE)
                    .imageView(outWorldColor.vkImageView())
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            long descSet = motionDescSets[slot];
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(7, stack);
            writes.get(0).sType$Default().dstSet(descSet).dstBinding(0).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo(vanillaImg);
            writes.get(1).sType$Default().dstSet(descSet).dstBinding(1).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo(voxyImg);
            writes.get(2).sType$Default().dstSet(descSet).dstBinding(2).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo(outDepthInfo);
            writes.get(3).sType$Default().dstSet(descSet).dstBinding(3).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo(outMotionInfo);
            writes.get(4).sType$Default().dstSet(descSet).dstBinding(4).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).pBufferInfo(uboInfo);
            writes.get(5).sType$Default().dstSet(descSet).dstBinding(5).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo(mainColorInfo);
            writes.get(6).sType$Default().dstSet(descSet).dstBinding(6).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo(outWorldInfo);

            VK10.vkUpdateDescriptorSets(vkDevice, writes, null);

            VK10.vkCmdBindPipeline(cb, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, motionPipeline);
            VK10.vkCmdBindDescriptorSets(cb, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, motionPipelineLayout,
                    0, stack.longs(descSet), null);

            VK10.vkCmdDispatch(cb, (outW + 15) / 16, (outH + 15) / 16, 1);
        }
    }

    /**
     * 派发高速 Compute Y 翻转拷贝（{@code flip_blit.comp}，mode=0/1），替代高开销的 MoltenVK TBDR {@code vkCmdBlitImage}。
     * 调用方需确保 {@code srcVkImageView} 处于 {@code GENERAL} 且 {@code dstImg} 已转入 {@code GENERAL}。
     */
    void recordFlipBlit(
            VkCommandBuffer cb,
            long srcVkImageView,
            int srcW,
            int srcH,
            ExportedMetalImage dstImg
    ) {
        if (!isReady() || cb == null || srcVkImageView == VK10.VK_NULL_HANDLE || dstImg == null) {
            return;
        }
        int dstW = dstImg.width();
        int dstH = dstImg.height();
        if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) {
            return;
        }
        int mode = (srcW == dstW && srcH == dstH) ? FLIP_MODE_YFLIP_EXACT : FLIP_MODE_YFLIP_BILINEAR;
        int slot = flipRingCursor;
        flipRingCursor = (flipRingCursor + 1) % FLIP_RING_SLOTS;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorImageInfo.Buffer srcInfo = VkDescriptorImageInfo.calloc(1, stack);
            srcInfo.get(0)
                    .sampler(linearSampler)
                    .imageView(srcVkImageView)
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            VkDescriptorImageInfo.Buffer dstInfo = VkDescriptorImageInfo.calloc(1, stack);
            dstInfo.get(0)
                    .sampler(VK10.VK_NULL_HANDLE)
                    .imageView(dstImg.vkImageView())
                    .imageLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

            long descSet = flipDescSets[slot];
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(2, stack);
            writes.get(0).sType$Default().dstSet(descSet).dstBinding(0).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo(srcInfo);
            writes.get(1).sType$Default().dstSet(descSet).dstBinding(1).descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo(dstInfo);

            VK10.vkUpdateDescriptorSets(vkDevice, writes, null);

            VK10.vkCmdBindPipeline(cb, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, flipPipeline);
            VK10.vkCmdBindDescriptorSets(cb, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, flipPipelineLayout,
                    0, stack.longs(descSet), null);

            IntBuffer push = stack.ints(dstW, dstH, mode, 0);
            VK10.vkCmdPushConstants(cb, flipPipelineLayout, VK10.VK_SHADER_STAGE_COMPUTE_BIT, 0, push);

            VK10.vkCmdDispatch(cb, (dstW + 15) / 16, (dstH + 15) / 16, 1);
        }
    }

    private void writeUniform(
            int slot,
            int outW,
            int outH,
            boolean vanillaDepthReversed,
            boolean gatherVanillaDepth,
            boolean useVoxy,
            boolean writeWorldColor,
            VulkanMetalFxPipeline.MotionParams params
    ) {
        long base = uboMappedAddrs[slot];
        putMat4(base, 0, params.currInvViewProj);
        putMat4(base, 64, params.prevViewProj);
        boolean hasCurrViewProj = params.currViewProj != null && params.currViewProj.length >= 16;
        putMat4(base, 128, hasCurrViewProj ? params.currViewProj : IDENTITY_MAT4);
        putMat4(base, 192, useVoxy ? params.vxCurrInvViewProj : IDENTITY_MAT4);
        putMat4(base, 256, useVoxy ? params.vxPrevViewProj : IDENTITY_MAT4);

        // offset 320: camDeltaAndNear
        float nearP = (Float.isFinite(params.nearPlane) && params.nearPlane > 1e-4f) ? params.nearPlane : 0.05f;
        float farP = (Float.isFinite(params.farPlane) && params.farPlane > nearP + 1.0f) ? params.farPlane : 1024.0f;
        MemoryUtil.memPutFloat(base + 320, safeFloat(params.camDeltaX));
        MemoryUtil.memPutFloat(base + 324, safeFloat(params.camDeltaY));
        MemoryUtil.memPutFloat(base + 328, safeFloat(params.camDeltaZ));
        MemoryUtil.memPutFloat(base + 332, nearP);

        // offset 336: playerDeltaAndFar
        MemoryUtil.memPutFloat(base + 336, safeFloat(params.playerDeltaX));
        MemoryUtil.memPutFloat(base + 340, safeFloat(params.playerDeltaY));
        MemoryUtil.memPutFloat(base + 344, safeFloat(params.playerDeltaZ));
        MemoryUtil.memPutFloat(base + 348, farP);

        // offset 352: playerAabbMin + handDepthThreshold
        MemoryUtil.memPutFloat(base + 352, safeFloat(params.playerAabbMinX));
        MemoryUtil.memPutFloat(base + 356, safeFloat(params.playerAabbMinY));
        MemoryUtil.memPutFloat(base + 360, safeFloat(params.playerAabbMinZ));
        MemoryUtil.memPutFloat(base + 364, safeFloat(params.handDepthThreshold));

        // offset 368: playerAabbMax + hasCurrViewProj
        MemoryUtil.memPutFloat(base + 368, safeFloat(params.playerAabbMaxX));
        MemoryUtil.memPutFloat(base + 372, safeFloat(params.playerAabbMaxY));
        MemoryUtil.memPutFloat(base + 376, safeFloat(params.playerAabbMaxZ));
        MemoryUtil.memPutFloat(base + 380, hasCurrViewProj ? 1.0f : 0.0f);

        // offset 384: flagsAndSize
        int flags = 0;
        if (vanillaDepthReversed) flags |= FLAG_VANILLA_DEPTH_REVERSED;
        if (useVoxy)              flags |= FLAG_HAS_VOXY;
        if (params.hasPlayerAabb) flags |= FLAG_HAS_PLAYER_AABB;
        if (params.isFirstPerson) flags |= FLAG_IS_FIRST_PERSON;
        if (params.vanillaClipOpenGL) flags |= FLAG_VANILLA_CLIP_OPENGL;
        if (params.voxyClipOpenGL)    flags |= FLAG_VOXY_CLIP_OPENGL;
        if (writeWorldColor)          flags |= FLAG_WRITE_WORLD_COLOR;
        if (gatherVanillaDepth)       flags |= FLAG_GATHER_VANILLA_DEPTH;

        MemoryUtil.memPutInt(base + 384, outW);
        MemoryUtil.memPutInt(base + 388, outH);
        MemoryUtil.memPutInt(base + 392, flags);
        MemoryUtil.memPutInt(base + 396, 0);
    }

    private static void putMat4(long base, int offset, float[] mat) {
        float[] src = (mat != null && mat.length >= 16) ? mat : IDENTITY_MAT4;
        for (int i = 0; i < 16; i++) {
            MemoryUtil.memPutFloat(base + offset + (long) i * 4L, safeFloat(src[i]));
        }
    }

    private static float safeFloat(float v) {
        return Float.isFinite(v) ? v : 0.0f;
    }

    private static String loadShaderSource(String resourcePath) {
        try (InputStream in = MotionDepthPass.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                LOGGER.warn("[XiaoAiMetalFX] 未找到计算着色器资源: {}", resourcePath);
                return null;
            }
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            LOGGER.warn("[XiaoAiMetalFX] 读取计算着色器 {} 失败: {}", resourcePath, e.getMessage());
            return null;
        }
    }

    /** 使用 LWJGL Shaderc 编译为 Vulkan 1.2 优化 SPIR-V 字节码 */
    private static byte[] compileComputeSpirv(String source, String fileName) {
        long compiler = Shaderc.shaderc_compiler_initialize();
        long options = Shaderc.shaderc_compile_options_initialize();
        if (compiler == 0L || options == 0L) {
            if (options != 0L) Shaderc.shaderc_compile_options_release(options);
            if (compiler != 0L) Shaderc.shaderc_compiler_release(compiler);
            LOGGER.warn("[XiaoAiMetalFX] Shaderc 初始化失败");
            return null;
        }
        long result = 0L;
        try {
            Shaderc.shaderc_compile_options_set_target_env(
                    options, Shaderc.shaderc_target_env_vulkan, Shaderc.shaderc_env_version_vulkan_1_2);
            Shaderc.shaderc_compile_options_set_optimization_level(
                    options, Shaderc.shaderc_optimization_level_performance);

            result = Shaderc.shaderc_compile_into_spv(
                    compiler, source, Shaderc.shaderc_compute_shader,
                    fileName, "main", options);
            if (result == 0L) {
                LOGGER.warn("[XiaoAiMetalFX] Shaderc 编译 {} 返回空结果", fileName);
                return null;
            }
            int status = Shaderc.shaderc_result_get_compilation_status(result);
            if (status != Shaderc.shaderc_compilation_status_success) {
                String err = Shaderc.shaderc_result_get_error_message(result);
                LOGGER.warn("[XiaoAiMetalFX] {} 编译失败 (status={}): {}", fileName, status, err);
                return null;
            }
            ByteBuffer bytes = Shaderc.shaderc_result_get_bytes(result);
            if (bytes == null || !bytes.hasRemaining()) {
                LOGGER.warn("[XiaoAiMetalFX] Shaderc 编译 {} 返回空 SPIR-V 缓冲区", fileName);
                return null;
            }
            byte[] out = new byte[bytes.remaining()];
            bytes.get(out);
            return out;
        } finally {
            if (result != 0L) Shaderc.shaderc_result_release(result);
            Shaderc.shaderc_compile_options_release(options);
            Shaderc.shaderc_compiler_release(compiler);
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        initialized = false;

        for (int i = 0; i < MOTION_RING_SLOTS; i++) {
            if (uboMappedAddrs[i] != 0L && uboMemories[i] != VK10.VK_NULL_HANDLE) {
                VK10.vkUnmapMemory(vkDevice, uboMemories[i]);
                uboMappedAddrs[i] = 0L;
            }
            if (uboBuffers[i] != VK10.VK_NULL_HANDLE) {
                VK10.vkDestroyBuffer(vkDevice, uboBuffers[i], null);
                uboBuffers[i] = VK10.VK_NULL_HANDLE;
            }
            if (uboMemories[i] != VK10.VK_NULL_HANDLE) {
                VK10.vkFreeMemory(vkDevice, uboMemories[i], null);
                uboMemories[i] = VK10.VK_NULL_HANDLE;
            }
        }
        if (flipPipeline != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyPipeline(vkDevice, flipPipeline, null);
            flipPipeline = VK10.VK_NULL_HANDLE;
        }
        if (flipPipelineLayout != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyPipelineLayout(vkDevice, flipPipelineLayout, null);
            flipPipelineLayout = VK10.VK_NULL_HANDLE;
        }
        if (motionPipeline != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyPipeline(vkDevice, motionPipeline, null);
            motionPipeline = VK10.VK_NULL_HANDLE;
        }
        if (motionPipelineLayout != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyPipelineLayout(vkDevice, motionPipelineLayout, null);
            motionPipelineLayout = VK10.VK_NULL_HANDLE;
        }
        if (descriptorPool != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyDescriptorPool(vkDevice, descriptorPool, null);
            descriptorPool = VK10.VK_NULL_HANDLE;
        }
        if (flipDsl != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyDescriptorSetLayout(vkDevice, flipDsl, null);
            flipDsl = VK10.VK_NULL_HANDLE;
        }
        if (motionDsl != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyDescriptorSetLayout(vkDevice, motionDsl, null);
            motionDsl = VK10.VK_NULL_HANDLE;
        }
        if (linearSampler != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroySampler(vkDevice, linearSampler, null);
            linearSampler = VK10.VK_NULL_HANDLE;
        }
        if (nearestSampler != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroySampler(vkDevice, nearestSampler, null);
            nearestSampler = VK10.VK_NULL_HANDLE;
        }
    }
}
