package com.xiaoai.metalfx.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import com.mojang.renderpearl.backend.vulkan.VulkanBackend;
import com.xiaoai.metalfx.client.MetalFxConfig;
import com.xiaoai.metalfx.vulkan.VulkanMetalFxPipeline;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.EXTMetalObjects;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkAllocationCallbacks;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkDeviceCreateInfo;
import org.lwjgl.vulkan.VkExportMetalObjectCreateInfoEXT;
import org.lwjgl.vulkan.VkExtensionProperties;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.Locale;

/**
 * 拦截 RenderPearl {@code VulkanBackend.createDevice(FeatureSet, VulkanPhysicalDevice)} 内的
 * {@code VK12.vkCreateDevice} 与紧随其后的 {@code new VkDevice(...)}（位于 Vitrail {@code VulkanBackendMixin} 之后、零冲突组合）：
 * <ol>
 *   <li>在 macOS arm64 上探测物理设备是否支持 {@code VK_EXT_metal_objects}；</li>
 *   <li>使用堆内存向 {@code ppEnabledExtensionNames} 追加 {@code VK_EXT_metal_objects}，并在 {@code VkDeviceCreateInfo.pNext}
 *       链入 {@code VkExportMetalObjectCreateInfoEXT(DEVICE_BIT)} 与 {@code (COMMAND_QUEUE_BIT)}；</li>
 *   <li>{@code vkCreateDevice} 返回后立即恢复 {@code pNext}，但保留堆分配的 {@code ppEnabledExtensionNames} 直至
 *       {@code new VkDevice(..., createInfo)} 完成 LWJGL {@code VKCapabilitiesDevice} 扩展解析（加载 {@code vkExportMetalObjectsEXT}），
 *       随后在 {@code finally} 中恢复原指针并释放堆缓冲；</li>
 *   <li>若创建失败则立即恢复原指针、释放堆缓冲并回退原始创建参数重试，保证客户端绝不因扩展注入而无法启动。</li>
 * </ol>
 */
@Mixin(value = VulkanBackend.class, remap = false)
public abstract class MixinVulkanBackend {
    @Unique
    private static final Logger XIAOAI_LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Vulkan");

    // 跨 vkCreateDevice -> new VkDevice(...) 暂存堆分配扩展表（避免在 mixin 包内生成内部类）：
    // [0]=VkDeviceCreateInfo, [1]=origExts(PointerBuffer), [2]=patchedExts(PointerBuffer), [3]=extNameBuf(ByteBuffer)
    @Unique
    private static final ThreadLocal<Object[]> XIAOAI_PENDING_EXT_PATCH = new ThreadLocal<>();

    @WrapOperation(
            method = "createDevice(Lcom/mojang/renderpearl/backend/vulkan/init/FeatureSet;Lcom/mojang/renderpearl/backend/vulkan/VulkanPhysicalDevice;)Lorg/lwjgl/vulkan/VkDevice;",
            at = @At(
                    value = "INVOKE",
                    target = "Lorg/lwjgl/vulkan/VK12;vkCreateDevice(Lorg/lwjgl/vulkan/VkPhysicalDevice;Lorg/lwjgl/vulkan/VkDeviceCreateInfo;Lorg/lwjgl/vulkan/VkAllocationCallbacks;Lorg/lwjgl/PointerBuffer;)I"
            )
    )
    private static int xiaoai$enableMetalObjectsOnDevice(
            VkPhysicalDevice physicalDevice,
            VkDeviceCreateInfo createInfo,
            VkAllocationCallbacks allocator,
            PointerBuffer pDevice,
            Operation<Integer> original
    ) {
        // 清理上一次异常路径可能遗留的暂存扩展表，防止泄漏
        xiaoai$releasePendingExtPatch();

        if (!xiaoai$isMacOsArm64() || MetalFxConfig.isJvmDisabled()) {
            VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(false);
            return original.call(physicalDevice, createInfo, allocator, pDevice);
        }

        if (!xiaoai$supportsDeviceExtension(physicalDevice, EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME)) {
            XIAOAI_LOGGER.warn("[XiaoAiMetalFX] 物理设备不支持 {}，帧生成将自动禁用",
                    EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME);
            MetalFxConfig.setUnavailableReason("缺少 VK_EXT_metal_objects");
            VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(false);
            return original.call(physicalDevice, createInfo, allocator, pDevice);
        }

        long origPNext = createInfo.pNext();
        PointerBuffer origExts = createInfo.ppEnabledExtensionNames();
        PointerBuffer heapPatchedExts = null;
        ByteBuffer heapExtName = null;
        try {
            // 检查原有扩展列表是否已包含 VK_EXT_metal_objects
            int origCount = origExts != null ? origExts.remaining() : 0;
            boolean alreadyEnabled = false;
            for (int i = 0; i < origCount; i++) {
                long ptr = origExts.get(origExts.position() + i);
                if (ptr != 0L && EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME.equals(MemoryUtil.memUTF8Safe(ptr))) {
                    alreadyEnabled = true;
                    break;
                }
            }

            // 必须使用 MemoryUtil 堆分配扩展数组与字符串：ppEnabledExtensionNames 需存活到紧随其后的 new VkDevice(...)
            // 以便 LWJGL getDeviceCapabilities() 识别 VK_EXT_metal_objects 并解析 vkExportMetalObjectsEXT 函数指针
            PointerBuffer activeExts;
            if (alreadyEnabled) {
                activeExts = origExts;
            } else {
                heapExtName = MemoryUtil.memUTF8(EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME);
                heapPatchedExts = MemoryUtil.memAllocPointer(origCount + 1);
                for (int i = 0; i < origCount; i++) {
                    heapPatchedExts.put(origExts.get(origExts.position() + i));
                }
                heapPatchedExts.put(MemoryUtil.memAddress(heapExtName));
                heapPatchedExts.flip();
                activeExts = heapPatchedExts;
            }

            int result;
            try (MemoryStack stack = MemoryStack.stackPush()) {
                // 按 VK_EXT_metal_objects 规范在 pNext 链入两条导出声明（允许多个 VkExportMetalObjectCreateInfoEXT 共存）
                VkExportMetalObjectCreateInfoEXT exportQueue = VkExportMetalObjectCreateInfoEXT.calloc(stack)
                        .sType$Default()
                        .pNext(origPNext)
                        .exportObjectType(EXTMetalObjects.VK_EXPORT_METAL_OBJECT_TYPE_METAL_COMMAND_QUEUE_BIT_EXT);

                VkExportMetalObjectCreateInfoEXT exportDevice = VkExportMetalObjectCreateInfoEXT.calloc(stack)
                        .sType$Default()
                        .pNext(exportQueue.address())
                        .exportObjectType(EXTMetalObjects.VK_EXPORT_METAL_OBJECT_TYPE_METAL_DEVICE_BIT_EXT);

                createInfo.pNext(exportDevice.address());
                createInfo.ppEnabledExtensionNames(activeExts);

                result = original.call(physicalDevice, createInfo, allocator, pDevice);
                // 立即恢复 pNext（避免指向即将弹出的栈内存），但暂不恢复 ppEnabledExtensionNames
                createInfo.pNext(origPNext);
            }

            if (result == VK10.VK_SUCCESS) {
                if (!alreadyEnabled) {
                    // 交由紧随其后的 new VkDevice(...) 包装器在能力表构建完毕后恢复原指针并释放堆缓冲
                    XIAOAI_PENDING_EXT_PATCH.set(new Object[] { createInfo, origExts, heapPatchedExts, heapExtName });
                }
                VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(true);
                XIAOAI_LOGGER.info("[XiaoAiMetalFX] 已成功启用 {}（Device + CommandQueue 零拷贝导出就绪）",
                        EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME);
                return result;
            }

            // 若驱动拒绝该组合，立即恢复原指针、释放堆缓冲并回退原始 VkDeviceCreateInfo 重试以确保游戏正常启动
            createInfo.ppEnabledExtensionNames(origExts);
            xiaoai$freeHeapBuffers(heapPatchedExts, heapExtName);
            XIAOAI_LOGGER.warn("[XiaoAiMetalFX] 携带 VK_EXT_metal_objects 创建 VkDevice 返回错误 {}，回退原始配置重试", result);
            MetalFxConfig.setUnavailableReason("VkDevice 导出初始化失败 (" + result + ")");
            VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(false);
            return original.call(physicalDevice, createInfo, allocator, pDevice);
        } catch (Throwable t) {
            createInfo.pNext(origPNext);
            createInfo.ppEnabledExtensionNames(origExts);
            xiaoai$freeHeapBuffers(heapPatchedExts, heapExtName);
            XIAOAI_LOGGER.warn("[XiaoAiMetalFX] 注入 VK_EXT_metal_objects 时发生异常，回退原始设备创建: {}", t.getMessage());
            MetalFxConfig.setUnavailableReason("设备扩展注入异常");
            VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(false);
            return original.call(physicalDevice, createInfo, allocator, pDevice);
        }
    }

    @WrapOperation(
            method = "createDevice(Lcom/mojang/renderpearl/backend/vulkan/init/FeatureSet;Lcom/mojang/renderpearl/backend/vulkan/VulkanPhysicalDevice;)Lorg/lwjgl/vulkan/VkDevice;",
            at = @At(
                    value = "NEW",
                    target = "(JLorg/lwjgl/vulkan/VkPhysicalDevice;Lorg/lwjgl/vulkan/VkDeviceCreateInfo;)Lorg/lwjgl/vulkan/VkDevice;"
            )
    )
    private static VkDevice xiaoai$verifyAndCleanupMetalObjectsExt(
            long handle,
            VkPhysicalDevice physicalDevice,
            VkDeviceCreateInfo createInfo,
            Operation<VkDevice> original
    ) {
        try {
            // 此时 createInfo.ppEnabledExtensionNames 仍携带 VK_EXT_metal_objects，LWJGL 会自动解析 vkExportMetalObjectsEXT
            VkDevice device = original.call(handle, physicalDevice, createInfo);
            if (VulkanMetalFxPipeline.isDeviceMetalObjectsEnabled()) {
                boolean hasCap = device != null
                        && device.getCapabilities().VK_EXT_metal_objects
                        && device.getCapabilities().vkExportMetalObjectsEXT != 0L;
                if (!hasCap) {
                    XIAOAI_LOGGER.warn("[XiaoAiMetalFX] VkDevice 能力表未解析 vkExportMetalObjectsEXT，帧生成将自动禁用");
                    MetalFxConfig.setUnavailableReason("vkExportMetalObjectsEXT 符号未解析");
                    VulkanMetalFxPipeline.markDeviceMetalObjectsEnabled(false);
                } else {
                    XIAOAI_LOGGER.info("[XiaoAiMetalFX] VkDevice 能力验证通过：VK_EXT_metal_objects=true, vkExportMetalObjectsEXT=0x{}",
                            Long.toHexString(device.getCapabilities().vkExportMetalObjectsEXT));
                }
            }
            return device;
        } finally {
            // 在 createDevice 外层 MemoryStack 关闭前恢复原始扩展指针并释放临时堆内存
            xiaoai$releasePendingExtPatch();
        }
    }

    @Unique
    private static void xiaoai$releasePendingExtPatch() {
        Object[] pending = XIAOAI_PENDING_EXT_PATCH.get();
        if (pending == null) {
            return;
        }
        XIAOAI_PENDING_EXT_PATCH.remove();
        VkDeviceCreateInfo info = (VkDeviceCreateInfo) pending[0];
        PointerBuffer origExts = (PointerBuffer) pending[1];
        PointerBuffer heapPatchedExts = (PointerBuffer) pending[2];
        ByteBuffer heapExtName = (ByteBuffer) pending[3];
        if (info != null) {
            info.ppEnabledExtensionNames(origExts);
        }
        xiaoai$freeHeapBuffers(heapPatchedExts, heapExtName);
    }

    @Unique
    private static void xiaoai$freeHeapBuffers(PointerBuffer patchedExts, ByteBuffer extName) {
        if (patchedExts != null) {
            MemoryUtil.memFree(patchedExts);
        }
        if (extName != null) {
            MemoryUtil.memFree(extName);
        }
    }

    @Unique
    private static boolean xiaoai$isMacOsArm64() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        return os.contains("mac") && (arch.equals("aarch64") || arch.equals("arm64"));
    }

    @Unique
    private static boolean xiaoai$supportsDeviceExtension(VkPhysicalDevice physicalDevice, String extensionName) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer countBuf = stack.ints(0);
            if (VK10.vkEnumerateDeviceExtensionProperties(physicalDevice, (CharSequence) null, countBuf, null) != VK10.VK_SUCCESS) {
                return false;
            }
            int count = countBuf.get(0);
            if (count <= 0) {
                return false;
            }
            VkExtensionProperties.Buffer props = VkExtensionProperties.calloc(count, stack);
            if (VK10.vkEnumerateDeviceExtensionProperties(physicalDevice, (CharSequence) null, countBuf, props) != VK10.VK_SUCCESS) {
                return false;
            }
            for (int i = 0; i < count; i++) {
                if (extensionName.equals(props.get(i).extensionNameString())) {
                    return true;
                }
            }
            return false;
        } catch (Throwable t) {
            return false;
        }
    }
}
