package com.xiaoai.metalfx.vulkan;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.EXTMetalObjects;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkExportMetalObjectCreateInfoEXT;
import org.lwjgl.vulkan.VkExportMetalObjectsInfoEXT;
import org.lwjgl.vulkan.VkExportMetalTextureInfoEXT;
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.LongBuffer;

/**
 * 可通过 {@code VK_EXT_metal_objects} 零拷贝导出为 {@code id<MTLTexture>} 的专属 Vulkan 2D 图像封装。
 * <p>
 * 在 Apple Silicon UMA 架构上严格筛选纯 {@code DEVICE_LOCAL}（排除 {@code HOST_VISIBLE} 与
 * {@code LAZILY_ALLOCATED}）内存类型，确保 MoltenVK 底层创建 {@code MTLStorageModePrivate} 纹理，
 * 以满足 {@code MTLFXFrameInterpolator.outputTexture} 的私有存储模式硬性要求。
 */
final class ExportedMetalImage implements AutoCloseable {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Vulkan");

    private final VkDevice vkDevice;
    private final int width;
    private final int height;
    private final int vkFormat;
    private long vkImage;
    private long vkMemory;
    private long vkImageView;
    private long mtlTexturePtr;
    private int currentLayout = VK10.VK_IMAGE_LAYOUT_UNDEFINED;
    private boolean closed = false;

    private ExportedMetalImage(
            VkDevice vkDevice,
            int width,
            int height,
            int vkFormat,
            long vkImage,
            long vkMemory,
            long vkImageView,
            long mtlTexturePtr
    ) {
        this.vkDevice = vkDevice;
        this.width = width;
        this.height = height;
        this.vkFormat = vkFormat;
        this.vkImage = vkImage;
        this.vkMemory = vkMemory;
        this.vkImageView = vkImageView;
        this.mtlTexturePtr = mtlTexturePtr;
    }

    /**
     * 分配可导出为 Metal 纹理的 Vulkan 2D 图像并立即导出 {@code id<MTLTexture>} 借用句柄。
     * 若创建、绑定或导出失败会自动清理全部中间句柄并返回 {@code null}。
     */
    static ExportedMetalImage create(
            VkDevice vkDevice,
            int width,
            int height,
            int vkFormat,
            int vkUsage,
            String debugName
    ) {
        if (vkDevice == null || width <= 0 || height <= 0) {
            return null;
        }

        long image = VK10.VK_NULL_HANDLE;
        long memory = VK10.VK_NULL_HANDLE;
        long imageView = VK10.VK_NULL_HANDLE;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. 挂接 VkExportMetalObjectCreateInfoEXT(METAL_TEXTURE_BIT) 创建 2D VkImage
            VkExportMetalObjectCreateInfoEXT exportCreate = VkExportMetalObjectCreateInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(0L)
                    .exportObjectType(EXTMetalObjects.VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT);

            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack)
                    .sType$Default()
                    .pNext(exportCreate.address())
                    .imageType(VK10.VK_IMAGE_TYPE_2D)
                    .format(vkFormat)
                    .mipLevels(1)
                    .arrayLayers(1)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK10.VK_IMAGE_TILING_OPTIMAL)
                    .usage(vkUsage)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.extent().set(width, height, 1);

            LongBuffer pImage = stack.mallocLong(1);
            int res = VK10.vkCreateImage(vkDevice, imageInfo, null, pImage);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 {} VkImage 失败 (err={}, fmt={}, {}x{})",
                        debugName, res, vkFormat, width, height);
                return null;
            }
            image = pImage.get(0);

            // 2. 强制选择纯 DEVICE_LOCAL 内存类型（不含 HOST_VISIBLE / LAZILY_ALLOCATED -> MTLStorageModePrivate）
            VkMemoryRequirements memReq = VkMemoryRequirements.calloc(stack);
            VK10.vkGetImageMemoryRequirements(vkDevice, image, memReq);

            int memTypeIdx = findPrivateDeviceLocalMemoryType(vkDevice, memReq.memoryTypeBits(), stack);
            if (memTypeIdx < 0) {
                LOGGER.warn("[XiaoAiMetalFX] 未找到 {} 可用的 DEVICE_LOCAL 内存类型 (bits=0x{})",
                        debugName, Integer.toHexString(memReq.memoryTypeBits()));
                destroyPartial(vkDevice, imageView, image, memory);
                return null;
            }

            VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType$Default()
                    .allocationSize(memReq.size())
                    .memoryTypeIndex(memTypeIdx);

            LongBuffer pMemory = stack.mallocLong(1);
            res = VK10.vkAllocateMemory(vkDevice, allocInfo, null, pMemory);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 分配 {} 显存失败 (err={}, bytes={})", debugName, res, memReq.size());
                destroyPartial(vkDevice, imageView, image, memory);
                return null;
            }
            memory = pMemory.get(0);

            res = VK10.vkBindImageMemory(vkDevice, image, memory, 0L);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 绑定 {} 显存失败 (err={})", debugName, res);
                destroyPartial(vkDevice, imageView, image, memory);
                return null;
            }

            // 3. 创建 2D Color VkImageView（供计算着色器 storage/sampled 访问）
            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType$Default()
                    .image(image)
                    .viewType(VK10.VK_IMAGE_VIEW_TYPE_2D)
                    .format(vkFormat);
            viewInfo.subresourceRange()
                    .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);

            LongBuffer pView = stack.mallocLong(1);
            res = VK10.vkCreateImageView(vkDevice, viewInfo, null, pView);
            if (res != VK10.VK_SUCCESS) {
                LOGGER.warn("[XiaoAiMetalFX] 创建 {} VkImageView 失败 (err={})", debugName, res);
                destroyPartial(vkDevice, imageView, image, memory);
                return null;
            }
            imageView = pView.get(0);

            // 4. 导出底层 id<MTLTexture>（使用显式 address 链入 pNext，避免 LWJGL 结构体重载覆盖链尾）
            VkExportMetalTextureInfoEXT texInfo = VkExportMetalTextureInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(0L)
                    .image(image)
                    .plane(VK10.VK_IMAGE_ASPECT_COLOR_BIT);

            VkExportMetalObjectsInfoEXT exportInfo = VkExportMetalObjectsInfoEXT.calloc(stack)
                    .sType$Default()
                    .pNext(texInfo.address());

            EXTMetalObjects.vkExportMetalObjectsEXT(vkDevice, exportInfo);
            long mtlTexPtr = texInfo.mtlTexture();
            if (mtlTexPtr == 0L) {
                LOGGER.warn("[XiaoAiMetalFX] 导出 {} id<MTLTexture> 返回空指针", debugName);
                destroyPartial(vkDevice, imageView, image, memory);
                return null;
            }

            return new ExportedMetalImage(vkDevice, width, height, vkFormat, image, memory, imageView, mtlTexPtr);
        } catch (Throwable t) {
            LOGGER.warn("[XiaoAiMetalFX] 创建 {} 发生异常: {}", debugName, t.getMessage());
            destroyPartial(vkDevice, imageView, image, memory);
            return null;
        }
    }

    /**
     * 筛选 MoltenVK 私有显存类型：
     * 第一优先级为纯 DEVICE_LOCAL（不含 HOST_VISIBLE 与 LAZILY_ALLOCATED，对应 MTLStorageModePrivate）；
     * 第二优先级回退至非 LAZILY_ALLOCATED 的 DEVICE_LOCAL 类型。
     */
    private static int findPrivateDeviceLocalMemoryType(VkDevice vkDevice, int typeBits, MemoryStack stack) {
        VkPhysicalDeviceMemoryProperties memProps = VkPhysicalDeviceMemoryProperties.calloc(stack);
        VK10.vkGetPhysicalDeviceMemoryProperties(vkDevice.getPhysicalDevice(), memProps);
        int count = memProps.memoryTypeCount();

        int forbiddenPrivate = VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK10.VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
        for (int i = 0; i < count; i++) {
            if ((typeBits & (1 << i)) == 0) {
                continue;
            }
            int flags = memProps.memoryTypes(i).propertyFlags();
            if ((flags & VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 && (flags & forbiddenPrivate) == 0) {
                return i;
            }
        }

        // 回退：至少排除 LAZILY_ALLOCATED（Memoryless）
        for (int i = 0; i < count; i++) {
            if ((typeBits & (1 << i)) == 0) {
                continue;
            }
            int flags = memProps.memoryTypes(i).propertyFlags();
            if ((flags & VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                    && (flags & VK10.VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) == 0) {
                return i;
            }
        }
        return -1;
    }

    private static void destroyPartial(VkDevice vkDevice, long imageView, long image, long memory) {
        if (imageView != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyImageView(vkDevice, imageView, null);
        }
        if (image != VK10.VK_NULL_HANDLE) {
            VK10.vkDestroyImage(vkDevice, image, null);
        }
        if (memory != VK10.VK_NULL_HANDLE) {
            VK10.vkFreeMemory(vkDevice, memory, null);
        }
    }

    int width() {
        return width;
    }

    int height() {
        return height;
    }

    int vkFormat() {
        return vkFormat;
    }

    long vkImage() {
        return vkImage;
    }

    long vkImageView() {
        return vkImageView;
    }

    long mtlTexturePtr() {
        return mtlTexturePtr;
    }

    int currentLayout() {
        return currentLayout;
    }

    void setCurrentLayout(int layout) {
        this.currentLayout = layout;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        mtlTexturePtr = 0L;
        destroyPartial(vkDevice, vkImageView, vkImage, vkMemory);
        vkImageView = VK10.VK_NULL_HANDLE;
        vkImage = VK10.VK_NULL_HANDLE;
        vkMemory = VK10.VK_NULL_HANDLE;
    }
}
