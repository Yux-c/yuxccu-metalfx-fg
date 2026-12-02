package com.xiaoai.metalfx.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanGpuSurface;
import it.unimi.dsi.fastutil.longs.LongList;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/**
 * 暴露 {@code VulkanGpuSurface} 交换链图像句柄、获取/呈现二值信号量与尺寸，供 v0.2.0 零额外 submit 直写交换链双呈现使用。
 */
@Mixin(value = VulkanGpuSurface.class, remap = false)
public interface AccessorVulkanGpuSurface {
    @Accessor("swapchainImages")
    LongList xiaoai$getSwapchainImages();

    @Accessor("currentImageIndex")
    int xiaoai$getCurrentImageIndex();

    @Accessor("acquireSemaphores")
    long[] xiaoai$getAcquireSemaphores();

    @Accessor("currentAcquireSemaphore")
    int xiaoai$getCurrentAcquireSemaphore();

    @Accessor("presentSemaphores")
    long[] xiaoai$getPresentSemaphores();

    @Accessor("swapchainWidth")
    int xiaoai$getSwapchainWidth();

    @Accessor("swapchainHeight")
    int xiaoai$getSwapchainHeight();

    @Accessor("swapchainOutOfDate")
    boolean xiaoai$isSwapchainOutOfDate();
}
