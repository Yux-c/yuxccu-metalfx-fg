package com.xiaoai.metalfx.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanGpuSurface;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.Constant;
import org.spongepowered.asm.mixin.injection.ModifyConstant;

/**
 * 将 {@code VulkanGpuSurface.acquireSemaphores} 环形信号量数组由默认 2 扩展为 6：
 * 在 v0.2.0 三帧并发管线 + 每真实帧 2 次交换链获取（插值帧 N-0.5 与真实帧 N）模式下，
 * 6 个二值信号量可彻底避免任何仍在 GPU 队列等待中的获取信号量被提前复用。
 */
@Mixin(value = VulkanGpuSurface.class, remap = false)
public abstract class MixinVulkanGpuSurface {
    // VulkanGpuSurface.<init> 中唯一的 int 常量 2 即 new long[2]（acquireSemaphores）；创建与销毁循环均动态读取 arraylength
    @ModifyConstant(method = "<init>", constant = @Constant(intValue = 2))
    private static int xiaoai$expandAcquireSemaphoreRing(int original) {
        return 6;
    }
}
