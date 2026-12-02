package com.xiaoai.metalfx.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

/**
 * 访问 RenderPearl {@code VulkanCommandEncoder} 私有 {@code commandBuffer()} 方法，
 * 以便在同一主命令缓冲内零同步录制世界颜色捕获与运动矢量计算着色器。
 */
@Mixin(value = VulkanCommandEncoder.class, remap = false)
public interface AccessorVulkanCommandEncoder {
    // 获取（或在需要时开启）当前帧正在录制的主 VkCommandBuffer
    @Invoker("commandBuffer")
    VkCommandBuffer xiaoai$commandBuffer();
}
