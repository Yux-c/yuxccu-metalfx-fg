package com.xiaoai.metalfx.mixin;

import com.mojang.renderpearl.backend.api.GpuDeviceBackend;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/**
 * 访问 RenderPearl {@code FrontendGpuDevice} 内部持有的底层后端设备句柄（{@code VulkanDevice}）。
 */
@Mixin(value = FrontendGpuDevice.class, remap = false)
public interface AccessorFrontendGpuDevice {
    // 获取底层 GpuDeviceBackend（在 Vulkan 后端下为 VulkanDevice）
    @Accessor("backend")
    GpuDeviceBackend xiaoai$getBackend();
}
