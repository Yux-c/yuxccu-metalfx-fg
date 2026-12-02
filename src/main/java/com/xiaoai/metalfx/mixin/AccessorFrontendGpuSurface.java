package com.xiaoai.metalfx.mixin;

import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import com.mojang.renderpearl.frontend.FrontendGpuSurface;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/**
 * 解包 RenderPearl {@code FrontendGpuSurface} 底层后端，并在直写交换链 Blit 后同步 {@code hasBlittedTexture} 校验标记。
 */
@Mixin(value = FrontendGpuSurface.class, remap = false)
public interface AccessorFrontendGpuSurface {
    @Accessor("backend")
    GpuSurfaceBackend xiaoai$getBackend();

    @Accessor("hasBlittedTexture")
    void xiaoai$setHasBlittedTexture(boolean value);
}
