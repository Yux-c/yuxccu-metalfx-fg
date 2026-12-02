package com.xiaoai.metalfx.mixin;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.xiaoai.metalfx.client.MetalFxController;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 挂钩 {@code GameRenderer.renderLevel()} 与 {@code GameRenderer.render()} 捕获 2x 帧生成所需的纯净世界帧与深度：
 * <ul>
 *   <li>{@code renderLevel() -> render3dHud BEFORE}（原版无光影路径）：在 {@code render3dHud} 清空主深度前执行世界捕获，
 *       完整保留原版 Reverse-Z 世界深度；</li>
 *   <li>{@code render -> clearDepthTexture AFTER}（Vitrail 光影路径）：在 Vitrail 完成光影合成后执行世界捕获与深度提取。</li>
 * </ul>
 */
@Mixin(GameRenderer.class)
public abstract class MixinGameRenderer {
    @Shadow
    @Final
    private Minecraft minecraft;

    @Shadow
    @Final
    private RenderTarget mainRenderTarget;

    // 原版无光影路径：在 render3dHud 清空主深度前捕获纯净世界帧与 Reverse-Z 深度
    @Inject(
            method = "renderLevel()V",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/GameRenderer;render3dHud(Lnet/minecraft/client/renderer/state/level/CameraRenderState;Lnet/minecraft/client/renderer/state/level/PlayerRenderState;Lnet/minecraft/client/renderer/state/OptionsRenderState;Z)V"
            )
    )
    private void xiaoai$captureVanillaWorldBefore3dHud(CallbackInfo ci) {
        if (!MetalFxController.isVitrailPackActive() && !MetalFxController.isVitrailDepthActive()) {
            MetalFxController.onAfterWorldRender(this.minecraft, this.mainRenderTarget);
        }
    }

    // Vitrail 光影路径：在光影世界合成完成、GUI 绘制之前捕获世界帧与 Vitrail/Voxy 深度
    @Inject(
            method = "render",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/renderpearl/api/commands/CommandEncoder;clearDepthTexture(Lcom/mojang/renderpearl/api/textures/GpuTexture;D)V",
                    shift = At.Shift.AFTER
            )
    )
    private void xiaoai$captureWorldAfterVitrailScale(CallbackInfo ci) {
        if (MetalFxController.isVitrailDepthActive()) {
            MetalFxController.onAfterWorldRender(this.minecraft, this.mainRenderTarget);
        }
    }
}
