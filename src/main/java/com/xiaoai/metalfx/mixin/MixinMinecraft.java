package com.xiaoai.metalfx.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.device.GpuSurface;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.xiaoai.metalfx.client.MetalFxController;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 挂钩 {@code Minecraft.renderFrame(Z)V} 实现零 CPU 停顿的单一 {@code encoder.submit()} + 直写交换链 2x 双呈现：
 * <ol>
 *   <li>在 {@code windowSurface.blitFromTexture} 处仅录制 UI 捕获与时间轴信号（不额外调用 {@code submit()}）；</li>
 *   <li>在原版唯一的 {@code CommandEncoder.submit()} 返回后立即派发 MetalFX 插值并直写交换链完成 Present #1 / Present #2；</li>
 *   <li>在客户端退出关闭时释放全部 Vulkan/MetalFX 跨后端资源。</li>
 * </ol>
 */
@Mixin(Minecraft.class)
public abstract class MixinMinecraft {
    @Shadow
    @Final
    private GpuSurface windowSurface;

    @WrapOperation(
            method = "renderFrame(Z)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/renderpearl/api/device/GpuSurface;blitFromTexture(Lcom/mojang/renderpearl/api/commands/CommandEncoder;Lcom/mojang/renderpearl/api/textures/GpuTextureView;)V"
            )
    )
    private void xiaoai$prepareMetalFxBlit(
            GpuSurface windowSurface,
            CommandEncoder encoder,
            GpuTextureView mainColorView,
            Operation<Void> original
    ) {
        MetalFxController.handleSwapchainBlit(windowSurface, encoder, mainColorView, original);
    }

    @WrapOperation(
            method = "renderFrame(Z)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/renderpearl/api/commands/CommandEncoder;submit()V"
            )
    )
    private void xiaoai$dispatchMetalFxAfterSingleSubmit(
            CommandEncoder encoder,
            Operation<Void> original
    ) {
        // 先执行每真实帧唯一一次 RenderPearl encoder.submit()，彻底避免 MAX_SUBMITS_IN_FLIGHT=2 引发的 CPU 阻塞
        original.call(encoder);
        // 紧随主提交后在独立交换链提交路径中执行 MetalFX 插值与直写双呈现
        MetalFxController.onAfterMainSubmit(this.windowSurface);
    }

    // 客户端关闭退出前安全释放原生插值器与导出纹理
    @Inject(method = "close", at = @At("HEAD"))
    private void xiaoai$shutdownMetalFxOnClose(CallbackInfo ci) {
        MetalFxController.shutdown();
    }
}
