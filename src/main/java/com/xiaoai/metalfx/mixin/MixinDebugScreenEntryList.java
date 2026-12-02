package com.xiaoai.metalfx.mixin;

import com.xiaoai.metalfx.client.MetalFxDebugEntry;
import net.minecraft.client.gui.components.debug.DebugScreenEntryList;
import net.minecraft.resources.Identifier;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.List;

/**
 * 在 F3 调试面板可见时自动将小爱 MetalFX 帧生成状态行加入当前展示列表，免去手动配置 F3 条目。
 */
@Mixin(DebugScreenEntryList.class)
public abstract class MixinDebugScreenEntryList {
    @Shadow
    @Final
    private List<Identifier> currentlyEnabled;

    @Shadow
    public abstract boolean isOverlayVisible();

    @Inject(
            method = "rebuildCurrentList",
            at = @At(value = "INVOKE", target = "Ljava/util/List;sort(Ljava/util/Comparator;)V")
    )
    private void xiaoai$ensureMetalFxDebugVisible(CallbackInfo ci) {
        if (this.isOverlayVisible() && !this.currentlyEnabled.contains(MetalFxDebugEntry.ENTRY_ID)) {
            this.currentlyEnabled.add(MetalFxDebugEntry.ENTRY_ID);
        }
    }
}
