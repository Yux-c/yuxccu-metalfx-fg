package com.xiaoai.metalfx.client;

import com.xiaoai.metalfx.client.MetalFxConfig.FgScalePreset;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

import java.util.Locale;

/**
 * 零外部配置库依赖的原生 MC 26.3 MetalFX 2x 帧生成配置界面（由 Mod Menu 打开）。
 * 支持实时切换 5 档插值预设（自动持久化至 {@code config/yuxccu-metalfx-fg.json}）、一键恢复默认与查看实时硬件/帧率状态。
 */
public final class MetalFxConfigScreen extends Screen {
    private static final int COLOR_TITLE = 0xFFFFFFFF;
    private static final int COLOR_ACTIVE = 0xFF55FF55;
    private static final int COLOR_WARN = 0xFFFFFF55;
    private static final int COLOR_ERROR = 0xFFFF5555;
    private static final int COLOR_MUTED = 0xFFAAAAAA;
    private static final int COLOR_HINT = 0xFFD0D0D0;

    private final Screen parent;
    private CycleButton<FgScalePreset> presetButton;
    private Button resetButton;
    private int controlsBaseY;

    public MetalFxConfigScreen(Screen parent) {
        super(Component.translatable("yuxccu_metalfx_fg.screen.title"));
        this.parent = parent;
    }

    @Override
    protected void init() {
        int centerX = this.width / 2;
        this.controlsBaseY = Math.max(82, this.height / 2 - 34);
        boolean editable = !MetalFxConfig.isJvmDisabled() && MetalFxConfig.getUnavailableReason() == null;

        // 5 档帧生成预设循环按钮：实时生效、持久化 JSON 并重置插值历史
        this.presetButton = CycleButton.<FgScalePreset>builder(
                        preset -> Component.translatable(preset.translationKey()),
                        MetalFxConfig::getScalePreset
                )
                .withValues(FgScalePreset.values())
                .create(
                        centerX - 110,
                        this.controlsBaseY,
                        220,
                        20,
                        Component.translatable("yuxccu_metalfx_fg.screen.preset"),
                        (button, value) -> {
                            MetalFxConfig.setScalePreset(value);
                            MetalFxController.requestHistoryReset();
                        }
                );
        this.presetButton.active = editable;
        this.addRenderableWidget(this.presetButton);

        // 重置默认按钮（恢复 PERF 50% 并同步循环按钮显示）
        this.resetButton = Button.builder(
                        Component.translatable("yuxccu_metalfx_fg.screen.reset"),
                        button -> {
                            MetalFxConfig.setScalePreset(FgScalePreset.PERF);
                            if (this.presetButton != null) {
                                this.presetButton.setValue(FgScalePreset.PERF);
                            }
                            MetalFxController.requestHistoryReset();
                        }
                )
                .bounds(centerX - 110, this.controlsBaseY + 28, 106, 20)
                .build();
        this.resetButton.active = editable;
        this.addRenderableWidget(this.resetButton);

        // 完成按钮：返回上一级屏幕
        Button doneButton = Button.builder(CommonComponents.GUI_DONE, button -> this.onClose())
                .bounds(centerX + 4, this.controlsBaseY + 28, 106, 20)
                .build();
        this.addRenderableWidget(doneButton);
    }

    @Override
    public void extractRenderState(GuiGraphicsExtractor graphics, int mouseX, int mouseY, float partialTick) {
        super.extractRenderState(graphics, mouseX, mouseY, partialTick);

        int centerX = this.width / 2;
        graphics.centeredText(this.font, this.title, centerX, 24, COLOR_TITLE);

        // 实时运行与硬件诊断状态行（区分激活、待机、关闭、JVM 禁用与硬件不可用）
        Component statusLine;
        int statusColor;
        String unavailable = MetalFxConfig.getUnavailableReason();
        if (MetalFxConfig.isJvmDisabled()) {
            statusLine = Component.translatable("yuxccu_metalfx_fg.screen.status_jvm_disabled");
            statusColor = COLOR_WARN;
        } else if (unavailable != null) {
            statusLine = Component.translatable("yuxccu_metalfx_fg.screen.status_unavailable", unavailable);
            statusColor = COLOR_ERROR;
        } else if (!MetalFxConfig.isEnabled()) {
            statusLine = Component.translatable("yuxccu_metalfx_fg.screen.status_off");
            statusColor = COLOR_MUTED;
        } else if (MetalFxConfig.isLastFrameInterpolated()) {
            String gpuMs = String.format(Locale.ROOT, "%.2f", MetalFxConfig.getLastInterpGpuMs());
            statusLine = Component.translatable(
                    "yuxccu_metalfx_fg.screen.status_active",
                    Component.translatable(MetalFxConfig.getScalePreset().translationKey()),
                    MetalFxConfig.getRealFps(),
                    MetalFxConfig.getDisplayedFps(),
                    gpuMs,
                    MetalFxConfig.getActiveDepthSource()
            );
            statusColor = COLOR_ACTIVE;
        } else {
            statusLine = Component.translatable(
                    "yuxccu_metalfx_fg.screen.status_standby",
                    Component.translatable(MetalFxConfig.getScalePreset().translationKey())
            );
            statusColor = COLOR_ACTIVE;
        }
        graphics.centeredText(this.font, statusLine, centerX, 46, statusColor);

        // 底部操作说明与原生真实帧保护提示
        int infoY = this.controlsBaseY + 62;
        graphics.centeredText(
                this.font,
                Component.translatable("yuxccu_metalfx_fg.screen.hotkey_hint"),
                centerX,
                infoY,
                COLOR_HINT
        );
        graphics.centeredText(
                this.font,
                Component.translatable("yuxccu_metalfx_fg.screen.native_info"),
                centerX,
                infoY + 14,
                COLOR_MUTED
        );
        graphics.centeredText(
                this.font,
                Component.translatable("yuxccu_metalfx_fg.screen.config_path"),
                centerX,
                infoY + 28,
                COLOR_MUTED
        );
    }

    @Override
    public void onClose() {
        if (this.minecraft != null && this.minecraft.gui != null) {
            this.minecraft.gui.setScreen(this.parent);
        }
    }
}
