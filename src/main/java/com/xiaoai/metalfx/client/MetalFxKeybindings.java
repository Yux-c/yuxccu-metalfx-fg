package com.xiaoai.metalfx.client;

import com.mojang.blaze3d.platform.InputConstants;
import com.xiaoai.metalfx.client.MetalFxConfig.FgScalePreset;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.minecraft.ChatFormatting;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;

/**
 * Yuxccu's MetalFX Frame Gen 快捷键绑定：
 * 使用 {@code <} / {@code >}（{@code KEY_COMMA} / {@code KEY_PERIOD}）双向循环 5 档帧生成
 * （{@code 50% ↔ 62.5% ↔ 75% ↔ 100% ↔ OFF}），并即时持久化至 JSON 配置。
 */
public final class MetalFxKeybindings {
    public static final KeyMapping.Category CATEGORY = KeyMapping.Category.register(
            Identifier.fromNamespaceAndPath("yuxccu_metalfx_fg", "main")
    );

    private static KeyMapping prevPresetKey;
    private static KeyMapping nextPresetKey;
    private static boolean registered = false;

    private MetalFxKeybindings() {
    }

    /** 注册 < / > 帧生成快捷键及每 Tick 消费监听 */
    public static void register() {
        if (registered) {
            return;
        }
        registered = true;

        prevPresetKey = KeyMappingHelper.registerKeyMapping(new KeyMapping(
                "key.yuxccu_metalfx_fg.prev_preset",
                InputConstants.Type.KEYBOARD,
                InputConstants.KEY_COMMA,
                CATEGORY
        ));

        nextPresetKey = KeyMappingHelper.registerKeyMapping(new KeyMapping(
                "key.yuxccu_metalfx_fg.next_preset",
                InputConstants.Type.KEYBOARD,
                InputConstants.KEY_PERIOD,
                CATEGORY
        ));

        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            while (prevPresetKey != null && prevPresetKey.consumeClick()) {
                handleStepFgPreset(client, -1);
            }
            while (nextPresetKey != null && nextPresetKey.consumeClick()) {
                handleStepFgPreset(client, +1);
            }
        });
    }

    private static void handleStepFgPreset(Minecraft client, int delta) {
        String unavailable = MetalFxConfig.getUnavailableReason();
        if (unavailable != null) {
            sendUnavailableToast(client, unavailable);
            return;
        }

        FgScalePreset next = MetalFxConfig.stepScalePreset(delta);
        // 切换帧生成档位或开关状态后立即重置插值历史，避免过渡帧混影或尺寸突变伪影
        MetalFxController.requestHistoryReset();

        if (client != null && client.player != null) {
            Component presetName = Component.translatable(next.translationKey());
            String toastKey = next.isOff() ? "yuxccu_metalfx_fg.toast.preset_off" : "yuxccu_metalfx_fg.toast.preset_on";
            client.player.sendOverlayMessage(
                    Component.translatable(toastKey, presetName, next.indexOneBased(), FgScalePreset.totalCount())
            );
        }
    }

    private static void sendUnavailableToast(Minecraft client, String unavailable) {
        if (client != null && client.player != null) {
            client.player.sendOverlayMessage(
                    Component.translatable("yuxccu_metalfx_fg.toast.unavailable", unavailable)
                            .withStyle(ChatFormatting.RED)
            );
        }
    }
}
