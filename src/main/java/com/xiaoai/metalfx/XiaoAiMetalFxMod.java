package com.xiaoai.metalfx;

import com.xiaoai.metalfx.client.MetalFxConfig;
import com.xiaoai.metalfx.client.MetalFxDebugEntry;
import com.xiaoai.metalfx.client.MetalFxKeybindings;
import com.xiaoai.metalfx.nativebridge.MetalFxNative;
import net.fabricmc.api.ClientModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Yuxccu's MetalFX Frame Gen（Apple Silicon 原生 2x 帧生成）客户端入口。
 * 负责加载持久化配置、预加载内嵌 JNI 动态库、注册 {@code < / >} 5 档帧生成快捷键及 F3 实时状态行。
 */
public final class XiaoAiMetalFxMod implements ClientModInitializer {
    public static final String MOD_ID = "yuxccu_metalfx_fg";
    public static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX");

    @Override
    public void onInitializeClient() {
        // 优先加载 JSON 持久化配置（保留 JVM 参数硬禁用/覆盖优先级）
        MetalFxConfig.loadConfig();
        MetalFxKeybindings.register();
        MetalFxDebugEntry.register();

        if (MetalFxConfig.isJvmDisabled()) {
            LOGGER.info("[XiaoAiMetalFX] 检测到 JVM 禁用参数 (-Dmetalfx.fg=off / -Dxiaoai.metalfx=off)，2x 帧生成保持关闭状态");
            return;
        }

        boolean nativeOk = MetalFxNative.isLoaded();
        if (!nativeOk) {
            MetalFxConfig.setUnavailableReason("原生 MetalFX 动态库未加载（需 macOS 26+ arm64）");
            LOGGER.warn("[XiaoAiMetalFX] 原生 MetalFX 动态库加载失败，2x 帧生成管线已自动禁用");
        } else {
            LOGGER.info("[XiaoAiMetalFX] v1.0.0 初始化完成：原生 MetalFX 动态库已就绪（当前档位 {}，< / > 实时切换 5 档）",
                    MetalFxConfig.getScalePreset().displayName());
        }
    }
}
