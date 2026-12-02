package com.xiaoai.metalfx.client;

import com.terraformersmc.modmenu.api.ConfigScreenFactory;
import com.terraformersmc.modmenu.api.ModMenuApi;

/**
 * Mod Menu 可选配置界面入口：
 * 仅在检测到 Mod Menu 时由其按需反射加载，未安装 Mod Menu 的纯原版/光影客户端零运行时依赖、零类加载开销。
 */
public final class MetalFxModMenuIntegration implements ModMenuApi {
    @Override
    public ConfigScreenFactory<?> getModConfigScreenFactory() {
        return MetalFxConfigScreen::new;
    }
}
