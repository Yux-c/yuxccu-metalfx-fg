package com.xiaoai.metalfx.client;

import net.minecraft.ChatFormatting;
import net.minecraft.client.gui.components.debug.DebugScreenDisplayer;
import net.minecraft.client.gui.components.debug.DebugScreenEntries;
import net.minecraft.client.gui.components.debug.DebugScreenEntry;
import net.minecraft.resources.Identifier;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.chunk.LevelChunk;
import org.jspecify.annotations.Nullable;

/**
 * 向 MC 26.3 原生 F3 调试界面注册 MetalFX 2x 帧生成实时状态条目。
 */
public final class MetalFxDebugEntry {
    public static final Identifier ENTRY_ID = Identifier.fromNamespaceAndPath("yuxccu_metalfx_fg", "status");

    private static boolean registered = false;

    private MetalFxDebugEntry() {
    }

    /** 注册 F3 实时帧生成状态显示行 */
    public static void register() {
        if (registered) {
            return;
        }
        registered = true;
        DebugScreenEntries.register(ENTRY_ID, new DebugScreenEntry() {
            @Override
            public void display(
                    DebugScreenDisplayer lines,
                    @Nullable Level level,
                    @Nullable LevelChunk clientChunk,
                    @Nullable LevelChunk serverChunk
            ) {
                ChatFormatting color;
                if (MetalFxConfig.getUnavailableReason() != null) {
                    color = ChatFormatting.RED;
                } else if (MetalFxConfig.isLastFrameInterpolated()) {
                    color = ChatFormatting.GREEN;
                } else if (!MetalFxConfig.isEnabled()) {
                    color = ChatFormatting.GRAY;
                } else {
                    color = ChatFormatting.YELLOW;
                }
                lines.addLine(color + MetalFxConfig.formatDebugLine());
            }
        });
    }
}
