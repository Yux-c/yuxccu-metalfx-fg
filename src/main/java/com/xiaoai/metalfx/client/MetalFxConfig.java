package com.xiaoai.metalfx.client;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.loader.api.FabricLoader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Yuxccu's MetalFX Frame Gen（{@code MTLFXFrameInterpolator}）统一配置、JSON 持久化与遥测状态。
 * <ul>
 *   <li>持久化配置文件：{@code config/yuxccu-metalfx-fg.json}（默认 {@code {"preset": "perf"}}）；</li>
 *   <li>JVM 参数（兼容新版与旧版）：{@code -Dmetalfx.fg=on|off}（回退 {@code -Dxiaoai.metalfx}）、
 *       {@code -Dmetalfx.fg.scale=perf|balanced|quality|native|off}（回退 {@code -Dxiaoai.metalfx.scale}）；</li>
 *   <li>热键与界面：{@code < / >} 或 Mod Menu 配置界面双向循环 5 档（{@code 50% ↔ 62.5% ↔ 75% ↔ 100% ↔ OFF}）。</li>
 * </ul>
 */
public final class MetalFxConfig {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Stats");
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final String CONFIG_FILE_NAME = "yuxccu-metalfx-fg.json";
    private static final Object CONFIG_IO_LOCK = new Object();

    // 每 15 秒向 latest.log 输出一条简洁运行状态遥测（仅在帧生成激活时触发）
    private static final long TELEMETRY_LOG_INTERVAL_NANOS = 15_000_000_000L;

    /**
     * MetalFX 帧生成 5 档统一循环档位（仅作用于插值帧 N-0.5；真实帧 N 始终保持 100% 原生分辨率直出；OFF 紧跟 100% 之后）。
     */
    public enum FgScalePreset {
        PERF("perf", 0.50f, "50%", "性能 50%", "Perf 50%"),
        BALANCED("balanced", 0.625f, "62.5%", "平衡 62.5%", "Balanced 62.5%"),
        QUALITY("quality", 0.75f, "75%", "画质 75%", "Quality 75%"),
        NATIVE("native", 1.00f, "100%", "原生 100%", "Native 100%"),
        OFF("off", 0.0f, "OFF", "关闭 OFF", "OFF");

        private static final FgScalePreset[] VALUES = values();

        private final String key;
        private final float scale;
        private final String shortLabel;
        private final String displayName;
        private final String englishName;

        FgScalePreset(String key, float scale, String shortLabel, String displayName, String englishName) {
            this.key = key;
            this.scale = scale;
            this.shortLabel = shortLabel;
            this.displayName = displayName;
            this.englishName = englishName;
        }

        public String key() {
            return this.key;
        }

        public float scale() {
            return this.scale;
        }

        public String shortLabel() {
            return this.shortLabel;
        }

        public String displayName() {
            return this.displayName;
        }

        public String englishName() {
            return this.englishName;
        }

        public String translationKey() {
            return "yuxccu_metalfx_fg.preset." + this.key;
        }

        public boolean isOff() {
            return this == OFF;
        }

        public int indexOneBased() {
            return this.ordinal() + 1;
        }

        public static int totalCount() {
            return VALUES.length;
        }

        /** 按 delta（+1 向右 / -1 向左）在 5 档环形表内循环切换 */
        public FgScalePreset step(int delta) {
            return VALUES[Math.floorMod(this.ordinal() + delta, VALUES.length)];
        }

        /** 解析档位字符串（JVM 参数或 JSON 配置），无法识别时回退默认 PERF (50%) */
        public static FgScalePreset parse(String raw) {
            if (raw == null || raw.isBlank()) {
                return PERF;
            }
            String norm = raw.trim().toLowerCase(Locale.ROOT);
            if (norm.endsWith("%")) {
                norm = norm.substring(0, norm.length() - 1).trim();
            }
            return switch (norm) {
                case "perf", "performance", "0.5", "0.50", "50" -> PERF;
                case "balanced", "balance", "0.625", "62.5" -> BALANCED;
                case "quality", "0.75", "75" -> QUALITY;
                case "native", "1", "1.0", "1.00", "100" -> NATIVE;
                case "off", "false", "0", "0.0", "disabled" -> OFF;
                default -> PERF;
            };
        }
    }

    // 启动参数硬开关：支持新版 -Dmetalfx.fg=off 并兼容旧版 -Dxiaoai.metalfx=off
    private static final boolean JVM_DISABLED = isOffProperty(
            getPropertyWithFallback("metalfx.fg", "xiaoai.metalfx")
    );
    // 可选会话级 JVM 档位覆盖：支持 -Dmetalfx.fg.scale=... 并兼容旧版 -Dxiaoai.metalfx.scale=...
    private static final String JVM_SCALE_OVERRIDE = getPropertyWithFallback("metalfx.fg.scale", "xiaoai.metalfx.scale");

    // 运行时 5 档帧生成预设（默认 PERF 50%，启动后由 loadConfig() 从 JSON 或 JVM 覆盖加载）
    private static volatile FgScalePreset scalePreset = JVM_DISABLED
            ? FgScalePreset.OFF
            : (JVM_SCALE_OVERRIDE != null ? FgScalePreset.parse(JVM_SCALE_OVERRIDE) : FgScalePreset.PERF);

    // 不可用原因（正常时为 null；用于在动作栏提示、Mod Menu 界面或 F3 面板给出清晰诊断）
    private static volatile String unavailableReason = JVM_DISABLED
            ? "Disabled via JVM flag (-Dmetalfx.fg=off)"
            : null;

    // 帧生成统计：真实 FPS、显示输出 FPS、插值耗时（ms）、插值分辨率与深度源
    private static volatile int realFps = 0;
    private static volatile int displayedFps = 0;
    private static volatile float lastInterpGpuMs = 0.0f;
    private static volatile boolean lastFrameInterpolated = false;
    private static volatile String activeDepthSource = "INIT";
    private static volatile int activeFgOutWidth = 0;
    private static volatile int activeFgOutHeight = 0;

    // 滑动 1 秒统计窗口与 15 秒遥测日志节流时间戳（仅在渲染线程更新）
    private static long windowStartNanos = 0L;
    private static int windowRealFrames = 0;
    private static int windowDisplayedFrames = 0;
    private static long lastTelemetryLogNanos = 0L;

    private MetalFxConfig() {
    }

    /**
     * 在客户端启动时加载 {@code config/yuxccu-metalfx-fg.json}：
     * <ul>
     *   <li>若存在 JVM 硬禁用（{@code -Dmetalfx.fg=off}）：保持 {@code OFF}，绝不改写磁盘配置；</li>
     *   <li>若显式传入 JVM 档位覆盖（{@code -Dmetalfx.fg.scale=...}）：本次会话生效，绝不改写磁盘配置；</li>
     *   <li>否则读取 JSON 配置文件；若文件不存在，则自动写出默认 {@code {"preset": "perf"}} 配置。</li>
     * </ul>
     */
    public static void loadConfig() {
        if (JVM_DISABLED) {
            scalePreset = FgScalePreset.OFF;
            return;
        }
        if (JVM_SCALE_OVERRIDE != null) {
            scalePreset = FgScalePreset.parse(JVM_SCALE_OVERRIDE);
            LOGGER.info("[XiaoAiMetalFX] 使用 JVM 参数覆盖本次会话档位: {}（不覆盖配置文件）", scalePreset.displayName());
            return;
        }

        synchronized (CONFIG_IO_LOCK) {
            Path configPath = resolveConfigPath();
            if (configPath == null) {
                return;
            }
            if (!Files.isRegularFile(configPath)) {
                scalePreset = FgScalePreset.PERF;
                saveConfigLocked(configPath, scalePreset);
                return;
            }
            try {
                String json = Files.readString(configPath, StandardCharsets.UTF_8);
                JsonElement root = JsonParser.parseString(json);
                if (root != null && root.isJsonObject()) {
                    JsonObject obj = root.getAsJsonObject();
                    JsonElement presetEl = obj.get("preset");
                    if (presetEl != null && presetEl.isJsonPrimitive()) {
                        scalePreset = FgScalePreset.parse(presetEl.getAsString());
                        return;
                    }
                }
                scalePreset = FgScalePreset.PERF;
            } catch (Throwable t) {
                LOGGER.warn("[XiaoAiMetalFX] 读取配置文件 {} 失败，回退默认档位 PERF 50%: {}", configPath, t.getMessage());
                scalePreset = FgScalePreset.PERF;
            }
        }
    }

    /** 以原子临时文件替换方式持久化当前档位至 {@code config/yuxccu-metalfx-fg.json} */
    private static void saveConfig(FgScalePreset preset) {
        if (JVM_DISABLED || preset == null) {
            return;
        }
        synchronized (CONFIG_IO_LOCK) {
            Path configPath = resolveConfigPath();
            if (configPath != null) {
                saveConfigLocked(configPath, preset);
            }
        }
    }

    private static void saveConfigLocked(Path configPath, FgScalePreset preset) {
        Path tmpPath = configPath.resolveSibling(CONFIG_FILE_NAME + ".tmp");
        try {
            Path parentDir = configPath.getParent();
            if (parentDir != null) {
                Files.createDirectories(parentDir);
            }
            JsonObject obj = new JsonObject();
            obj.addProperty("preset", preset.key());
            String content = GSON.toJson(obj) + "\n";
            Files.writeString(tmpPath, content, StandardCharsets.UTF_8);
            try {
                Files.move(tmpPath, configPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException ignored) {
                Files.move(tmpPath, configPath, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException | RuntimeException e) {
            LOGGER.warn("[XiaoAiMetalFX] 保存配置文件 {} 失败: {}", configPath, e.getMessage());
            try {
                Files.deleteIfExists(tmpPath);
            } catch (IOException ignored) {
            }
        }
    }

    private static Path resolveConfigPath() {
        try {
            return FabricLoader.getInstance().getConfigDir().resolve(CONFIG_FILE_NAME);
        } catch (Throwable t) {
            return null;
        }
    }

    public static boolean isJvmDisabled() {
        return JVM_DISABLED;
    }

    /** 当且仅当未通过 JVM 硬禁用且帧生成档位非 OFF 时开启 2x 帧生成 */
    public static boolean isEnabled() {
        return !JVM_DISABLED && scalePreset != FgScalePreset.OFF;
    }

    public static FgScalePreset getScalePreset() {
        return scalePreset;
    }

    /** 显式设置帧生成档位并立即持久化至 JSON 配置文件（供 Mod Menu 配置界面调用） */
    public static void setScalePreset(FgScalePreset next) {
        if (JVM_DISABLED || next == null) {
            return;
        }
        scalePreset = next;
        saveConfig(next);
    }

    /** 按方向（-1 为 < 向左，+1 为 > 向右）切换 5 档帧生成预设，持久化并返回新档位 */
    public static FgScalePreset stepScalePreset(int delta) {
        if (JVM_DISABLED) {
            scalePreset = FgScalePreset.OFF;
            return FgScalePreset.OFF;
        }
        FgScalePreset next = scalePreset.step(delta);
        scalePreset = next;
        saveConfig(next);
        return next;
    }

    public static void setActiveFgResolution(int width, int height) {
        activeFgOutWidth = Math.max(0, width);
        activeFgOutHeight = Math.max(0, height);
    }

    public static int getActiveFgOutWidth() {
        return activeFgOutWidth;
    }

    public static int getActiveFgOutHeight() {
        return activeFgOutHeight;
    }

    public static void setUnavailableReason(String reason) {
        unavailableReason = reason;
    }

    public static String getUnavailableReason() {
        return unavailableReason;
    }

    public static int getRealFps() {
        return realFps;
    }

    public static int getDisplayedFps() {
        return displayedFps;
    }

    public static float getLastInterpGpuMs() {
        return lastInterpGpuMs;
    }

    public static boolean isLastFrameInterpolated() {
        return lastFrameInterpolated;
    }

    public static String getActiveDepthSource() {
        return activeDepthSource;
    }

    public static void setActiveDepthSource(String source) {
        activeDepthSource = source;
    }

    /**
     * 每完成一次游戏主循环呈现时记录本次真实帧数（恒为 1）与实际呈现帧数（1 或 2）。
     */
    public static void recordPresentStats(int presentedCount, float interpGpuMs, boolean interpolated) {
        lastFrameInterpolated = interpolated;
        if (interpGpuMs >= 0.0f && Float.isFinite(interpGpuMs)) {
            lastInterpGpuMs = interpGpuMs;
        }
        long now = System.nanoTime();
        if (windowStartNanos == 0L) {
            windowStartNanos = now;
        }
        windowRealFrames += 1;
        windowDisplayedFrames += Math.max(1, presentedCount);
        long elapsed = now - windowStartNanos;
        if (elapsed >= 1_000_000_000L) {
            double secs = elapsed / 1_000_000_000.0;
            realFps = (int) Math.round(windowRealFrames / secs);
            displayedFps = (int) Math.round(windowDisplayedFrames / secs);
            windowStartNanos = now;
            windowRealFrames = 0;
            windowDisplayedFrames = 0;

            // 仅在 1 秒窗口刷新点检查 15 秒节流日志，热路径零额外分配，避免刷屏
            if (isEnabled() && lastFrameInterpolated && realFps > 0
                    && (lastTelemetryLogNanos == 0L || (now - lastTelemetryLogNanos) >= TELEMETRY_LOG_INTERVAL_NANOS)) {
                lastTelemetryLogNanos = now;
                String fgTag = (activeFgOutWidth > 0 && activeFgOutHeight > 0)
                        ? String.format(Locale.ROOT, "[%s %dx%d]", scalePreset.shortLabel(), activeFgOutWidth, activeFgOutHeight)
                        : String.format(Locale.ROOT, "[%s]", scalePreset.shortLabel());
                LOGGER.info("[XiaoAiMetalFX] 状态 {}: 真实 {} -> 显示 {} fps (插值 {}ms, {})",
                        fgTag, realFps, displayedFps,
                        String.format(Locale.ROOT, "%.2f", lastInterpGpuMs), activeDepthSource);
            }
        }
    }

    /** 格式化 F3 调试行显示文本（覆盖 ON、STANDBY、OFF 与不可用状态，并显示深度源） */
    public static String formatDebugLine() {
        if (unavailableReason != null) {
            return String.format(Locale.ROOT, "[MetalFX FG] N/A (%s)", unavailableReason);
        }
        if (!isEnabled()) {
            return String.format(Locale.ROOT, "[MetalFX FG] OFF | %d fps (< / >)", realFps);
        }
        FgScalePreset preset = scalePreset;
        String presetTag = (activeFgOutWidth > 0 && activeFgOutHeight > 0)
                ? String.format(Locale.ROOT, "[%s %dx%d]", preset.shortLabel(), activeFgOutWidth, activeFgOutHeight)
                : String.format(Locale.ROOT, "[%s]", preset.shortLabel());
        if (!lastFrameInterpolated) {
            return String.format(Locale.ROOT, "[MetalFX FG] STANDBY %s | %d fps (%s)", presetTag, realFps, activeDepthSource);
        }
        return String.format(
                Locale.ROOT,
                "[MetalFX FG] ON %s | %d -> %d fps (interp %.2fms, %s)",
                presetTag, realFps, displayedFps, lastInterpGpuMs, activeDepthSource
        );
    }

    private static String getPropertyWithFallback(String primary, String legacy) {
        String val = System.getProperty(primary);
        if (val != null && !val.isBlank()) {
            return val;
        }
        String fallback = System.getProperty(legacy);
        if (fallback != null && !fallback.isBlank()) {
            return fallback;
        }
        return null;
    }

    private static boolean isOffProperty(String value) {
        if (value == null) {
            return false;
        }
        String norm = value.trim().toLowerCase(Locale.ROOT);
        return norm.equals("off") || norm.equals("false") || norm.equals("0") || norm.equals("disabled");
    }
}
