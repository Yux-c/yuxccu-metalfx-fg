# Yuxccu's MetalFX Frame Gen (`v1.0.0`)

**English** | [简体中文](#简体中文)

Native **Apple Silicon MetalFX 2× Frame Generation** (`MTLFXFrameInterpolator`) bridged directly onto **Minecraft 26.3**'s native RenderPearl Vulkan + MoltenVK backend via `VK_EXT_metal_objects` zero-copy GPU synchronization.

---

## Overview

`Yuxccu's MetalFX Frame Gen` doubles perceived frame rate on Apple Silicon Macs by exporting Vulkan swapchain/scene images and shared events straight to Apple's hardware `MTLFXFrameInterpolator` with zero CPU readback. Real frames always render at **100% native resolution**, while interpolated frames are generated in real time with full HUD/UI isolation and anti-ghosting protections.

## Requirements

- **Hardware**: Apple Silicon Mac (**M1 / M2 / M3 / M4 / M5**, `arm64` only — Intel Macs, Windows, and Linux are not supported)
- **OS**: **macOS 26.0+** (Metal 4 `MTLFXFrameInterpolator`; macOS 27+ enables enhanced camera metadata automatically)
- **Minecraft**: `26.3` (client-side only)
- **Mod Loader**: Fabric Loader `>= 0.19.0` + Fabric API
- **Runtime**: Java 25 (`arm64`)
- **Graphics Backend**: Native Vulkan enabled (`preferredGraphicsBackend: "vulkan"` in `options.txt` or Video Settings)
- **Optional Compatibility**: Vitrail Shaders, Voxy LODs, Yes Steve Model (YSM), and Mod Menu

## Features & Controls

- **In-Game 5-Preset Hotkeys**: Press `<` (`,`) / `>` (`.`) to cycle interpolation resolution presets live (`50%` / `62.5%` / `75%` / `100%` / `OFF`, rebindable under *Controls → Key Binds → Yuxccu's MetalFX Frame Gen*).
- **Zero-Dependency Mod Menu Screen & JSON Persistence**: Native Minecraft 26.3 config screen accessible via Mod Menu (no Cloth Config / YACL required) with automatic persistence to `config/yuxccu-metalfx-fg.json`.
- **Optional JVM Overrides**:
  - `-Dmetalfx.fg=off` — Disable frame generation for the session without altering your saved config.
  - `-Dmetalfx.fg.scale=perf|balanced|quality|native|off` — Override the startup preset (`perf` = `50%`, `balanced` = `62.5%`, `quality` = `75%`, `native` = `100%`, `off` = `OFF`).
- **Visual Artifact Protections**:
  - Real frames always render at **100% native resolution** (scaling presets apply only to the interpolated frames).
  - **Crisp Native HUD**: HUD, chat, crosshair, and F3 debug text are isolated via MetalFX `uiTextureComposited`.
  - **Anti-Flicker & Anti-Ghosting**: Analytic sky-ray motion vectors prevent sky/cloud shimmer, `textureGather` depth protection prevents foliage/leaf shimmering, first-person hand depth lock stabilizes held items, and third-person player AABB protection eliminates character ghosting.

## Verified Benchmarks (Apple M5, `3024×1964` Retina)

| Scenario | Native FPS | With MetalFX FG (`50%` Preset) | MetalFX GPU Time |
|---|---:|---:|---:|
| Complementary Unbound + Vitrail (75% FSR1) + Voxy 512c | `40–49 FPS` | **`80–105+ FPS`** | `~2.4–2.7 ms` |
| Pure Vanilla Vulkan | `~200 FPS` | **`400+ FPS`** | `~2.4 ms` |

## Native Binary Transparency & Reproducible Build

To ensure complete transparency and reproducibility (including for Modrinth review):

- The bundled native library `src/main/resources/natives/macos-arm64/libxiaoai_metalfx.dylib` is compiled directly from the open-source Objective-C++ file [`src/main/native/xiaoai_metalfx.mm`](src/main/native/xiaoai_metalfx.mm) in this repository.
- It is a thin ARC Objective-C++ JNI wrapper calling only Apple's system frameworks (`-weak_framework MetalFX`, `-framework Metal`, `-framework Foundation`), with **zero third-party native dependencies** and **zero network/filesystem telemetry**.
- Because `MetalFX.framework` is weak-linked with `-mmacosx-version-min=15.0`, the mod loads safely and disables itself cleanly on unsupported macOS versions or non-Vulkan backends.

### Rebuild Native Library (`libxiaoai_metalfx.dylib`)

Requires Xcode Command Line Tools (`clang++`) and an ARM64 JDK 25 (`JAVA_HOME`):

```bash
clang++ -std=c++20 -O2 -fobjc-arc -shared -arch arm64 -mmacosx-version-min=15.0 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" \
  -install_name @rpath/libxiaoai_metalfx.dylib \
  -weak_framework MetalFX -framework Metal -framework Foundation \
  src/main/native/xiaoai_metalfx.mm \
  -o src/main/resources/natives/macos-arm64/libxiaoai_metalfx.dylib
```

### Build Mod JAR

```bash
./gradlew clean build
```

The built mod JAR is output to `build/libs/yuxccu-metalfx-fg-1.0.0.jar`.

## License

MIT License — see [LICENSE](LICENSE).

---

<a id="简体中文"></a>

# Yuxccu's MetalFX Frame Gen（苹果原生帧生成 `v1.0.0`）

[English](#yuxccus-metalfx-frame-gen-v100) | **简体中文**

专为 **Apple Silicon（M 系列芯片）** 打造的原生 **MetalFX 2× 帧生成**（`MTLFXFrameInterpolator`）模组，通过 `VK_EXT_metal_objects` 零拷贝 GPU 同步直接桥接至 **Minecraft 26.3** 原生 RenderPearl Vulkan + MoltenVK 渲染后端。

## 简介

本模组无需任何 CPU 回读，将 Vulkan 场景纹理与共享事件零拷贝导出至苹果原生 `MTLFXFrameInterpolator` 硬件管线，实现近乎翻倍的流畅帧率。所有真实帧始终保持 **100% 原生分辨率**渲染，插值帧具备原生 HUD 隔离与多重防拖影/防闪烁保护。

## 运行要求

- **硬件**：Apple Silicon Mac（**M1 / M2 / M3 / M4 / M5**，`arm64` 架构；不支持 Intel Mac、Windows 或 Linux）
- **系统**：**macOS 26.0+**（Metal 4 `MTLFXFrameInterpolator`；macOS 27+ 自动启用相机元数据增强）
- **游戏版本**：Minecraft `26.3`（纯客户端模组）
- **加载器**：Fabric Loader `>= 0.19.0` + Fabric API
- **Java 环境**：Java 25（ARM64）
- **图形后端**：需启用原生 Vulkan 后端（在视频设置或 `options.txt` 中设置 `preferredGraphicsBackend: "vulkan"`）
- **可选兼容**：Vitrail 光影、Voxy 远景 LOD、Yes Steve Model（YSM）、Mod Menu

## 核心特性与操作

- **游戏内 5 档预设快捷键**：按 `<`（`,`）/ `>`（`.`）实时循环切换插值分辨率预设（`50% / 62.5% / 75% / 100% / 关闭`，可在*控制 → 按键绑定 → Yuxccu's MetalFX Frame Gen (苹果帧生成)* 中自由改键）。
- **零依赖 Mod Menu 设置界面与 JSON 配置持久化**：内置原生 MC 26.3 设置界面（无需安装 Cloth Config / YACL 等额外配置前置），修改后自动保存至 `config/yuxccu-metalfx-fg.json`。
- **可选 JVM 启动参数覆写**：
  - `-Dmetalfx.fg=off`：本次会话临时禁用帧生成（不覆盖配置文件）。
  - `-Dmetalfx.fg.scale=perf|balanced|quality|native|off`：本次会话指定启动预设（依次对应 `50% / 62.5% / 75% / 100% / 关闭`）。
- **画质与防伪影保护**：
  - 真实帧始终按 **100% 原生分辨率**输出，缩放预设仅作用于插值帧。
  - **锐利原生 HUD**：通过 MetalFX `uiTextureComposited` 完整隔离 HUD、聊天栏、准星与 F3 调试文字，无任何重影。
  - **全场景防闪烁与防拖影**：天空解析运动矢量消除天穹/云层抖动，`textureGather` 深度保护消除树叶闪烁，第一人称手持物品深度锁定，第三人称玩家 AABB 保护消除人物残影。

## 实测性能（Apple M5，`3024×1964` Retina）

| 测试场景 | 原生帧率 | 开启 MetalFX FG（`50%` 预设） | MetalFX GPU 耗时 |
|---|---:|---:|---:|
| Complementary Unbound + Vitrail（75% FSR1）+ Voxy 512 区块 | `40–49 FPS` | **`80–105+ FPS`** | `约 2.4–2.7 ms` |
| 原版纯净 Vulkan | `约 200 FPS` | **`400+ FPS`** | `约 2.4 ms` |

## 原生动态库透明说明与可复现构建

为保障开源透明与 Modrinth 审核可复现性：

- 打包内的原生库 `src/main/resources/natives/macos-arm64/libxiaoai_metalfx.dylib` 完全由本仓库开源文件 [`src/main/native/xiaoai_metalfx.mm`](src/main/native/xiaoai_metalfx.mm) 编译生成。
- 该文件为纯 Objective-C++ ARC 轻量 JNI 封装，仅链接苹果系统框架（弱链接 `MetalFX.framework` 及 `Metal.framework` / `Foundation.framework`），**不含任何第三方原生依赖**。
- 采用弱链接与 `-mmacosx-version-min=15.0` 构建，在不支持的 macOS 版本或非 Vulkan 后端下会安全静默回退而不崩溃。

### 重新编译原生动态库（`libxiaoai_metalfx.dylib`）

需安装 Xcode Command Line Tools（`clang++`）与 ARM64 版 JDK 25（`JAVA_HOME`）：

```bash
clang++ -std=c++20 -O2 -fobjc-arc -shared -arch arm64 -mmacosx-version-min=15.0 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" \
  -install_name @rpath/libxiaoai_metalfx.dylib \
  -weak_framework MetalFX -framework Metal -framework Foundation \
  src/main/native/xiaoai_metalfx.mm \
  -o src/main/resources/natives/macos-arm64/libxiaoai_metalfx.dylib
```

### 构建模组 JAR

```bash
./gradlew clean build
```

构建产物位于 `build/libs/yuxccu-metalfx-fg-1.0.0.jar`。

## 开源协议

基于 MIT License 开源，详见 [LICENSE](LICENSE)。
