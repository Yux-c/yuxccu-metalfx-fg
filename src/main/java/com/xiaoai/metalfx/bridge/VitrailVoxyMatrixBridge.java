package com.xiaoai.metalfx.bridge;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.joml.Vector3d;
import org.joml.Vector3dc;
import org.joml.Vector3f;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Field;
import java.lang.reflect.Method;

/**
 * Vitrail 光影 + Voxy (vkxy) + 原版 MC 26.3 矩阵与深度纹理零编译依赖桥接层。
 *
 * <p>全部 Vitrail / Voxy 类均通过一次性 {@code Class.forName} + 缓存 {@code MethodHandle} 访问：
 * <ul>
 *   <li>Vitrail 激活时：提取 {@code PackDepth.scene()}（{@code depthtex0}，Standard-Z [0,1]）、
 *       {@code ViewMatrices} 当前/上一帧 OpenGL 投影与视图矩阵、{@code rendered} Reverse-Z 投影（供 MetalFX 27+）、
 *       以及 {@code FrameState.cameraPositionUnshifted()} 未取模世界坐标（避免跨 1024 边界误判传送）；</li>
 *   <li>Voxy 激活时：提取 {@code VitrailBridgeHooks.getVoxyOpaqueDepthView()}（{@code vxDepthTexOpaque}）与
 *       {@code VitrailVoxyUniformState} 的 {@code vxViewProjInv}/{@code vxViewProjPrev}；</li>
 *   <li>无光影回退时：提取原版 {@code mainRenderTarget.getDepthTextureView()}（Reverse-Z [1,0]）与
 *       {@code CameraRenderState} 矩阵并在桥接层内部维护上一帧历史；</li>
 *   <li>同时提取玩家当前/上一帧位置、第三人称 YSM 扩展包围盒与视角突变/传送检测，用于历史重置与抗扭曲。</li>
 * </ul></p>
 */
public final class VitrailVoxyMatrixBridge {
    private static final Logger LOGGER = LoggerFactory.getLogger("XiaoAiMetalFX-Bridge");

    // 传送判定阈值（> 8 方块）与视角突变判定阈值（cos(60°) = 0.5）
    private static final double TELEPORT_RESET_BLOCKS_SQ = 8.0 * 8.0;
    private static final float CAMERA_SNAP_COS_THRESHOLD = 0.5f;

    // 零堆分配每帧提取结果容器
    public static final class ExtractedFrame {
        public long vanillaDepthVkView;
        public int vanillaDepthW;
        public int vanillaDepthH;
        // false = Standard-Z [0,1]（Vitrail depthtex0）；true = Reverse-Z [1,0]（原版 mainRenderTarget.depth）
        public boolean vanillaDepthReversed;

        public boolean hasVoxy;
        public long voxyDepthVkView;
        public int voxyDepthW;
        public int voxyDepthH;

        // 供 motion_depth_gen.comp 使用的当前逆 ViewProj、当前 ViewProj 与上一帧 ViewProj（与对应深度约定严格匹配）
        public final Matrix4f currInvViewProj = new Matrix4f();
        public final Matrix4f currViewProj = new Matrix4f();
        public final Matrix4f prevViewProj = new Matrix4f();
        public final Matrix4f vxCurrInvViewProj = new Matrix4f();
        public final Matrix4f vxPrevViewProj = new Matrix4f();
        // true = OpenGL [-1,1] 裁剪深度（Vitrail gbufferProjection）；false = Vulkan [0,1]（原版 RenderPearl Reverse-Z）
        public boolean vanillaClipOpenGL;

        // 供 MetalFX (macOS 27+) 使用的列主序 worldToView & Reverse-Z viewToClip 矩阵
        public final float[] worldToView16 = new float[16];
        public final float[] viewToClip16 = new float[16];

        // 相机与玩家帧间位移（curr - prev，单位：世界方块）
        public float camDeltaX;
        public float camDeltaY;
        public float camDeltaZ;

        public float playerDeltaX;
        public float playerDeltaY;
        public float playerDeltaZ;

        // 相机相对坐标下的第三人称玩家扩展包围盒（YSM 防扭曲）
        public boolean hasPlayerAabb;
        public float playerAabbMinX;
        public float playerAabbMinY;
        public float playerAabbMinZ;
        public float playerAabbMaxX;
        public float playerAabbMaxY;
        public float playerAabbMaxZ;

        public boolean isFirstPerson;
        public float handDepthThreshold;

        // 相机标量元数据（供 MTLFXFrameInterpolator）
        public float nearPlane;
        public float farPlane;
        public float fovDeg;
        public float aspect;
        public float jitterX;
        public float jitterY;

        // 本帧是否触发了需要重置 MetalFX 历史的条件（维度切换、传送、大角度甩镜、首次初始化或切换光影）
        public boolean shouldResetHistory;
        // 深度来源标签（用于 F3 调试显示，如 Vitrail+Voxy / Vitrail / Vanilla）
        public String depthSourceLabel = "Vanilla";
    }

    // Vitrail 反射句柄（一次性解析，热路径零反射分配）
    private static boolean vitrailProbed = false;
    private static boolean vitrailAvailable = false;
    private static MethodHandle mhPackChainActive;
    private static MethodHandle mhPackChainTargets;
    private static MethodHandle mhPackChainValues;
    private static MethodHandle mhColorTargetsDepth;
    private static MethodHandle mhPackDepthScene;
    private static MethodHandle mhPackValuesState;
    private static MethodHandle mhFrameStateView;
    private static MethodHandle mhFrameStateCamUnshifted;
    private static MethodHandle mhFrameStatePrevCamUnshifted;
    private static MethodHandle mhFrameStateNear;
    private static MethodHandle mhFrameStateFar;
    private static MethodHandle mhViewGbufferProj;
    private static MethodHandle mhViewGbufferMV;
    private static MethodHandle mhViewPrevProj;
    private static MethodHandle mhViewPrevMV;
    private static MethodHandle mhViewRenderedProj;

    // Voxy (vkxy) 反射句柄（一次性解析）
    private static boolean voxyProbed = false;
    private static boolean voxyAvailable = false;
    private static MethodHandle mhVoxyRenderedOpaque;
    private static MethodHandle mhVoxyOpaqueDepth;
    private static MethodHandle mhVoxyViewProjInv;
    private static MethodHandle mhVoxyViewProjPrev;

    // 跨帧历史状态（用于原版回退、传送/甩镜/切维检测与玩家速度追踪）
    private ClientLevel lastLevel = null;
    private boolean lastVitrailMode = false;
    private boolean hasPrevVanillaMatrices = false;
    private final Matrix4f prevVanillaProj = new Matrix4f();
    private final Matrix4f prevVanillaMV = new Matrix4f();
    private final Vector3d prevVanillaCamPos = new Vector3d();

    private boolean hasPrevForward = false;
    private final Vector3f prevForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private final Vector3f currForward = new Vector3f(0.0f, 0.0f, -1.0f);

    private boolean hasPrevPlayerPos = false;
    private final Vector3d prevPlayerPos = new Vector3d();

    private final Matrix4f scratchCurrVP = new Matrix4f();
    private final Matrix4f scratchPrevVP = new Matrix4f();

    /** 查询当前是否存在激活中的 Vitrail 光影包（即使首帧 PackDepth.scene() 尚未填充也立即返回 true，避免原版钩子重复捕获） */
    public boolean isVitrailPackActive() {
        ensureVitrailHandles();
        if (!vitrailAvailable) {
            return false;
        }
        try {
            return mhPackChainActive.invoke() != null;
        } catch (Throwable t) {
            return false;
        }
    }

    /** 查询当前是否存在激活中的 Vitrail 光影包且其 PackDepth.scene() 可用 */
    public boolean isVitrailPackDepthActive() {
        ensureVitrailHandles();
        if (!vitrailAvailable) {
            return false;
        }
        try {
            Object active = mhPackChainActive.invoke();
            if (active == null) {
                return false;
            }
            Object targets = mhPackChainTargets.invoke(active);
            if (targets == null) {
                return false;
            }
            Object packDepth = mhColorTargetsDepth.invoke(targets);
            if (packDepth == null) {
                return false;
            }
            Object sceneView = mhPackDepthScene.invoke(packDepth);
            return sceneView instanceof VulkanGpuTextureView;
        } catch (Throwable t) {
            return false;
        }
    }

    /** 主动重置桥接层内部历史（切换维度、暂停进菜单或 F9 重新开启时调用） */
    public void resetHistoryState() {
        hasPrevVanillaMatrices = false;
        hasPrevForward = false;
        hasPrevPlayerPos = false;
    }

    /**
     * 提取本帧完整的深度句柄、重投影矩阵、玩家第三人称包围盒与历史重置标记。
     *
     * @param mc               Minecraft 客户端实例
     * @param mainRenderTarget 当前主渲染目标
     * @param out              复用输出容器
     * @return {@code true} 表示成功提取了有效的深度视图与矩阵；{@code false} 表示本帧不可插值
     */
    public boolean extract(Minecraft mc, RenderTarget mainRenderTarget, ExtractedFrame out) {
        if (mc == null || mc.level == null || mainRenderTarget == null || out == null) {
            return false;
        }

        boolean resetHistory = false;
        if (mc.level != this.lastLevel) {
            this.lastLevel = mc.level;
            resetHistoryState();
            resetHistory = true;
        }

        // 重置本帧输出字段
        out.vanillaDepthVkView = 0L;
        out.vanillaDepthW = 0;
        out.vanillaDepthH = 0;
        out.vanillaDepthReversed = true;
        out.hasVoxy = false;
        out.voxyDepthVkView = 0L;
        out.voxyDepthW = 0;
        out.voxyDepthH = 0;
        out.jitterX = 0.0f;
        out.jitterY = 0.0f;

        GameRenderer gameRenderer = mc.gameRenderer;
        CameraRenderState camState = (gameRenderer != null && gameRenderer.gameRenderState() != null
                && gameRenderer.gameRenderState().levelRenderState != null)
                ? gameRenderer.gameRenderState().levelRenderState.cameraRenderState
                : null;

        boolean usedVitrail = tryExtractVitrail(camState, out);
        if (usedVitrail != this.lastVitrailMode) {
            this.lastVitrailMode = usedVitrail;
            resetHistoryState();
            resetHistory = true;
        }

        double currCamX;
        double currCamY;
        double currCamZ;

        if (usedVitrail) {
            // Vitrail 光影路径：提取精确相机世界坐标（用于玩家 AABB 相对化）与 Voxy 远景深度
            Vector3dc camPos = readVitrailCamUnshifted();
            if (camPos != null) {
                currCamX = camPos.x();
                currCamY = camPos.y();
                currCamZ = camPos.z();
            } else if (camState != null && camState.pos != null) {
                currCamX = camState.pos.x;
                currCamY = camState.pos.y;
                currCamZ = camState.pos.z;
            } else {
                currCamX = 0.0;
                currCamY = 0.0;
                currCamZ = 0.0;
            }

            if (tryExtractVoxy(out)) {
                out.depthSourceLabel = "Vitrail+Voxy";
            } else {
                out.depthSourceLabel = "Vitrail";
            }
        } else {
            // 原版无光影回退路径：先记录本帧前是否已有历史矩阵，再读取主深度与投影矩阵
            boolean hadPrevVanilla = this.hasPrevVanillaMatrices;
            if (!extractVanillaFallback(mainRenderTarget, camState, out)) {
                return false;
            }
            if (camState != null && camState.pos != null) {
                currCamX = camState.pos.x;
                currCamY = camState.pos.y;
                currCamZ = camState.pos.z;
            } else {
                currCamX = 0.0;
                currCamY = 0.0;
                currCamZ = 0.0;
            }
            out.depthSourceLabel = "Vanilla";
            if (!hadPrevVanilla) {
                resetHistory = true;
            }
        }

        // 传送位移检测（> 8 方块强制重置历史，防止跨区域鬼影）
        double camDeltaSq = (double) out.camDeltaX * out.camDeltaX
                + (double) out.camDeltaY * out.camDeltaY
                + (double) out.camDeltaZ * out.camDeltaZ;
        if (!Double.isFinite(camDeltaSq) || camDeltaSq > TELEPORT_RESET_BLOCKS_SQ) {
            resetHistory = true;
        }

        // 相机朝向突变检测（> 60° 甩镜自动重置历史，防止大视角翻转拖影）
        extractCameraForward(out.worldToView16, this.currForward);
        if (this.hasPrevForward) {
            float dot = this.currForward.dot(this.prevForward);
            if (!Float.isFinite(dot) || dot < CAMERA_SNAP_COS_THRESHOLD) {
                resetHistory = true;
            }
        } else {
            resetHistory = true;
        }
        this.prevForward.set(this.currForward);
        this.hasPrevForward = true;

        // 提取第一/第三人称状态、手部深度阈值与第三人称 YSM 角色包围盒及速度
        boolean firstPerson = mc.options == null || mc.options.getCameraType().isFirstPerson();
        out.isFirstPerson = firstPerson;
        // 与 motion_depth_gen.comp 约定对齐：始终使用 Standard-Z [0,1] 空间阈值（0=近，1=远）；
        // Vitrail HandDraw 将第一人称手部深度压缩至 [0.4375, 0.5625]，0.563f 可 100% 保护手部与 YSM 袖口像素且仍严格 < 0.114 m
        out.handDepthThreshold = 0.563f;

        LocalPlayer player = mc.player;
        if (player != null) {
            float partialTick = mc.getDeltaTracker() != null
                    ? mc.getDeltaTracker().getGameTimeDeltaPartialTick(true)
                    : 1.0f;
            Vec3 pPos = player.getPosition(partialTick);
            if (this.hasPrevPlayerPos && !resetHistory) {
                out.playerDeltaX = (float) (pPos.x - this.prevPlayerPos.x);
                out.playerDeltaY = (float) (pPos.y - this.prevPlayerPos.y);
                out.playerDeltaZ = (float) (pPos.z - this.prevPlayerPos.z);
            } else {
                out.playerDeltaX = 0.0f;
                out.playerDeltaY = 0.0f;
                out.playerDeltaZ = 0.0f;
            }
            this.prevPlayerPos.set(pPos.x, pPos.y, pPos.z);
            this.hasPrevPlayerPos = true;

            if (!firstPerson) {
                // 为 YSM 动画角色的头发、裙摆、披风与手持道具留出充裕的相机相对包围盒
                AABB bb = player.getBoundingBox().inflate(0.45, 0.35, 0.45);
                out.hasPlayerAabb = true;
                out.playerAabbMinX = (float) (bb.minX - currCamX);
                out.playerAabbMinY = (float) (bb.minY - currCamY);
                out.playerAabbMinZ = (float) (bb.minZ - currCamZ);
                out.playerAabbMaxX = (float) (bb.maxX - currCamX);
                out.playerAabbMaxY = (float) (bb.maxY - currCamY);
                out.playerAabbMaxZ = (float) (bb.maxZ - currCamZ);
            } else {
                out.hasPlayerAabb = false;
            }
        } else {
            this.hasPrevPlayerPos = false;
            out.hasPlayerAabb = false;
            out.playerDeltaX = 0.0f;
            out.playerDeltaY = 0.0f;
            out.playerDeltaZ = 0.0f;
        }

        // 兜底宽高比与视场角范围校验
        if (!Float.isFinite(out.aspect) || out.aspect <= 0.1f) {
            out.aspect = out.vanillaDepthH > 0 ? ((float) out.vanillaDepthW / (float) out.vanillaDepthH) : 1.6f;
        }
        if (!Float.isFinite(out.fovDeg) || out.fovDeg < 5.0f || out.fovDeg > 175.0f) {
            out.fovDeg = 70.0f;
        }
        if (!Float.isFinite(out.nearPlane) || out.nearPlane <= 1.0e-4f) {
            out.nearPlane = 0.05f;
        }
        if (!Float.isFinite(out.farPlane) || out.farPlane <= out.nearPlane + 1.0f) {
            out.farPlane = Math.max(256.0f, camState != null ? camState.depthFar : 1024.0f);
        }

        out.shouldResetHistory = resetHistory;
        return out.vanillaDepthVkView != 0L && out.vanillaDepthW > 0 && out.vanillaDepthH > 0;
    }

    private boolean tryExtractVitrail(CameraRenderState camState, ExtractedFrame out) {
        ensureVitrailHandles();
        if (!vitrailAvailable) {
            return false;
        }
        try {
            Object active = mhPackChainActive.invoke();
            if (active == null) {
                return false;
            }
            Object targets = mhPackChainTargets.invoke(active);
            Object values = mhPackChainValues.invoke(active);
            if (targets == null || values == null) {
                return false;
            }
            Object packDepth = mhColorTargetsDepth.invoke(targets);
            Object state = mhPackValuesState.invoke(values);
            if (packDepth == null || state == null) {
                return false;
            }
            Object sceneObj = mhPackDepthScene.invoke(packDepth);
            if (!(sceneObj instanceof VulkanGpuTextureView depthView)) {
                return false;
            }
            VulkanGpuTexture depthTex = depthView.texture();
            if (depthTex == null || depthTex.isClosed()) {
                return false;
            }
            Object vm = mhFrameStateView.invoke(state);
            if (vm == null) {
                return false;
            }

            Matrix4fc currProj = (Matrix4fc) mhViewGbufferProj.invoke(vm);
            Matrix4fc currMV = (Matrix4fc) mhViewGbufferMV.invoke(vm);
            Matrix4fc prevProj = (Matrix4fc) mhViewPrevProj.invoke(vm);
            Matrix4fc prevMV = (Matrix4fc) mhViewPrevMV.invoke(vm);
            if (currProj == null || currMV == null || prevProj == null || prevMV == null) {
                return false;
            }

            out.vanillaDepthVkView = depthView.vkImageView();
            out.vanillaDepthW = depthTex.getWidth(0);
            out.vanillaDepthH = depthTex.getHeight(0);
            // Vitrail PackDepth.scene()（depthtex0）为 Standard-Z [0,1]（0=近，1=远），与 OpenGL [-1,1] gbufferProjection 对齐
            out.vanillaDepthReversed = false;
            out.vanillaClipOpenGL = true;

            currProj.mul(currMV, this.scratchCurrVP);
            out.currViewProj.set(this.scratchCurrVP);
            this.scratchCurrVP.invert(out.currInvViewProj);
            prevProj.mul(prevMV, out.prevViewProj);

            // 为 MetalFX (macOS 27+) 提供列主序 worldToView 与 Reverse-Z 投影矩阵
            currMV.get(out.worldToView16);
            Matrix4fc revProj = mhViewRenderedProj != null ? (Matrix4fc) mhViewRenderedProj.invoke(vm) : null;
            if (revProj == null && camState != null) {
                revProj = camState.projectionMatrix;
            }
            (revProj != null ? revProj : currProj).get(out.viewToClip16);

            Vector3dc currCam = (Vector3dc) mhFrameStateCamUnshifted.invoke(state);
            Vector3dc prevCam = (Vector3dc) mhFrameStatePrevCamUnshifted.invoke(state);
            if (currCam != null && prevCam != null) {
                out.camDeltaX = (float) (currCam.x() - prevCam.x());
                out.camDeltaY = (float) (currCam.y() - prevCam.y());
                out.camDeltaZ = (float) (currCam.z() - prevCam.z());
            } else {
                out.camDeltaX = 0.0f;
                out.camDeltaY = 0.0f;
                out.camDeltaZ = 0.0f;
            }

            out.nearPlane = (float) mhFrameStateNear.invoke(state);
            out.farPlane = (float) mhFrameStateFar.invoke(state);
            out.fovDeg = computeFovDegFromProj(currProj);
            out.aspect = out.vanillaDepthH > 0 ? ((float) out.vanillaDepthW / (float) out.vanillaDepthH) : 1.6f;
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    private Vector3dc readVitrailCamUnshifted() {
        try {
            Object active = mhPackChainActive.invoke();
            if (active == null) {
                return null;
            }
            Object values = mhPackChainValues.invoke(active);
            if (values == null) {
                return null;
            }
            Object state = mhPackValuesState.invoke(values);
            return state != null ? (Vector3dc) mhFrameStateCamUnshifted.invoke(state) : null;
        } catch (Throwable t) {
            return null;
        }
    }

    private boolean tryExtractVoxy(ExtractedFrame out) {
        ensureVoxyHandles();
        if (!voxyAvailable) {
            return false;
        }
        try {
            boolean renderedOpaque = (boolean) mhVoxyRenderedOpaque.invoke();
            if (!renderedOpaque) {
                return false;
            }
            Object depthViewObj = mhVoxyOpaqueDepth.invoke();
            if (!(depthViewObj instanceof VulkanGpuTextureView vxView)) {
                return false;
            }
            VulkanGpuTexture vxTex = vxView.texture();
            if (vxTex == null || vxTex.isClosed()) {
                return false;
            }
            Matrix4fc vxInv = (Matrix4fc) mhVoxyViewProjInv.invoke();
            Matrix4fc vxPrev = (Matrix4fc) mhVoxyViewProjPrev.invoke();
            if (vxInv == null || vxPrev == null) {
                return false;
            }
            out.hasVoxy = true;
            out.voxyDepthVkView = vxView.vkImageView();
            out.voxyDepthW = vxTex.getWidth(0);
            out.voxyDepthH = vxTex.getHeight(0);
            out.vxCurrInvViewProj.set(vxInv);
            out.vxPrevViewProj.set(vxPrev);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    private boolean extractVanillaFallback(
            RenderTarget mainRenderTarget,
            CameraRenderState camState,
            ExtractedFrame out
    ) {
        if (camState == null || camState.projectionMatrix == null || camState.viewRotationMatrix == null) {
            return false;
        }
        GpuTextureView depthViewRaw = mainRenderTarget.getDepthTextureView();
        if (!(depthViewRaw instanceof VulkanGpuTextureView depthView)) {
            return false;
        }
        VulkanGpuTexture depthTex = depthView.texture();
        if (depthTex == null || depthTex.isClosed()) {
            return false;
        }

        out.vanillaDepthVkView = depthView.vkImageView();
        out.vanillaDepthW = depthTex.getWidth(0);
        out.vanillaDepthH = depthTex.getHeight(0);
        // 原版 RenderPearl Vulkan 主深度缓冲为 Reverse-Z [1,0]（1=近，0=远），与 Vulkan [0,1] 投影对齐
        out.vanillaDepthReversed = true;
        out.vanillaClipOpenGL = false;

        Matrix4fc currProj = camState.projectionMatrix;
        Matrix4f currMV = camState.viewRotationMatrix;
        currProj.mul(currMV, this.scratchCurrVP);
        out.currViewProj.set(this.scratchCurrVP);
        this.scratchCurrVP.invert(out.currInvViewProj);

        if (this.hasPrevVanillaMatrices) {
            this.prevVanillaProj.mul(this.prevVanillaMV, this.scratchPrevVP);
            out.prevViewProj.set(this.scratchPrevVP);
            if (camState.pos != null) {
                out.camDeltaX = (float) (camState.pos.x - this.prevVanillaCamPos.x);
                out.camDeltaY = (float) (camState.pos.y - this.prevVanillaCamPos.y);
                out.camDeltaZ = (float) (camState.pos.z - this.prevVanillaCamPos.z);
            }
        } else {
            out.prevViewProj.set(this.scratchCurrVP);
            out.camDeltaX = 0.0f;
            out.camDeltaY = 0.0f;
            out.camDeltaZ = 0.0f;
        }

        currMV.get(out.worldToView16);
        currProj.get(out.viewToClip16);
        out.nearPlane = 0.05f;
        out.farPlane = Math.max(64.0f, camState.depthFar);
        out.fovDeg = computeFovDegFromProj(currProj);
        out.aspect = out.vanillaDepthH > 0 ? ((float) out.vanillaDepthW / (float) out.vanillaDepthH) : 1.6f;

        // 刷新原版历史矩阵供下一帧重投影
        this.prevVanillaProj.set(currProj);
        this.prevVanillaMV.set(currMV);
        if (camState.pos != null) {
            this.prevVanillaCamPos.set(camState.pos.x, camState.pos.y, camState.pos.z);
        }
        this.hasPrevVanillaMatrices = true;
        return true;
    }

    // 从视图矩阵（列主序 float[16]）提取相机世界空间前向单位向量（视图空间 -Z 轴，即第 2 行取反）
    private static void extractCameraForward(float[] mv16, Vector3f outForward) {
        // 列主序存储下第 2 行元素位于索引 2, 6, 10
        outForward.set(-mv16[2], -mv16[6], -mv16[10]);
        float lenSq = outForward.lengthSquared();
        if (lenSq > 1.0e-8f) {
            outForward.mul((float) (1.0 / Math.sqrt(lenSq)));
        } else {
            outForward.set(0.0f, 0.0f, -1.0f);
        }
    }

    // 由投影矩阵 m11 = 1 / tan(fovY / 2) 精确反算垂直视场角（度），自动兼容潜行/冲刺/望远镜缩放
    private static float computeFovDegFromProj(Matrix4fc proj) {
        double m11 = Math.abs(proj.m11());
        if (!Double.isFinite(m11) || m11 < 1.0e-4) {
            return 70.0f;
        }
        return (float) Math.toDegrees(2.0 * Math.atan(1.0 / m11));
    }

    private static void ensureVitrailHandles() {
        if (vitrailProbed) {
            return;
        }
        vitrailProbed = true;
        if (!FabricLoader.getInstance().isModLoaded("vitrail")) {
            return;
        }
        try {
            MethodHandles.Lookup lookup = MethodHandles.lookup();
            Class<?> packChainCls = Class.forName("dev.vitrail.render.PackChain");
            Class<?> colorTargetsCls = Class.forName("dev.vitrail.render.ColorTargets");
            Class<?> packDepthCls = Class.forName("dev.vitrail.render.PackDepth");
            Class<?> packValuesCls = Class.forName("dev.vitrail.render.PackValues");
            Class<?> frameStateCls = Class.forName("dev.vitrail.render.FrameState");
            Class<?> viewMatricesCls = Class.forName("dev.vitrail.render.ViewMatrices");

            Field activeF = packChainCls.getDeclaredField("active");
            activeF.setAccessible(true);
            mhPackChainActive = lookup.unreflectGetter(activeF);

            Field targetsF = packChainCls.getDeclaredField("targets");
            targetsF.setAccessible(true);
            mhPackChainTargets = lookup.unreflectGetter(targetsF);

            Field valuesF = packChainCls.getDeclaredField("values");
            valuesF.setAccessible(true);
            mhPackChainValues = lookup.unreflectGetter(valuesF);

            Method depthM = colorTargetsCls.getDeclaredMethod("depth");
            depthM.setAccessible(true);
            mhColorTargetsDepth = lookup.unreflect(depthM);

            Method sceneM = packDepthCls.getDeclaredMethod("scene");
            sceneM.setAccessible(true);
            mhPackDepthScene = lookup.unreflect(sceneM);

            Field stateF = packValuesCls.getDeclaredField("state");
            stateF.setAccessible(true);
            mhPackValuesState = lookup.unreflectGetter(stateF);

            Method viewM = frameStateCls.getDeclaredMethod("view");
            viewM.setAccessible(true);
            mhFrameStateView = lookup.unreflect(viewM);

            Method camM = frameStateCls.getDeclaredMethod("cameraPositionUnshifted");
            camM.setAccessible(true);
            mhFrameStateCamUnshifted = lookup.unreflect(camM);

            Method prevCamM = frameStateCls.getDeclaredMethod("previousCameraPositionUnshifted");
            prevCamM.setAccessible(true);
            mhFrameStatePrevCamUnshifted = lookup.unreflect(prevCamM);

            Method nearM = frameStateCls.getDeclaredMethod("near");
            nearM.setAccessible(true);
            mhFrameStateNear = lookup.unreflect(nearM);

            Method farM = frameStateCls.getDeclaredMethod("far");
            farM.setAccessible(true);
            mhFrameStateFar = lookup.unreflect(farM);

            Method gbProjM = viewMatricesCls.getDeclaredMethod("gbufferProjection");
            gbProjM.setAccessible(true);
            mhViewGbufferProj = lookup.unreflect(gbProjM);

            Method gbMvM = viewMatricesCls.getDeclaredMethod("gbufferModelView");
            gbMvM.setAccessible(true);
            mhViewGbufferMV = lookup.unreflect(gbMvM);

            Method prevProjM = viewMatricesCls.getDeclaredMethod("gbufferPreviousProjection");
            prevProjM.setAccessible(true);
            mhViewPrevProj = lookup.unreflect(prevProjM);

            Method prevMvM = viewMatricesCls.getDeclaredMethod("gbufferPreviousModelView");
            prevMvM.setAccessible(true);
            mhViewPrevMV = lookup.unreflect(prevMvM);

            // 提取 Vitrail 保存的原始 Reverse-Z 投影矩阵（供 macOS 27+ MetalFX viewToClipMatrix）
            try {
                Field renderedF = viewMatricesCls.getDeclaredField("rendered");
                renderedF.setAccessible(true);
                mhViewRenderedProj = lookup.unreflectGetter(renderedF);
            } catch (Throwable ignored) {
                mhViewRenderedProj = null;
            }

            vitrailAvailable = true;
            LOGGER.info("[XiaoAiMetalFX] 已挂载 Vitrail 矩阵与 depthtex0 零依赖桥接句柄");
        } catch (Throwable t) {
            vitrailAvailable = false;
            LOGGER.warn("[XiaoAiMetalFX] 解析 Vitrail 反射句柄失败，将回退原版深度通道: {}", t.getMessage());
        }
    }

    private static void ensureVoxyHandles() {
        if (voxyProbed) {
            return;
        }
        voxyProbed = true;
        if (!FabricLoader.getInstance().isModLoaded("voxy")) {
            return;
        }
        try {
            MethodHandles.Lookup lookup = MethodHandles.lookup();
            Class<?> hooksCls = Class.forName("me.cortex.voxy.client.core.vulkan.vitrail.VitrailBridgeHooks");
            Class<?> uniformCls = Class.forName("me.cortex.voxy.client.core.vulkan.vitrail.VitrailVoxyUniformState");

            Method renderedM = hooksCls.getDeclaredMethod("isRenderedOpaqueThisFrame");
            renderedM.setAccessible(true);
            mhVoxyRenderedOpaque = lookup.unreflect(renderedM);

            Method depthM = hooksCls.getDeclaredMethod("getVoxyOpaqueDepthView");
            depthM.setAccessible(true);
            mhVoxyOpaqueDepth = lookup.unreflect(depthM);

            Method invM = uniformCls.getDeclaredMethod("getVxViewProjInv");
            invM.setAccessible(true);
            mhVoxyViewProjInv = lookup.unreflect(invM);

            Method prevM = uniformCls.getDeclaredMethod("getVxViewProjPrev");
            prevM.setAccessible(true);
            mhVoxyViewProjPrev = lookup.unreflect(prevM);

            voxyAvailable = true;
            LOGGER.info("[XiaoAiMetalFX] 已挂载 Voxy (vkxy) 远景深度与重投影矩阵零依赖桥接句柄");
        } catch (Throwable t) {
            voxyAvailable = false;
            LOGGER.warn("[XiaoAiMetalFX] 解析 Voxy 反射句柄失败，远景 LOD 将仅使用原版深度: {}", t.getMessage());
        }
    }
}
