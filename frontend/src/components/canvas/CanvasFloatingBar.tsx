import React from "react";
import { Crosshair, EyeOff, FlipHorizontal2, Lock, Move, Unlock } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../../api";
import {
  useWorkbenchStore,
  type BBoxPreset,
} from "../../store/useWorkbenchStore";
import type { ProjectState, SamPoint } from "../../types";

interface Props {
  samPoints: SamPoint[];
  onClearSamPoints: () => void;
  onCommitSamPoints: () => void;
  onApplyBBoxPreset: (preset: BBoxPreset) => void;
  onScaleBBox: (nextHeightFrac: number) => void;
  onPersistPatch: (patch: Partial<ProjectState>) => void;
}

export const CanvasFloatingBar: React.FC<Props> = ({
  samPoints,
  onClearSamPoints,
  onCommitSamPoints,
  onPersistPatch,
}) => {
  const {
    viewMode,
    activeToolId,
    project,
    step,
    tool,
    brush,
    transformLocked,
    transformDirtyForFusion,
    lightDragEnabled,
    setProject,
    setTool,
    setTransformLocked,
    setLightDragEnabled,
    updateBrush,
    updateTransform,
    updatePoseGuide,
    notify,
  } = useWorkbenchStore(
    useShallow((s) => ({
      viewMode: s.viewMode,
      activeToolId: s.activeToolId,
      project: s.project,
      step: s.step,
      tool: s.tool,
      brush: s.brush,
      transformLocked: s.transformLocked,
      transformDirtyForFusion: s.transformDirtyForFusion,
      lightDragEnabled: s.lightDragEnabled,
      setProject: s.setProject,
      setTool: s.setTool,
      setTransformLocked: s.setTransformLocked,
      setLightDragEnabled: s.setLightDragEnabled,
      updateBrush: s.updateBrush,
      updateTransform: s.updateTransform,
      updatePoseGuide: s.updatePoseGuide,
      notify: s.notify,
    }))
  );

  const canAdjustLight =
    Boolean(project?.bg_filename && project?.has_cutout) &&
    step === "grade" &&
    Boolean(project?.fusion?.enabled) &&
    (!(
      project?.fusion?.light_mode === "original" ||
      (Boolean(project?.fusion?.preserve_original_lighting) &&
        project?.fusion?.light_mode !== "ai")
    ) ||
      project?.fusion?.shadow_mode !== "none");

  const isCharOnlySingleTool =
    viewMode === "tool" && (activeToolId === "matting" || activeToolId === "upscale");
  const showPersistentTransform =
    Boolean(project?.bg_filename && project?.has_cutout) && !isCharOnlySingleTool;

  const showPoseControls =
    Boolean(project?.bg_filename) &&
    tool === "bbox" &&
    Boolean(project?.pose_guide?.enabled);

  const showSecondaryToolBar =
    Boolean(project?.bg_filename) &&
    !showPoseControls &&
    tool !== "move" &&
    tool !== "bbox" &&
    Boolean(project?.has_cutout || tool === "sam_occlude");

  if (!project || (!showPersistentTransform && !showPoseControls && !showSecondaryToolBar)) {
    return null;
  }

  const sliderStyle = (val: number, min: number, max: number) =>
    ({
      "--slider-pct": `${Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100))}%`,
      "--slider-accent": "#e4e4e7",
    }) as React.CSSProperties;

  const lockHint = "角色位置已锁定，点击右侧解锁按钮后可调整";

  return (
    <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1.5 max-w-[94%] pointer-events-none">
      {/* Persistent Move / Scale / Rotate / Flip / Lock Bar */}
      {showPersistentTransform && (
        <div className="pointer-events-auto flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-[#18181b]/92 border border-white/[0.1] shadow-[0_10px_28px_rgba(0,0,0,0.55)] backdrop-blur-md text-[11px] text-zinc-300 whitespace-nowrap">
          <button
            type="button"
            disabled={transformLocked}
            onClick={() => {
              setLightDragEnabled(false);
              setTool("move");
            }}
            title={transformLocked ? lockHint : "切换为移动工具，在画布上直接拖拽角色位置"}
            className={`h-6 px-2 rounded inline-flex items-center gap-1 transition disabled:opacity-40 disabled:cursor-not-allowed ${
              tool === "move" && !transformLocked
                ? "bg-white/[0.14] text-zinc-100 font-medium"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06]"
            }`}
          >
            <Move className="w-3 h-3" />
            <span>移动</span>
          </button>

          <div className="h-3 w-px bg-white/[0.1]" />

          <label
            className={`flex items-center gap-2 ${transformLocked ? "opacity-40" : ""}`}
            title={transformLocked ? lockHint : "调节角色缩放比例（双击滑块复位）"}
          >
            <span className="text-zinc-500">缩放</span>
            <input
              type="range"
              min={0.08}
              max={1.8}
              step={0.01}
              disabled={transformLocked}
              value={project.transform.scale}
              style={sliderStyle(project.transform.scale, 0.08, 1.8)}
              onDoubleClick={() => {
                if (transformLocked) return;
                updateTransform({ scale: 0.55 });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              onChange={(e) => {
                if (transformLocked) return;
                const scale = Number(e.target.value);
                updateTransform({ scale });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="studio-slider w-22 disabled:cursor-not-allowed"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-9 text-right">
              {Math.round(project.transform.scale * 100)}%
            </span>
          </label>

          <div className="h-3 w-px bg-white/[0.1]" />

          <label
            className={`flex items-center gap-2 ${transformLocked ? "opacity-40" : ""}`}
            title={transformLocked ? lockHint : "调节角色旋转角度（点击角度归零）"}
          >
            <span className="text-zinc-500">旋转</span>
            <input
              type="range"
              min={-45}
              max={45}
              step={0.5}
              disabled={transformLocked}
              value={project.transform.rotation}
              style={sliderStyle(project.transform.rotation, -45, 45)}
              onDoubleClick={() => {
                if (transformLocked) return;
                updateTransform({ rotation: 0 });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              onChange={(e) => {
                if (transformLocked) return;
                const rotation = Number(e.target.value);
                updateTransform({ rotation });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="studio-slider w-18 disabled:cursor-not-allowed"
            />
            <button
              type="button"
              disabled={transformLocked}
              title={transformLocked ? lockHint : "点击归零 0°"}
              onClick={() => {
                if (transformLocked) return;
                updateTransform({ rotation: 0 });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="font-mono tabular-nums w-7 text-right text-zinc-200 hover:text-amber-300 disabled:hover:text-zinc-200 disabled:cursor-not-allowed transition"
            >
              {project.transform.rotation.toFixed(0)}°
            </button>
          </label>

          <div className="h-3 w-px bg-white/[0.1]" />

          <button
            type="button"
            disabled={transformLocked}
            title={transformLocked ? lockHint : "水平翻转角色"}
            onClick={() => {
              if (transformLocked) return;
              updateTransform({ flip_x: !project.transform.flip_x });
              const cur = useWorkbenchStore.getState().project?.transform;
              if (cur) onPersistPatch({ transform: cur });
            }}
            className={`h-6 w-6 rounded inline-flex items-center justify-center transition disabled:opacity-40 disabled:cursor-not-allowed ${
              project.transform.flip_x
                ? "bg-white/[0.14] text-zinc-100"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06]"
            }`}
          >
            <FlipHorizontal2 className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => {
              const next = !transformLocked;
              setTransformLocked(next);
              notify(
                "info",
                next
                  ? transformDirtyForFusion
                    ? "已锁定角色位置，正在按新位置重新计算补光与投影..."
                    : "已锁定角色位置、缩放与旋转（防误触）"
                  : "已解锁角色位置，现在可丝滑拖动/缩放（锁定后重算补光）"
              );
            }}
            title={
              transformLocked
                ? "点击解锁角色位置"
                : transformDirtyForFusion
                ? "位置已调整，点击锁定位置后立即重新计算补光与投影"
                : "锁定角色位置、缩放与旋转，防止误碰移位"
            }
            className={`h-6 px-2 rounded border text-[10.5px] inline-flex items-center gap-1 transition ${
              transformLocked
                ? "bg-amber-500/15 border-amber-400/35 text-amber-300 font-medium"
                : transformDirtyForFusion && (step === "grade" || step === "export")
                ? "bg-zinc-100 border-zinc-100 text-zinc-950 font-medium hover:bg-white"
                : "bg-white/[0.03] border-white/[0.08] text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.08]"
            }`}
          >
            {transformLocked ? <Lock className="w-3 h-3" /> : <Unlock className="w-3 h-3" />}
            <span>
              {transformLocked
                ? "已锁定"
                : transformDirtyForFusion && (step === "grade" || step === "export")
                ? "锁定并补光"
                : "锁定位置"}
            </span>
          </button>

          {canAdjustLight && (
            <>
              <div className="h-3 w-px bg-white/[0.1]" />
              <button
                type="button"
                onClick={() => {
                  const next = !lightDragEnabled;
                  setLightDragEnabled(next);
                  notify(
                    "info",
                    next
                      ? "已开启移动光源：现在可在画布上点击或拖拽光源位置"
                      : "已锁定光源位置，点击画布不再误移光源"
                  );
                }}
                title={lightDragEnabled ? "点击结束并锁定光源位置" : "点击后才能在画布上移动光源位置"}
                className={`h-6 px-2 rounded border text-[10.5px] inline-flex items-center gap-1 transition ${
                  lightDragEnabled
                    ? "bg-amber-500/20 border-amber-400/40 text-amber-300 font-medium"
                    : "bg-white/[0.03] border-white/[0.08] text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.08]"
                }`}
              >
                <Crosshair className="w-3 h-3" />
                <span>{lightDragEnabled ? "移动光源中" : "移动光源"}</span>
              </button>
            </>
          )}
        </div>
      )}

      {/* Secondary Tool-Specific Controls (Pose Guide / Brush / Magic Wand / SAM) */}
      {(showPoseControls || showSecondaryToolBar) && (
        <div className="pointer-events-auto flex items-center gap-3 px-3.5 py-1.5 rounded-lg bg-[#18181b]/92 border border-white/[0.1] shadow-[0_10px_28px_rgba(0,0,0,0.55)] backdrop-blur-md text-[11px] text-zinc-300 whitespace-nowrap">
      {tool === "bbox" && project.pose_guide?.enabled && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">缩放</span>
            <input
              type="range"
              min={0.15}
              max={1.5}
              step={0.01}
              value={project.pose_guide.scale}
              style={sliderStyle(project.pose_guide.scale, 0.15, 1.5)}
              onChange={(e) => {
                const scale = Number(e.target.value);
                updatePoseGuide({ scale });
                const cur = useWorkbenchStore.getState().project?.pose_guide;
                if (cur) onPersistPatch({ pose_guide: cur });
              }}
              className="studio-slider w-20"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-9 text-right">
              {Math.round(project.pose_guide.scale * 100)}%
            </span>
          </label>
          <div className="h-3 w-px bg-white/[0.1]" />
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">旋转</span>
            <input
              type="range"
              min={-45}
              max={45}
              step={0.5}
              value={project.pose_guide.rotation}
              style={sliderStyle(project.pose_guide.rotation, -45, 45)}
              onChange={(e) => {
                const rotation = Number(e.target.value);
                updatePoseGuide({ rotation });
                const cur = useWorkbenchStore.getState().project?.pose_guide;
                if (cur) onPersistPatch({ pose_guide: cur });
              }}
              className="studio-slider w-16"
            />
            <button
              type="button"
              title="点击归零 0°"
              onClick={() => {
                updatePoseGuide({ rotation: 0 });
                const cur = useWorkbenchStore.getState().project?.pose_guide;
                if (cur) onPersistPatch({ pose_guide: cur });
              }}
              className="font-mono tabular-nums w-7 text-right text-zinc-200 hover:text-amber-300 transition"
            >
              {project.pose_guide.rotation.toFixed(0)}°
            </button>
          </label>
          <div className="h-3 w-px bg-white/[0.1]" />
          <button
            type="button"
            onClick={() => {
              const flip_x = !project.pose_guide.flip_x;
              updatePoseGuide({ flip_x });
              const cur = useWorkbenchStore.getState().project?.pose_guide;
              if (cur) onPersistPatch({ pose_guide: cur });
            }}
            className={`px-2 py-0.5 rounded flex items-center gap-1 transition ${
              project.pose_guide.flip_x
                ? "bg-zinc-100 text-zinc-950 font-medium"
                : "text-zinc-300 hover:bg-white/[0.08]"
            }`}
          >
            <FlipHorizontal2 className="w-3 h-3" />
            翻转
          </button>
          <div className="h-3 w-px bg-white/[0.1]" />
          <button
            type="button"
            onClick={() => {
              updatePoseGuide({ enabled: false });
              const cur = useWorkbenchStore.getState().project?.pose_guide;
              if (cur) onPersistPatch({ pose_guide: cur });
            }}
            className="px-2 py-0.5 rounded flex items-center gap-1 text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.08] transition"
          >
            <EyeOff className="w-3 h-3" />
            隐藏
          </button>
        </>
      )}

      {tool === "magic_wand" && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">容差</span>
            <input
              type="range"
              min={5}
              max={80}
              value={brush.wandTolerance}
              style={sliderStyle(brush.wandTolerance, 5, 80)}
              onChange={(e) => updateBrush({ wandTolerance: Number(e.target.value) })}
              className="studio-slider w-24"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-6 text-right">
              {brush.wandTolerance}
            </span>
          </label>
          <div className="h-3 w-px bg-white/[0.1]" />
          <button
            type="button"
            onClick={async () => {
              const res = await api.undoMatting(project.id);
              if (res.undone) {
                setProject(res.state);
                notify("info", "已撤销上一步魔棒操作");
              } else {
                notify("info", "没有可撤销的魔棒记录");
              }
            }}
            className="px-2 py-0.5 rounded bg-white/[0.07] hover:bg-white/[0.14] text-zinc-200 transition"
          >
            撤销
          </button>
          <button
            type="button"
            onClick={async () => {
              const updated = await api.resetMagicWand(project.id);
              setProject(updated);
              notify("info", "已重置全部魔棒挖空");
            }}
            className="px-2 py-0.5 rounded bg-white/[0.05] hover:bg-white/[0.12] text-zinc-300 transition"
          >
            重置全部
          </button>
        </>
      )}

      {(tool === "matting_restore" || tool === "matting_erase") && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">
              {tool === "matting_erase" ? "橡皮擦大小" : "还原大小"}
            </span>
            <input
              type="range"
              min={6}
              max={240}
              value={brush.size}
              style={sliderStyle(brush.size, 6, 240)}
              onChange={(e) => updateBrush({ size: Number(e.target.value) })}
              className="studio-slider w-24"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-9 text-right">
              {brush.size}px
            </span>
          </label>
          <div className="h-3 w-px bg-white/[0.1]" />
          <button
            type="button"
            onClick={async () => {
              const res = await api.undoMatting(project.id);
              if (res.undone) {
                setProject(res.state);
                notify("info", "已撤销上一步抠图修补");
              } else {
                notify("info", "没有可撤销的抠图记录");
              }
            }}
            className="px-2 py-0.5 rounded bg-white/[0.07] hover:bg-white/[0.14] text-zinc-200 transition"
          >
            撤销
          </button>
          <button
            type="button"
            onClick={async () => {
              const updated = await api.resetMagicWand(project.id);
              setProject(updated);
              notify("info", "已重置全部魔棒挖空");
            }}
            className="px-2 py-0.5 rounded bg-white/[0.05] hover:bg-white/[0.12] text-zinc-300 transition"
          >
            重置清底
          </button>
        </>
      )}

      {tool === "sam_occlude" && (
        <>
          {samPoints.length > 0 ? (
            <>
              <span className="text-zinc-300 font-mono">已标 {samPoints.length} 点</span>
              <button
                type="button"
                onClick={onCommitSamPoints}
                className="px-2.5 py-0.5 rounded bg-zinc-100 hover:bg-white text-zinc-950 font-medium transition"
              >
                生成遮挡 (Enter)
              </button>
              <button
                type="button"
                onClick={onClearSamPoints}
                className="px-2 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-zinc-300 transition"
              >
                清空
              </button>
            </>
          ) : (
            <span className="text-zinc-400">左键绿点选前景 · 右键红点排除</span>
          )}
        </>
      )}

      {(tool === "brush_erase" || tool === "brush_restore") && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">大小</span>
            <input
              type="range"
              min={6}
              max={240}
              value={brush.size}
              style={sliderStyle(brush.size, 6, 240)}
              onChange={(e) => updateBrush({ size: Number(e.target.value) })}
              className="studio-slider w-24"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-9 text-right">
              {brush.size}px
            </span>
          </label>
          <div className="h-3 w-px bg-white/[0.1]" />
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">硬度</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={brush.hardness}
              style={sliderStyle(brush.hardness, 0, 1)}
              onChange={(e) => updateBrush({ hardness: Number(e.target.value) })}
              className="studio-slider w-16"
            />
          </label>
        </>
      )}
        </div>
      )}
    </div>
  );
};
