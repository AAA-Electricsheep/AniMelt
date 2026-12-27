import React from "react";
import { EyeOff, FlipHorizontal2 } from "lucide-react";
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
    project,
    step,
    sourceMode,
    tool,
    brush,
    setProject,
    updateBrush,
    updateTransform,
    updatePoseGuide,
    notify,
  } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      step: s.step,
      sourceMode: s.sourceMode,
      tool: s.tool,
      brush: s.brush,
      setProject: s.setProject,
      updateBrush: s.updateBrush,
      updateTransform: s.updateTransform,
      updatePoseGuide: s.updatePoseGuide,
      notify: s.notify,
    }))
  );

  if (
    !project?.bg_filename ||
    step === "export" ||
    step === "grade" ||
    (step === "source" && sourceMode === "upload") ||
    (tool === "bbox" && !project.pose_guide?.enabled) ||
    !(tool === "bbox" || project.has_cutout)
  ) {
    return null;
  }

  const sliderStyle = (val: number, min: number, max: number) =>
    ({
      "--slider-pct": `${Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100))}%`,
      "--slider-accent": "#e4e4e7",
    }) as React.CSSProperties;

  return (
    <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-3.5 py-1.5 rounded-lg bg-[#18181b]/92 border border-white/[0.1] shadow-[0_10px_28px_rgba(0,0,0,0.55)] backdrop-blur-md text-[11px] text-zinc-300 max-w-[94%] whitespace-nowrap">
      {tool === "move" && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">缩放</span>
            <input
              type="range"
              min={0.08}
              max={1.8}
              step={0.01}
              value={project.transform.scale}
              style={sliderStyle(project.transform.scale, 0.08, 1.8)}
              onChange={(e) => {
                const scale = Number(e.target.value);
                updateTransform({ scale });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="studio-slider w-24"
            />
            <span className="font-mono tabular-nums text-zinc-200 w-9 text-right">
              {Math.round(project.transform.scale * 100)}%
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
              value={project.transform.rotation}
              style={sliderStyle(project.transform.rotation, -45, 45)}
              onChange={(e) => {
                const rotation = Number(e.target.value);
                updateTransform({ rotation });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="studio-slider w-20"
            />
            <button
              type="button"
              title="点击归零 0°"
              onClick={() => {
                updateTransform({ rotation: 0 });
                const cur = useWorkbenchStore.getState().project?.transform;
                if (cur) onPersistPatch({ transform: cur });
              }}
              className="font-mono tabular-nums w-8 text-right text-zinc-200 hover:text-amber-300 transition"
            >
              {project.transform.rotation.toFixed(0)}°
            </button>
          </label>
        </>
      )}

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

      {tool === "matting_restore" && (
        <>
          <label className="flex items-center gap-2">
            <span className="text-zinc-500">修补大小</span>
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
  );
};
