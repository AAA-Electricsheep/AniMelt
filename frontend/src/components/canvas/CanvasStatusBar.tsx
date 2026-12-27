import React from "react";
import { useShallow } from "zustand/react/shallow";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";

interface Props {
  zoom: number;
  fusionLoading: boolean;
  onFitView: () => void;
}

export const CanvasStatusBar: React.FC<Props> = ({ zoom, fusionLoading, onFitView }) => {
  const {
    bgWidth,
    bgHeight,
    step,
    sourceMode,
    tool,
    valueCheckMode,
    poseEnabled,
    lightMode,
    hasShadow,
  } = useWorkbenchStore(
    useShallow((s) => ({
      bgWidth: s.project?.bg_width ?? 0,
      bgHeight: s.project?.bg_height ?? 0,
      step: s.step,
      sourceMode: s.sourceMode,
      tool: s.tool,
      valueCheckMode: s.valueCheckMode,
      poseEnabled: Boolean(s.project?.pose_guide?.enabled),
      lightMode:
        s.project?.fusion?.light_mode === "original" ||
        (Boolean(s.project?.fusion?.preserve_original_lighting) &&
          s.project?.fusion?.light_mode !== "ai")
          ? "original"
          : "directional",
      hasShadow: (s.project?.fusion?.shadow_mode ?? "none") !== "none",
    }))
  );

  return (
    <footer className="h-6.5 bg-[#121214] border-t border-white/[0.07] px-3 flex items-center justify-between gap-4 text-[10.5px] text-zinc-400 shrink-0 select-none whitespace-nowrap overflow-hidden">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onFitView}
          title="点击适配画布"
          className="font-mono tabular-nums text-zinc-200 hover:text-white transition shrink-0"
        >
          {Math.round(zoom * 100)}%
        </button>

        {bgWidth > 0 && (
          <span className="font-mono tabular-nums text-zinc-500 shrink-0">
            {bgWidth} × {bgHeight}
          </span>
        )}

        {fusionLoading && (
          <span className="inline-flex items-center gap-1.5 text-zinc-200 shrink-0">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-400 animate-pulse" />
            <span>融合刷新中</span>
          </span>
        )}

        {valueCheckMode && (
          <span className="text-zinc-100 font-medium shrink-0">明度视图 (V)</span>
        )}
      </div>

      <div className="truncate text-right text-zinc-400">
        {step === "source" && sourceMode === "ai"
          ? poseEnabled
            ? "拖动参考图定位 · 顶部浮条缩放/旋转/翻转/隐藏 · 滚轮缩放"
            : "在右侧选择姿势或导入参考图 · 滚轮缩放"
          : step === "grade"
          ? lightMode === "directional"
            ? "拖动画面金色光源点调整方向 · 右侧调节顺/侧/逆光与软硬 · 滚轮缩放"
            : hasShadow
            ? "拖动金色控制点调整投影方向 · V 明度体检 · 滚轮缩放"
            : "原画/AI 光影模式 · V 明度体检 · 滚轮缩放"
          : tool === "magic_wand"
          ? "点击残留白底即可挖空 · Ctrl+Z 撤销上一步"
          : tool === "matting_restore"
          ? "涂抹被误抠穿的角色部位即可从原图恢复 · Ctrl+Z 撤销"
          : tool === "sam_occlude"
          ? "左键前景 · 右键排除 · Enter 确认"
          : "滚轮缩放 · 空格平移 · Ctrl+Z 撤销"}
      </div>
    </footer>
  );
};
