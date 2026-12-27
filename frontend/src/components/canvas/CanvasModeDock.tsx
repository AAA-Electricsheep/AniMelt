import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  ImagePlus,
  Move,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useWorkbenchStore, type WorkflowStep } from "../../store/useWorkbenchStore";

const DOCK_MODES: Array<{
  id: WorkflowStep;
  label: string;
  icon: React.ReactNode;
}> = [
  { id: "source", label: "素材导入", icon: <ImagePlus className="w-3.5 h-3.5" /> },
  { id: "cutout", label: "摆位与遮挡", icon: <Move className="w-3.5 h-3.5" /> },
  { id: "grade", label: "光影与胶片", icon: <SlidersHorizontal className="w-3.5 h-3.5" /> },
];

export const CanvasModeDock: React.FC = () => {
  const { projectId, hasBg, hasCutout, step, setStep, notify } = useWorkbenchStore(
    useShallow((s) => ({
      projectId: s.project?.id ?? "",
      hasBg: Boolean(s.project?.bg_filename),
      hasCutout: Boolean(s.project?.has_cutout),
      step: s.step,
      setStep: s.setStep,
      notify: s.notify,
    }))
  );

  const [dismissedKey, setDismissedKey] = useState<string | null>(null);

  useEffect(() => {
    setDismissedKey(null);
  }, [projectId]);

  if (!hasBg) return null;

  const activeMode: WorkflowStep = step === "export" ? "grade" : step;

  // Lightweight contextual next-step guidance pill (auto-hides in grade mode or once dismissed)
  let guideKey: string | null = null;
  let guideText: string | null = null;
  let guideActionLabel: string | null = null;
  let guideAction: (() => void) | null = null;

  if (!hasCutout && activeMode === "source") {
    guideKey = "need_char";
    guideText = "底图已就绪 · 在右侧上传或拖入角色图片，自动抠图并落位";
  } else if (hasCutout && activeMode === "source") {
    guideKey = "go_cutout";
    guideText = "角色已抠图落位 · 可前往调整摆位与前景遮挡";
    guideActionLabel = "去摆位";
    guideAction = () => setStep("cutout");
  } else if (hasCutout && activeMode === "cutout") {
    guideKey = "go_grade";
    guideText = "摆好位置与遮挡后，随时切到「光影与胶片」统一实拍氛围";
    guideActionLabel = "去融合";
    guideAction = () => setStep("grade");
  }

  const showGuide = Boolean(guideKey && guideText && dismissedKey !== guideKey);

  return (
    <div className="absolute bottom-3.5 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-2 pointer-events-none max-w-[94%]">
      {showGuide && (
        <div className="pointer-events-auto flex items-center gap-2 px-3 py-1 rounded-full bg-[#18181b]/92 border border-white/[0.1] shadow-[0_8px_24px_rgba(0,0,0,0.5)] backdrop-blur-md text-[11px] text-zinc-300 whitespace-nowrap">
          <Sparkles className="w-3 h-3 text-amber-300 shrink-0" />
          <span>{guideText}</span>
          {guideActionLabel && guideAction && (
            <button
              type="button"
              onClick={guideAction}
              className="ml-0.5 px-2 py-0.5 rounded-full bg-white/[0.12] hover:bg-white/[0.2] text-zinc-100 font-medium inline-flex items-center gap-0.5 transition"
            >
              <span>{guideActionLabel}</span>
              <ArrowRight className="w-3 h-3" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setDismissedKey(guideKey)}
            title="暂时关闭提示"
            className="p-0.5 rounded-full text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.08] transition"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      {/* Free-Form Floating Darkroom Mode Dock */}
      <nav
        aria-label="工作台自由模式切换"
        className="pointer-events-auto flex items-center gap-1 p-1 rounded-xl bg-[#18181b]/92 border border-white/[0.1] shadow-[0_12px_32px_rgba(0,0,0,0.6)] backdrop-blur-md"
      >
        {DOCK_MODES.map((m) => {
          const active = activeMode === m.id;
          const locked = m.id !== "source" && !hasCutout;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => {
                if (locked) {
                  notify("info", "请先在右侧上传角色图片，再进入此模式");
                  return;
                }
                setStep(m.id);
              }}
              className={`h-8 px-3 rounded-lg text-[11.5px] font-medium flex items-center gap-1.5 transition whitespace-nowrap ${
                active
                  ? "bg-white/[0.16] text-white ring-1 ring-white/20"
                  : locked
                  ? "text-zinc-500 hover:text-zinc-300 hover:bg-white/[0.04]"
                  : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06]"
              }`}
            >
              {m.icon}
              <span>{m.label}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
};
