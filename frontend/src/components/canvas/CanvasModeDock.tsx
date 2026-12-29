import React from "react";
import { ImagePlus, Scissors, SlidersHorizontal } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useWorkbenchStore, type WorkflowStep } from "../../store/useWorkbenchStore";

const DOCK_MODES: Array<{
  id: WorkflowStep;
  label: string;
  desc: string;
  icon: React.ReactNode;
}> = [
  {
    id: "source",
    label: "素材与 PSD",
    desc: "导入底图、角色或分层 .psd",
    icon: <ImagePlus className="w-3.5 h-3.5" />,
  },
  {
    id: "cutout",
    label: "抠图与摆位",
    desc: "独立抠图、边缘精修与前景遮挡（免底图可用）",
    icon: <Scissors className="w-3.5 h-3.5" />,
  },
  {
    id: "grade",
    label: "光影与胶片",
    desc: "定向光、阴影、胶片预设与分层 .psd 导出",
    icon: <SlidersHorizontal className="w-3.5 h-3.5" />,
  },
];

export const CanvasModeDock: React.FC = () => {
  const { viewMode, step, setStep } = useWorkbenchStore(
    useShallow((s) => ({
      viewMode: s.viewMode,
      step: s.step,
      setStep: s.setStep,
    }))
  );

  // Only show the 3-module dock in the full multi-step workbench, never in single atomic tools
  if (viewMode !== "workbench") return null;

  const activeMode: WorkflowStep = step === "export" ? "grade" : step;

  return (
    <div className="absolute bottom-3.5 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-2 pointer-events-none max-w-[94%]">
      {/* Free-Form Modular Toolbox Dock — no linear step locks */}
      <nav
        aria-label="工作台工具模块切换"
        className="pointer-events-auto flex items-center gap-1 p-1 rounded-xl bg-[#18181b]/92 border border-white/[0.1] shadow-[0_12px_32px_rgba(0,0,0,0.6)] backdrop-blur-md"
      >
        {DOCK_MODES.map((m) => {
          const active = activeMode === m.id;
          return (
            <button
              key={m.id}
              type="button"
              title={m.desc}
              onClick={() => setStep(m.id)}
              className={`h-8 px-3 rounded-lg text-[11.5px] font-medium flex items-center gap-1.5 transition whitespace-nowrap ${
                active
                  ? "bg-white/[0.16] text-white ring-1 ring-white/20"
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
