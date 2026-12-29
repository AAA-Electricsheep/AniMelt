import React from "react";
import { useShallow } from "zustand/react/shallow";
import { useWorkbenchStore, type WorkflowStep } from "../store/useWorkbenchStore";
import type { ProjectState } from "../types";
import type { CanvasActions } from "./CanvasWorkspace";
import { StepCutoutPanel } from "./steps/StepCutoutPanel";
import { StepGradePanel } from "./steps/StepGradePanel";
import { StepSourcePanel } from "./steps/StepSourcePanel";

interface Props {
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onPersistPatch: (patch: Partial<ProjectState>) => void;
  onOpenSettings: () => void;
}

const INSPECTOR_TITLE: Record<WorkflowStep, { title: string; subtitle: string }> = {
  source: {
    title: "素材与 PSD",
    subtitle: "导入底图、角色或分层 .psd 工程",
  },
  cutout: {
    title: "抠图与摆位",
    subtitle: "免底图独立抠图、发丝微调与前景遮挡",
  },
  grade: {
    title: "光影与胶片",
    subtitle: "环境打光、阴影、胶片预设与分层 .psd 导出",
  },
  export: {
    title: "光影与胶片",
    subtitle: "环境打光、阴影、胶片预设与分层 .psd 导出",
  },
};

export const WorkflowSidebar: React.FC<Props> = ({
  actionsRef,
  onPersistPatch,
  onOpenSettings,
}) => {
  const { step } = useWorkbenchStore(
    useShallow((s) => ({
      step: s.step,
    }))
  );

  const info = INSPECTOR_TITLE[step];

  return (
    <aside className="w-[316px] h-full bg-[#141416] border-l border-white/[0.07] flex flex-col shrink-0">
      {/* Clean Darkroom Inspector Header */}
      <div className="px-4 py-2.5 border-b border-white/[0.07] bg-[#121214] shrink-0">
        <div className="text-[12px] font-semibold text-zinc-100 tracking-tight">{info.title}</div>
        <div className="text-[10.5px] text-zinc-500 mt-0.5">{info.subtitle}</div>
      </div>

      {/* Seamless Scrollable Inspector */}
      <div className="flex-1 overflow-y-auto text-xs">
        {step === "source" && (
          <StepSourcePanel onPersistPatch={onPersistPatch} onOpenSettings={onOpenSettings} />
        )}
        {step === "cutout" && (
          <StepCutoutPanel actionsRef={actionsRef} onPersistPatch={onPersistPatch} />
        )}
        {(step === "grade" || step === "export") && (
          <StepGradePanel onPersistPatch={onPersistPatch} />
        )}
      </div>
    </aside>
  );
};
