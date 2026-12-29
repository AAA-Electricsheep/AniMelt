import React from "react";
import { ArrowLeft, Contrast, Eye, Search, Settings } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { TOOL_BY_ID } from "../../tools/registry";
import type { AtomicToolId } from "../../tools/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { ToolIcon } from "../hub/ToolCard";

interface Props {
  toolId: AtomicToolId;
  isRelayed?: boolean;
  onBackToHub: () => void;
  onOpenCommandPalette: () => void;
  onOpenSettings: () => void;
}

export const ToolHeaderBar: React.FC<Props> = ({
  toolId,
  isRelayed = false,
  onBackToHub,
  onOpenCommandPalette,
  onOpenSettings,
}) => {
  const {
    hasBg,
    hasCutout,
    compareRawMode,
    valueCheckMode,
    setCompareRawMode,
    setValueCheckMode,
  } = useWorkbenchStore(
    useShallow((s) => ({
      hasBg: Boolean(s.project?.bg_filename),
      hasCutout: Boolean(s.project?.has_cutout),
      compareRawMode: s.compareRawMode,
      valueCheckMode: s.valueCheckMode,
      setCompareRawMode: s.setCompareRawMode,
      setValueCheckMode: s.setValueCheckMode,
    }))
  );

  const meta = TOOL_BY_ID[toolId];
  const canCompare = hasBg || hasCutout;

  return (
    <header className="h-11 shrink-0 px-3 bg-[#121214] border-b border-white/[0.07] flex items-center justify-between gap-3">
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={onBackToHub}
          className="h-7 px-2 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06] inline-flex items-center gap-1.5 text-[12px] transition-colors shrink-0"
          title="返回工具箱大厅"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">工具大厅</span>
        </button>

        <span className="text-zinc-700 shrink-0">/</span>

        <div className="flex items-center gap-2 min-w-0">
          <ToolIcon toolId={toolId} className="w-3.5 h-3.5 text-zinc-300 shrink-0" />
          <span className="text-[12.5px] font-medium text-zinc-100 truncate">
            {meta.title}
          </span>
          <span className="hidden md:inline text-[10.5px] px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.06] text-zinc-400 shrink-0">
            {isRelayed ? "流程接力" : "单一工具"}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={() => setCompareRawMode(!compareRawMode)}
          disabled={!canCompare}
          title={canCompare ? "切换原图对比（也可按住空格）" : "还差：导入图片后可对比"}
          className={`h-7 px-2 rounded-md border text-[11px] inline-flex items-center gap-1.5 transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
            compareRawMode
              ? "bg-white/[0.12] border-white/[0.2] text-zinc-100"
              : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
          }`}
        >
          <Eye className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">对比原图</span>
        </button>

        <button
          type="button"
          onClick={() => setValueCheckMode(!valueCheckMode)}
          disabled={!canCompare}
          title={canCompare ? "黑白明度对比检查" : "还差：导入图片后可检查明度"}
          className={`h-7 px-2 rounded-md border text-[11px] inline-flex items-center gap-1.5 transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
            valueCheckMode
              ? "bg-white/[0.12] border-white/[0.2] text-zinc-100"
              : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
          }`}
        >
          <Contrast className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">明度</span>
        </button>

        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="h-7 px-2 rounded-md bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.07] text-[11px] text-zinc-400 inline-flex items-center gap-1.5 transition-colors"
          title="快速搜索并切换工具 (Ctrl+K)"
        >
          <Search className="w-3.5 h-3.5" />
          <span className="hidden md:inline">Ctrl K</span>
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          className="h-7 w-7 rounded-md bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.07] text-zinc-300 inline-flex items-center justify-center transition-colors"
          title="模型与偏好设置"
        >
          <Settings className="w-3.5 h-3.5" />
        </button>
      </div>
    </header>
  );
};
