import React, { useEffect } from "react";
import { Download, X } from "lucide-react";
import type { CanvasActions } from "./CanvasWorkspace";
import { StepExportPanel } from "./steps/StepExportPanel";

interface Props {
  open: boolean;
  onClose: () => void;
  actionsRef: React.MutableRefObject<CanvasActions | null>;
}

export const ExportModal: React.FC<Props> = ({ open, onClose, actionsRef }) => {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-md rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl overflow-hidden text-xs">
        <div className="px-4 py-3 border-b border-white/[0.07] flex items-center justify-between bg-[#141416]">
          <div className="flex items-center gap-2">
            <Download className="w-4 h-4 text-zinc-200" />
            <h2 className="text-sm font-semibold text-zinc-100">导出成品与工程归档</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-100 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[76vh] overflow-y-auto bg-[#141416]">
          <StepExportPanel actionsRef={actionsRef} />
        </div>
      </div>
    </div>
  );
};
