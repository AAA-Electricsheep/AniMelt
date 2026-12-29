import React from "react";
import {
  ArrowUpRight,
  Contrast,
  Layers,
  Maximize2,
  Palette,
  Scissors,
  Sun,
  Wand2,
} from "lucide-react";
import type { AtomicToolId, ToolMeta } from "../../tools/types";

export function ToolIcon({
  toolId,
  className = "w-4 h-4",
}: {
  toolId: AtomicToolId;
  className?: string;
}) {
  switch (toolId) {
    case "matting":
      return <Scissors className={className} />;
    case "upscale":
      return <Maximize2 className={className} />;
    case "normal_relight":
      return <Sun className={className} />;
    case "contact_shadow":
      return <Contrast className={className} />;
    case "depth":
      return <Layers className={className} />;
    case "sam":
      return <Wand2 className={className} />;
    case "film_grade":
      return <Palette className={className} />;
  }
}

interface Props {
  tool: ToolMeta;
  statusLabel: string;
  statusTone: "ready" | "fallback" | "requires_pt" | "zero_dep";
  onOpen: (id: AtomicToolId) => void;
}

export const ToolCard: React.FC<Props> = ({ tool, statusLabel, statusTone, onOpen }) => {
  const dotClass =
    statusTone === "ready" || statusTone === "zero_dep"
      ? "bg-emerald-400/90"
      : statusTone === "fallback"
      ? "bg-amber-400/90"
      : "bg-zinc-500";

  return (
    <button
      type="button"
      onClick={() => onOpen(tool.id)}
      title={tool.psHint}
      className="group relative flex flex-col text-left p-4 rounded-lg bg-[#141416] border border-white/[0.07] hover:border-white/[0.2] hover:bg-[#18181b] transition-colors focus:outline-none focus:border-white/[0.28]"
    >
      <div className="flex items-start justify-between gap-3 mb-3">
        <div className="w-8 h-8 rounded-md bg-white/[0.04] border border-white/[0.07] flex items-center justify-center text-zinc-200 group-hover:text-white group-hover:border-white/[0.14] transition-colors">
          <ToolIcon toolId={tool.id} className="w-4 h-4" />
        </div>
        <ArrowUpRight className="w-3.5 h-3.5 text-zinc-600 group-hover:text-zinc-300 transition-colors shrink-0 mt-0.5" />
      </div>

      <div className="text-[13px] font-medium text-zinc-100 leading-snug mb-1">
        {tool.title}
      </div>
      <div className="text-[11.5px] text-zinc-400 leading-relaxed line-clamp-2 flex-1">
        {tool.shortDesc}
      </div>

      <div className="mt-3.5 pt-2.5 border-t border-white/[0.05] flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
          {tool.badges.slice(0, 2).map((badge) => (
            <span
              key={badge}
              className="px-1.5 py-0.5 rounded bg-white/[0.04] text-[10px] text-zinc-400 border border-white/[0.06] whitespace-nowrap"
            >
              {badge}
            </span>
          ))}
        </div>
        <span className="inline-flex items-center gap-1.5 text-[10px] text-zinc-400 whitespace-nowrap shrink-0">
          <span className={`w-1.5 h-1.5 rounded-full ${dotClass}`} />
          {statusLabel}
        </span>
      </div>
    </button>
  );
};
