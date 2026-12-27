import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";

interface Props {
  title: string;
  badge?: string;
  badgeTone?: "neutral" | "active" | "amber" | "emerald";
  action?: React.ReactNode;
  collapsible?: boolean;
  defaultOpen?: boolean;
  children: React.ReactNode;
}

/**
 * Seamless desktop Inspector section (Lightroom / Capture One style):
 * flat divider-based hierarchy with zero nested card clutter.
 */
export const SectionCard: React.FC<Props> = ({
  title,
  badge,
  action,
  collapsible = false,
  defaultOpen = true,
  children,
}) => {
  const [open, setOpen] = useState(defaultOpen);
  const isOpen = collapsible ? open : true;

  return (
    <section className="border-b border-white/[0.06] last:border-b-0">
      <div
        onClick={collapsible ? () => setOpen((v) => !v) : undefined}
        className={`px-4 py-2.5 flex items-center justify-between gap-2 ${
          collapsible ? "cursor-pointer select-none hover:bg-white/[0.025] transition" : ""
        }`}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {collapsible &&
            (isOpen ? (
              <ChevronDown className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 text-zinc-600 shrink-0" />
            ))}
          <span className="text-[11px] font-semibold tracking-wide text-zinc-300 truncate">
            {title}
          </span>
          {badge && (
            <span className="text-[10px] font-mono text-zinc-500 shrink-0">{badge}</span>
          )}
        </div>
        {action && (
          <div
            className="shrink-0"
            onClick={(e) => {
              if (collapsible) e.stopPropagation();
            }}
          >
            {action}
          </div>
        )}
      </div>
      {isOpen && <div className="px-4 pb-4 pt-1 space-y-3">{children}</div>}
    </section>
  );
};
