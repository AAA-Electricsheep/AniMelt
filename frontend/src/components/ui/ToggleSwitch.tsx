import React from "react";

type Accent = "neutral" | "indigo" | "amber" | "emerald" | "violet" | "rose";

const ACTIVE_TRACK: Record<Accent, string> = {
  neutral: "bg-zinc-200",
  indigo: "bg-zinc-200",
  amber: "bg-amber-400",
  emerald: "bg-zinc-200",
  violet: "bg-zinc-200",
  rose: "bg-rose-500",
};

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: React.ReactNode;
  accent?: Accent;
  description?: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  checked,
  onChange,
  label,
  accent = "neutral",
  description,
}) => {
  const thumbDark = checked && accent !== "rose";

  return (
    <label
      className="flex items-center justify-between gap-3 cursor-pointer group select-none"
      title={description}
    >
      <div className="min-w-0 text-[11.5px] text-zinc-300 flex items-center gap-1.5 group-hover:text-zinc-100 transition">
        {label}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors ${
          checked ? ACTIVE_TRACK[accent] : "bg-white/[0.12] hover:bg-white/[0.18]"
        }`}
      >
        <span
          className={`inline-block h-3 w-3 rounded-full shadow-xs transition-transform ${
            thumbDark ? "bg-zinc-950" : "bg-white"
          } ${checked ? "translate-x-[14px]" : "translate-x-[2px]"}`}
        />
      </button>
    </label>
  );
};
