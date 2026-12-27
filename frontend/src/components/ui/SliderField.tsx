import React from "react";

type Accent = "neutral" | "indigo" | "amber" | "emerald" | "violet";

const ACCENT_HEX: Record<Accent, string> = {
  neutral: "#e4e4e7",
  indigo: "#a1a1aa",
  amber: "#eab308",
  emerald: "#d4d4d8",
  violet: "#d4d4d8",
};

interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  displayValue?: string;
  accent?: Accent;
  hint?: string;
  onChange: (value: number) => void;
}

export const SliderField: React.FC<SliderFieldProps> = ({
  label,
  value,
  min,
  max,
  step = 0.01,
  defaultValue,
  displayValue,
  accent = "neutral",
  hint,
  onChange,
}) => {
  const pct = max > min ? Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100)) : 0;
  const canReset = defaultValue !== undefined && Math.abs(value - defaultValue) > 1e-4;

  return (
    <div className="space-y-0.5" title={hint}>
      <div className="flex items-center justify-between gap-2 text-[11px]">
        <span className="text-zinc-400 truncate">{label}</span>
        <button
          type="button"
          disabled={!canReset}
          title={canReset ? `点击复位 (${defaultValue})` : undefined}
          onClick={() => canReset && defaultValue !== undefined && onChange(defaultValue)}
          className={`font-mono text-[11px] tabular-nums transition shrink-0 ${
            canReset
              ? "text-zinc-100 hover:text-amber-300 cursor-pointer"
              : "text-zinc-500 cursor-default"
          }`}
        >
          {displayValue ?? value}
        </button>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onDoubleClick={() => defaultValue !== undefined && onChange(defaultValue)}
        onChange={(e) => onChange(Number(e.target.value))}
        style={
          {
            "--slider-pct": `${pct}%`,
            "--slider-accent": ACCENT_HEX[accent],
          } as React.CSSProperties
        }
        className="studio-slider w-full block"
      />
    </div>
  );
};
