import React from "react";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  icon?: React.ReactNode;
  disabled?: boolean;
  title?: string;
}

interface SegmentedControlProps<T extends string> {
  value: T;
  options: Array<SegmentOption<T>>;
  onChange: (value: T) => void;
  accent?: "indigo" | "amber";
}

export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
}: SegmentedControlProps<T>) {
  return (
    <div
      className="grid gap-0.5 p-0.5 rounded-md bg-black/40 border border-white/[0.06]"
      style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        const disabled = Boolean(opt.disabled);
        return (
          <button
            key={opt.value}
            type="button"
            disabled={disabled}
            title={opt.title}
            onClick={() => {
              if (!disabled) onChange(opt.value);
            }}
            className={`py-1.5 px-2 rounded-[5px] text-[11px] font-medium flex items-center justify-center gap-1 transition ${
              disabled
                ? "text-zinc-600 cursor-not-allowed opacity-60"
                : active
                ? "bg-[#2a2a2f] text-zinc-100 shadow-xs"
                : "text-zinc-500 hover:text-zinc-200"
            }`}
          >
            {opt.icon}
            <span className="truncate">{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
