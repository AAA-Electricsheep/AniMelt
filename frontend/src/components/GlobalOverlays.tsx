import React, { useEffect, useState } from "react";
import { useWorkbenchStore } from "../store/useWorkbenchStore";

const BusyOverlay: React.FC = () => {
  const busyText = useWorkbenchStore((s) => s.busyText);
  const [busyElapsedSec, setBusyElapsedSec] = useState(0);

  useEffect(() => {
    if (!busyText) {
      setBusyElapsedSec(0);
      return;
    }
    const start = Date.now();
    setBusyElapsedSec(0);
    const id = window.setInterval(() => {
      setBusyElapsedSec((Date.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [busyText]);

  if (!busyText) return null;

  const busyPercent = Math.min(95, Math.round(100 * (1 - Math.exp(-busyElapsedSec / 4.2))));

  return (
    <div className="fixed inset-0 bg-black/70 backdrop-blur-[2px] z-50 flex items-center justify-center p-4">
      <div className="w-[380px] max-w-[92vw] px-5 py-4 rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-3.5 h-3.5 border-[1.5px] border-zinc-200 border-t-transparent rounded-full animate-spin shrink-0" />
            <span className="text-xs text-zinc-100 font-medium truncate">{busyText}</span>
          </div>
          <span className="text-[11px] font-mono text-zinc-500 shrink-0 tabular-nums">
            {busyElapsedSec.toFixed(1)}s
          </span>
        </div>
        <div className="space-y-1.5">
          <div className="w-full h-1 rounded-full bg-white/[0.08] overflow-hidden relative">
            <div
              className="h-full rounded-full bg-zinc-200 transition-[width] duration-200"
              style={{ width: `${Math.max(8, busyPercent)}%` }}
            />
            <div className="absolute inset-0 w-1/3 bg-gradient-to-r from-transparent via-white/40 to-transparent animate-progress-bar" />
          </div>
          <div className="flex items-center justify-between text-[10.5px] text-zinc-500">
            <span>本地处理中</span>
            <span className="font-mono tabular-nums text-zinc-300">{busyPercent}%</span>
          </div>
        </div>
      </div>
    </div>
  );
};

const ToastBanner: React.FC = () => {
  const toast = useWorkbenchStore((s) => s.toast);
  if (!toast) return null;

  return (
    <div
      className={`fixed top-13 left-1/2 -translate-x-1/2 z-50 max-w-[60vw] px-3.5 py-1.5 rounded-lg text-[11.5px] font-medium shadow-xl border backdrop-blur-md ${
        toast.type === "error"
          ? "bg-rose-950/95 border-rose-500/35 text-rose-100"
          : toast.type === "success"
          ? "bg-[#1c1c20]/95 border-white/[0.12] text-zinc-100"
          : "bg-[#1c1c20]/95 border-white/[0.1] text-zinc-300"
      }`}
    >
      {toast.text}
    </div>
  );
};

export const GlobalOverlays: React.FC = () => (
  <>
    <BusyOverlay />
    <ToastBanner />
  </>
);
