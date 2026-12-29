import React, { useEffect, useMemo, useState } from "react";
import { Eye, EyeOff, Layers, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";

export const PsdImportModal: React.FC = () => {
  const { projectId, pendingPsd, setPendingPsd, setProject, setStep, setBusy, notify } =
    useWorkbenchStore(
      useShallow((s) => ({
        projectId: s.project?.id ?? null,
        pendingPsd: s.pendingPsd,
        setPendingPsd: s.setPendingPsd,
        setProject: s.setProject,
        setStep: s.setStep,
        setBusy: s.setBusy,
        notify: s.notify,
      }))
    );

  const [charIdx, setCharIdx] = useState<number | null>(null);
  const [bgMode, setBgMode] = useState<"merged_others" | "layer" | "none">("merged_others");
  const [bgIdx, setBgIdx] = useState<number | null>(null);
  const [autoMatting, setAutoMatting] = useState(true);

  useEffect(() => {
    if (!pendingPsd) return;
    // Default smart pick: topmost visible layer as character, bottommost visible layer as fallback bg
    const visible = pendingPsd.layers.filter((l) => l.visible && l.width > 0 && l.height > 0);
    setCharIdx(visible.length > 0 ? visible[0].index : null);
    setBgIdx(visible.length > 1 ? visible[visible.length - 1].index : null);
    setBgMode(visible.length > 1 ? "merged_others" : "none");
  }, [pendingPsd]);

  useEffect(() => {
    if (!pendingPsd) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPendingPsd(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [pendingPsd, setPendingPsd]);

  const canImport = useMemo(() => {
    if (!pendingPsd || !projectId) return false;
    if (charIdx === null && bgMode === "none") return false;
    if (bgMode === "layer" && bgIdx === null) return false;
    return true;
  }, [pendingPsd, projectId, charIdx, bgMode, bgIdx]);

  if (!pendingPsd || !projectId) return null;

  const handleConfirm = async () => {
    if (!canImport) return;
    const info = pendingPsd;
    setPendingPsd(null);
    try {
      setBusy("正在导入 PSD 图层并对齐坐标...");
      const updated = await api.importPsd(projectId, {
        psd_token: info.psd_token,
        char_layer_index: charIdx,
        bg_mode: bgMode,
        bg_layer_index: bgMode === "layer" ? bgIdx : null,
        auto_matting: autoMatting,
      });
      setProject(updated);
      if (charIdx !== null && bgMode === "none") {
        setStep("cutout");
      } else if (charIdx !== null) {
        setStep("grade");
      }
      notify("success", `已从「${info.filename}」导入图层并保留原位坐标`);
    } catch (err) {
      notify("error", `PSD 导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setPendingPsd(null);
      }}
    >
      <div className="w-full max-w-lg rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl overflow-hidden text-xs">
        <div className="px-4 py-3 border-b border-white/[0.07] bg-[#141416] flex items-center justify-between">
          <div className="flex items-center gap-2 min-w-0">
            <Layers className="w-4 h-4 text-zinc-200 shrink-0" />
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-zinc-100 truncate">
                导入 PSD 图层 · {pendingPsd.filename}
              </h2>
              <p className="text-[10.5px] text-zinc-500 font-mono">
                {pendingPsd.width} × {pendingPsd.height} px · {pendingPsd.layer_count} 个图层
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setPendingPsd(null)}
            className="p-1 rounded-md hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-100 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 bg-[#141416]">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-zinc-300">选择角色 / 目标图层</span>
            <span className="text-[10px] text-zinc-500">点击设为角色层</span>
          </div>

          <div className="max-h-56 overflow-y-auto rounded-lg border border-white/[0.07] bg-[#0e0e10] divide-y divide-white/[0.05]">
            {pendingPsd.layers.map((layer) => {
              const isChar = charIdx === layer.index;
              const isBg = bgMode === "layer" && bgIdx === layer.index;
              const isEmpty = layer.width <= 0 || layer.height <= 0;
              return (
                <button
                  key={layer.index}
                  type="button"
                  disabled={isEmpty}
                  title={isEmpty ? "调整图层或空图层，无法单独作为角色层导入" : undefined}
                  onClick={() => setCharIdx(isChar ? null : layer.index)}
                  className={`w-full px-2.5 py-2 flex items-center gap-2.5 text-left transition disabled:opacity-40 disabled:cursor-not-allowed ${
                    isChar
                      ? "bg-white/[0.1] text-white"
                      : "hover:bg-white/[0.04] text-zinc-300"
                  }`}
                >
                  <div className="w-9 h-9 rounded bg-[#18181b] border border-white/[0.08] overflow-hidden shrink-0 flex items-center justify-center">
                    {layer.thumbnail ? (
                      <img
                        src={layer.thumbnail}
                        alt={layer.name}
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <Layers className="w-3.5 h-3.5 text-zinc-600" />
                    )}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[11.5px] font-medium truncate">{layer.name}</span>
                      {layer.is_group && (
                        <span className="px-1 py-0.2 rounded bg-white/[0.08] text-zinc-400 text-[9px] shrink-0">
                          组
                        </span>
                      )}
                      {layer.kind === "smartobject" && (
                        <span className="px-1 py-0.2 rounded bg-white/[0.08] text-zinc-400 text-[9px] shrink-0">
                          智能
                        </span>
                      )}
                      {layer.clipping && (
                        <span className="px-1 py-0.2 rounded bg-amber-500/15 text-amber-300/90 text-[9px] shrink-0">
                          剪贴
                        </span>
                      )}
                      {layer.visible ? (
                        <Eye className="w-3 h-3 text-zinc-500 shrink-0" />
                      ) : (
                        <EyeOff className="w-3 h-3 text-zinc-600 shrink-0" />
                      )}
                    </div>
                    <div className="text-[10px] font-mono text-zinc-500">
                      {isEmpty
                        ? `调整/空图层 (${layer.kind})`
                        : `${layer.width}×${layer.height} @ (${layer.left}, ${layer.top})`}
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {isChar && (
                      <span className="px-1.5 py-0.5 rounded bg-zinc-100 text-zinc-950 text-[10px] font-medium">
                        角色
                      </span>
                    )}
                    {isBg && (
                      <span className="px-1.5 py-0.5 rounded bg-white/[0.14] text-zinc-200 text-[10px]">
                        底图
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Background source mode */}
          <div className="space-y-1.5 pt-1">
            <div className="text-[11px] font-medium text-zinc-300">底图来源</div>
            <div className="grid grid-cols-3 gap-1.5">
              {[
                { id: "merged_others" as const, label: "合并其余层", desc: "推荐：保留原背景" },
                { id: "layer" as const, label: "指定单个层", desc: "从下方选择" },
                { id: "none" as const, label: "不导入底图", desc: "仅单图抠图" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setBgMode(opt.id)}
                  className={`p-2 rounded-lg border text-left transition ${
                    bgMode === opt.id
                      ? "bg-white/[0.1] border-white/[0.2] text-white"
                      : "bg-[#18181b] border-white/[0.07] text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <div className="text-[11px] font-medium">{opt.label}</div>
                  <div className="text-[9.5px] text-zinc-500 mt-0.5">{opt.desc}</div>
                </button>
              ))}
            </div>

            {bgMode === "layer" && (
              <div className="flex flex-wrap gap-1 pt-1">
                {pendingPsd.layers.map((layer) => (
                  <button
                    key={layer.index}
                    type="button"
                    onClick={() => setBgIdx(layer.index)}
                    className={`px-2 py-1 rounded-md border text-[10.5px] transition max-w-[140px] truncate ${
                      bgIdx === layer.index
                        ? "bg-white/[0.14] border-white/[0.25] text-white"
                        : "bg-[#18181b] border-white/[0.07] text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {layer.name}
                  </button>
                ))}
              </div>
            )}
          </div>

          <label className="flex items-center gap-2 text-[11px] text-zinc-400 cursor-pointer pt-1">
            <input
              type="checkbox"
              checked={autoMatting}
              onChange={(e) => setAutoMatting(e.target.checked)}
              className="accent-zinc-200"
            />
            <span>若角色图层无透明通道，导入后自动运行 AI 抠图</span>
          </label>
        </div>

        <div className="px-4 py-3 border-t border-white/[0.07] bg-[#121214] flex items-center justify-between gap-2">
          <span className="text-[10.5px] text-zinc-500">
            {!canImport ? "请至少选择一个角色图层或底图" : "导出时将自动保留原画布坐标对齐"}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setPendingPsd(null)}
              className="h-7 px-3 rounded-md bg-white/[0.06] hover:bg-white/[0.1] text-zinc-300 text-[11.5px] transition"
            >
              取消
            </button>
            <button
              type="button"
              disabled={!canImport}
              title={!canImport ? "还差：至少选择一个角色层或底图" : "确认导入到工作台"}
              onClick={handleConfirm}
              className="h-7 px-3.5 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-35 disabled:cursor-not-allowed text-zinc-950 font-medium text-[11.5px] transition"
            >
              确认导入
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
