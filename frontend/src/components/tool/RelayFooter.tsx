import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  Copy,
  Download,
  FileOutput,
  LayoutGrid,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../../api";
import { TOOL_BY_ID, getHandoffReadiness } from "../../tools/registry";
import type { AtomicToolId, ToolId } from "../../tools/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import type { CanvasActions } from "../CanvasWorkspace";
import { ToolIcon } from "../hub/ToolCard";

interface Props {
  toolId: AtomicToolId;
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onBackToHub: () => void;
  onHandoff: (targetId: ToolId) => void;
  onOpenExport: () => void;
}

export const RelayFooter: React.FC<Props> = ({
  toolId,
  actionsRef,
  onBackToHub,
  onHandoff,
  onOpenExport,
}) => {
  const { project, notify, setBusy } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      notify: s.notify,
      setBusy: s.setBusy,
    }))
  );

  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const meta = TOOL_BY_ID[toolId];

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const hasCutout = Boolean(project?.has_cutout);
  const hasBg = Boolean(project?.bg_filename);
  const hasAnyAsset = hasCutout || hasBg;

  const sortedNextTools = [...meta.nextTools]
    .map((tid) => ({
      tid,
      readiness: getHandoffReadiness(tid, hasCutout, hasBg),
    }))
    .sort((a, b) => a.readiness.priority - b.readiness.priority);

  const handleCopyCutoutToClipboard = async () => {
    if (!project || !hasCutout) return;
    try {
      setBusy("正在复制透明 PNG 到剪贴板...");
      await actionsRef.current?.flushDirtyLayers();
      const url = resolveApiUrl(
        `/api/projects/${project.id}/files/assets/char_cutout.png?v=${project.cutout_version}`
      );
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      await navigator.clipboard.write([
        new ClipboardItem({ [blob.type || "image/png"]: blob }),
      ]);
      notify("success", "已复制透明 PNG，可直接切回 Photoshop Ctrl+V 粘贴");
    } catch (err) {
      notify("error", `复制失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleExportPsd = async () => {
    if (!project || !hasAnyAsset) return;
    try {
      setBusy("正在生成分层 .psd...");
      await actionsRef.current?.flushDirtyLayers();
      const res = await api.exportPsd(project.id, {
        mode: project.bg_filename ? "aligned" : "cutout_only",
        include_bg: Boolean(project.bg_filename),
        include_shadow: Boolean(project.bg_filename && project.has_cutout),
        include_fused_char: hasCutout,
        include_raw_char: hasCutout,
        include_depth: Boolean(project.bg_filename),
      });
      notify("success", `已导出分层 PSD：${res.filename}`);
    } catch (err) {
      notify("error", `导出 PSD 失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  return (
    <footer className="h-11 shrink-0 px-3 bg-[#121214] border-t border-white/[0.07] flex items-center justify-between gap-3">
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={onBackToHub}
          className="h-7 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.07] text-[11.5px] text-zinc-300 inline-flex items-center gap-1.5 transition-colors shrink-0"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>返回大厅</span>
        </button>
        <span className="hidden lg:inline text-[11px] text-zinc-500 truncate">
          {meta.psHint}
        </span>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={handleCopyCutoutToClipboard}
          disabled={!hasCutout}
          title={hasCutout ? "复制当前透明角色 PNG 到剪贴板（可直贴 PS）" : "还差：导入角色图或完成抠图"}
          className="h-7 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] disabled:opacity-40 disabled:cursor-not-allowed border border-white/[0.07] text-[11.5px] text-zinc-200 inline-flex items-center gap-1.5 transition-colors"
        >
          <Copy className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">复制回 PS</span>
        </button>

        <button
          type="button"
          onClick={handleExportPsd}
          disabled={!hasAnyAsset}
          title={hasAnyAsset ? "导出分层 .psd 文件（保留独立图层）" : "还差：先导入图片或 .psd"}
          className="h-7 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] disabled:opacity-40 disabled:cursor-not-allowed border border-white/[0.07] text-[11.5px] text-zinc-200 inline-flex items-center gap-1.5 transition-colors"
        >
          <FileOutput className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">导出 .psd</span>
        </button>

        <button
          type="button"
          onClick={onOpenExport}
          disabled={!hasAnyAsset}
          title={hasAnyAsset ? "打开完整导出弹窗（PNG / JPG / PSD）" : "还差：先导入图片或 .psd"}
          className="h-7 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] disabled:opacity-40 disabled:cursor-not-allowed border border-white/[0.07] text-[11.5px] text-zinc-200 inline-flex items-center gap-1.5 transition-colors"
        >
          <Download className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">导出</span>
        </button>

        {/* Send to Next Tool Dropdown */}
        <div className="relative" ref={menuRef}>
          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            className="h-7 px-3 rounded-md bg-zinc-100 hover:bg-white text-zinc-950 text-[11.5px] font-medium inline-flex items-center gap-1.5 transition-colors"
            title="保留当前产物，直接切换到下一个工具继续处理"
          >
            <span>送往下一工具</span>
            <ChevronDown className="w-3.5 h-3.5" />
          </button>

          {menuOpen && (
            <div className="absolute right-0 bottom-9 w-64 rounded-lg bg-[#18181b] border border-white/[0.12] shadow-2xl p-1 z-40">
              <div className="px-2 py-1 text-[10px] text-zinc-500">
                保留当前产物接力 · 已按素材就绪度排序
              </div>
              {sortedNextTools.map(({ tid, readiness }) => {
                const isWb = tid === "workbench";
                const label = isWb ? "实景融合完整工作台" : TOOL_BY_ID[tid].title;
                const badgeClass =
                  readiness.status === "ready"
                    ? "text-emerald-400/90 bg-emerald-500/10 border-emerald-500/20"
                    : readiness.status === "workbench"
                    ? "text-zinc-400 bg-white/[0.04] border-white/[0.08]"
                    : "text-amber-300/90 bg-amber-500/10 border-amber-500/20";
                return (
                  <button
                    key={tid}
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onHandoff(tid);
                    }}
                    className="w-full flex items-center gap-2 px-2.5 py-2 rounded-md text-left text-[12px] text-zinc-200 hover:bg-white/[0.08] transition-colors"
                  >
                    {isWb ? (
                      <LayoutGrid className="w-3.5 h-3.5 text-zinc-300 shrink-0" />
                    ) : (
                      <ToolIcon toolId={tid} className="w-3.5 h-3.5 text-zinc-300 shrink-0" />
                    )}
                    <span className="flex-1 truncate">{label}</span>
                    <span
                      className={`px-1.5 py-0.5 rounded border text-[9.5px] leading-none shrink-0 ${badgeClass}`}
                    >
                      {readiness.label}
                    </span>
                    <ArrowRight className="w-3 h-3 text-zinc-500 shrink-0" />
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </footer>
  );
};
