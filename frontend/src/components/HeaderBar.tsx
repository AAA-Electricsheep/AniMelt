import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  ChevronDown,
  Contrast,
  Download,
  Eye,
  Maximize2,
  Plus,
  Settings,
  Trash2,
  Undo2,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../api";
import { useWorkbenchStore } from "../store/useWorkbenchStore";
import type { CanvasActions } from "./CanvasWorkspace";

interface Props {
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onOpenCreateProject: () => void;
  onOpenSettings: () => void;
  onOpenExport: () => void;
  onBackToHub?: () => void;
}

export const HeaderBar: React.FC<Props> = ({
  actionsRef,
  onOpenCreateProject,
  onOpenSettings,
  onOpenExport,
  onBackToHub,
}) => {
  const {
    health,
    projects,
    projectId,
    projectName,
    hasBg,
    hasCutout,
    step,
    compareRawMode,
    valueCheckMode,
    setProjects,
    setProject,
    setStep,
    setCompareRawMode,
    setValueCheckMode,
    notify,
  } = useWorkbenchStore(
    useShallow((s) => ({
      health: s.health,
      projects: s.projects,
      projectId: s.project?.id ?? "",
      projectName: s.project?.name ?? "未选择工程",
      hasBg: Boolean(s.project?.bg_filename),
      hasCutout: Boolean(s.project?.has_cutout),
      step: s.step,
      compareRawMode: s.compareRawMode,
      valueCheckMode: s.valueCheckMode,
      setProjects: s.setProjects,
      setProject: s.setProject,
      setStep: s.setStep,
      setCompareRawMode: s.setCompareRawMode,
      setValueCheckMode: s.setValueCheckMode,
      notify: s.notify,
    }))
  );

  const [menuOpen, setMenuOpen] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) {
      setConfirmDeleteId(null);
      return;
    }
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen]);

  const handleSelectProject = async (id: string) => {
    setMenuOpen(false);
    if (id === projectId) return;
    try {
      await actionsRef.current?.flushDirtyLayers();
      const fresh = await api.getProject(id);
      setProject(fresh);
      if (!fresh.bg_filename) {
        setStep("source");
        notify("info", `工程「${fresh.name}」尚未导入背景图，请先导入实景底图或 .psd`);
      }
    } catch (err) {
      notify("error", `切换工程失败: ${(err as Error).message}`);
    }
  };

  const handleDeleteProject = async (id: string, name: string) => {
    try {
      await api.deleteProject(id);
      const remaining = projects.filter((p) => p.id !== id);
      if (id === projectId) {
        if (remaining.length > 0) {
          const fresh = await api.getProject(remaining[0].id);
          setProjects(remaining);
          setProject(fresh);
        } else {
          const created = await api.createProject("默认实景融合工程");
          setProjects([created]);
          setProject(created);
          setStep("source");
        }
      } else {
        setProjects(remaining);
      }
      setConfirmDeleteId(null);
      notify("success", `已删除工程「${name}」`);
    } catch (err) {
      notify("error", `删除工程失败: ${(err as Error).message}`);
    }
  };

  const gpuTooltip = health
    ? [
        health.cuda.available
          ? `GPU: ${health.cuda.device} (${health.cuda.vram_gb}GB)`
          : "运行模式: CPU",
        `ComfyUI: ${health.comfyui_connected ? "已连接" : "未连接"} (${health.comfyui_url})`,
      ].join("\n")
    : "";

  return (
    <header className="h-11 bg-[#141416] border-b border-white/[0.07] px-3.5 flex items-center justify-between gap-4 shrink-0 select-none">
      {/* Left: Back to Hub + Brand mark + Custom Project Dropdown */}
      <div className="flex items-center gap-2.5 min-w-0">
        {onBackToHub && (
          <>
            <button
              type="button"
              onClick={onBackToHub}
              className="h-7 px-2 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06] inline-flex items-center gap-1 text-[11.5px] transition shrink-0"
              title="返回工具箱大厅"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">大厅</span>
            </button>
            <span className="text-zinc-700">|</span>
          </>
        )}
        <div className="flex items-center gap-1.5 shrink-0" title="AniMelt v1.5.0">
          <img
            src="/app-icon.png"
            alt="AniMelt"
            className="w-4.5 h-4.5 rounded-[4px] object-cover ring-1 ring-white/[0.12]"
          />
          <span className="text-[11.5px] font-semibold tracking-wider text-zinc-200">
            AniMelt
          </span>
          <span className="text-[9.5px] font-mono text-zinc-500">v1.5</span>
        </div>
        <span className="text-zinc-700">/</span>

        <div ref={menuRef} className="relative">
          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            className="h-7 px-2 rounded-md hover:bg-white/[0.06] text-xs font-medium text-zinc-100 flex items-center gap-1.5 max-w-[200px] transition"
          >
            <span className="truncate">{projectName}</span>
            <ChevronDown className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
          </button>

          {menuOpen && (
            <div className="absolute left-0 top-full mt-1.5 w-56 rounded-lg bg-[#18181b] border border-white/[0.1] shadow-[0_14px_36px_rgba(0,0,0,0.65)] py-1 z-50 text-xs">
              <div className="px-2.5 py-1 text-[10px] font-medium text-zinc-500 uppercase tracking-wider">
                工程列表
              </div>
              <div className="max-h-60 overflow-y-auto">
                {projects.map((p) => {
                  const selected = p.id === projectId;
                  const confirming = confirmDeleteId === p.id;
                  return (
                    <div
                      key={p.id}
                      className={`group px-2.5 py-1.5 flex items-center justify-between gap-2 transition ${
                        selected
                          ? "bg-white/[0.08] text-white"
                          : "text-zinc-300 hover:bg-white/[0.05] hover:text-white"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSelectProject(p.id)}
                        className="flex-1 min-w-0 text-left flex items-center gap-1.5"
                      >
                        {selected && <Check className="w-3 h-3 text-zinc-200 shrink-0" />}
                        <span className="truncate">{p.name}</span>
                      </button>

                      {confirming ? (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDeleteProject(p.id, p.name);
                          }}
                          className="px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-[10px] font-medium shrink-0 transition"
                        >
                          确认删除
                        </button>
                      ) : (
                        <button
                          type="button"
                          title="删除此工程"
                          onClick={(e) => {
                            e.stopPropagation();
                            setConfirmDeleteId(p.id);
                          }}
                          className="p-1 rounded opacity-55 group-hover:opacity-100 hover:bg-rose-500/20 text-zinc-400 hover:text-rose-300 shrink-0 transition"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
              <div className="my-1 border-t border-white/[0.07]" />
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onOpenCreateProject();
                }}
                className="w-full px-2.5 py-1.5 text-left text-zinc-200 hover:bg-white/[0.06] flex items-center gap-1.5 transition"
              >
                <Plus className="w-3.5 h-3.5 text-zinc-400" />
                <span>新建工程...</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Center: Context-Aware Darkroom View Actions (only show what actually works in current mode) */}
      <div className="hidden md:flex items-center gap-1 text-xs">
        {step === "cutout" && hasCutout && (
          <button
            type="button"
            onClick={() => actionsRef.current?.undo()}
            className="h-7 px-2 rounded-md hover:bg-white/[0.06] text-zinc-400 hover:text-zinc-100 flex items-center gap-1.5 text-[11px] transition"
            title="撤销遮挡画笔 (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
            <span>撤销画笔</span>
          </button>
        )}

        {(step === "grade" || step === "export") && hasCutout && (
          <button
            type="button"
            onClick={() => setCompareRawMode(!compareRawMode)}
            className={`h-7 px-2.5 rounded-md flex items-center gap-1.5 text-[11px] font-medium transition ${
              compareRawMode
                ? "bg-amber-400 text-zinc-950"
                : "text-zinc-300 hover:text-white hover:bg-white/[0.06]"
            }`}
            title="对比融合前的原始叠加效果"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>{compareRawMode ? "原图对比中" : "对比原图"}</span>
          </button>
        )}

        {hasBg && (
          <button
            type="button"
            onClick={() => setValueCheckMode(!valueCheckMode)}
            className={`h-7 px-2.5 rounded-md flex items-center gap-1.5 text-[11px] font-medium transition ${
              valueCheckMode
                ? "bg-white/[0.16] text-white ring-1 ring-white/25"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06]"
            }`}
            title="黑白明度检查 (V)"
          >
            <Contrast className="w-3.5 h-3.5" />
            <span>明度</span>
          </button>
        )}

        {hasBg && (
          <button
            type="button"
            onClick={() => actionsRef.current?.fitView()}
            className="h-7 w-7 rounded-md hover:bg-white/[0.06] text-zinc-400 hover:text-zinc-100 flex items-center justify-center transition"
            title="适配画布"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Right: Hardware Status + Settings + Single Primary Export CTA */}
      <div className="flex items-center gap-2 text-xs shrink-0">
        {health && (
          <div
            title={gpuTooltip}
            className="hidden sm:flex items-center gap-1.5 text-[10.5px] font-mono text-zinc-500 pr-1"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                health.cuda.available ? "bg-emerald-400/80" : "bg-amber-400/80"
              }`}
            />
            <span className="hidden lg:inline">
              {health.cuda.available ? `${health.cuda.vram_gb}G` : "CPU"}
            </span>
          </div>
        )}

        <button
          type="button"
          onClick={onOpenSettings}
          className="h-7 w-7 rounded-md hover:bg-white/[0.06] text-zinc-400 hover:text-zinc-100 flex items-center justify-center transition"
          title="接口与显存设置"
        >
          <Settings className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={onOpenExport}
          disabled={!hasBg && !hasCutout}
          title={!hasBg && !hasCutout ? "还差：先导入底图或角色图片" : "导出成品图像或分层 .psd"}
          className="h-7 px-3 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-30 disabled:cursor-not-allowed text-zinc-950 font-medium flex items-center gap-1.5 text-[11.5px] transition"
        >
          <Download className="w-3.5 h-3.5" />
          <span>导出成品</span>
        </button>
      </div>
    </header>
  );
};
