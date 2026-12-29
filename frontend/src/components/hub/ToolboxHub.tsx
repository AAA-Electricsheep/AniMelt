import React, { useMemo, useState } from "react";
import {
  ArrowRight,
  Clock,
  ClipboardPaste,
  Grid2x2,
  Layers,
  LayoutGrid,
  Maximize2,
  Palette,
  Scissors,
  Search,
  Settings,
  Sun,
  X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { TOOL_CATEGORIES, TOOL_REGISTRY, filterTools } from "../../tools/registry";
import type { AtomicToolId, ToolCategoryId, ToolId, ToolMeta } from "../../tools/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { ToolCard } from "./ToolCard";

function categoryIcon(id: ToolCategoryId) {
  switch (id) {
    case "all":
      return <Grid2x2 className="w-3.5 h-3.5" />;
    case "recent":
      return <Clock className="w-3.5 h-3.5" />;
    case "cutout":
      return <Scissors className="w-3.5 h-3.5" />;
    case "enhance":
      return <Maximize2 className="w-3.5 h-3.5" />;
    case "lighting":
      return <Sun className="w-3.5 h-3.5" />;
    case "depth":
      return <Layers className="w-3.5 h-3.5" />;
    case "color":
      return <Palette className="w-3.5 h-3.5" />;
  }
}

function resolveToolStatus(
  tool: ToolMeta,
  backend: string | undefined
): { label: string; tone: "ready" | "fallback" | "requires_pt" | "zero_dep" } {
  if (tool.runtime === "zero_dep") {
    return { label: "零依赖", tone: "zero_dep" };
  }
  if (tool.runtime === "pytorch_only") {
    return backend === "pytorch"
      ? { label: "已就绪", tone: "ready" }
      : { label: "需完整版", tone: "requires_pt" };
  }
  if (tool.runtime === "sam_optional") {
    return backend === "pytorch"
      ? { label: "SAM 可用", tone: "ready" }
      : { label: "可降级", tone: "fallback" };
  }
  return { label: "已就绪", tone: "ready" };
}

interface Props {
  onOpenTool: (id: ToolId, pastedFile?: File | null) => void;
  onOpenSettings: () => void;
  onOpenCommandPalette: () => void;
}

export const ToolboxHub: React.FC<Props> = ({
  onOpenTool,
  onOpenSettings,
  onOpenCommandPalette,
}) => {
  const { health, recentToolIds, pendingPasteFile, setPendingPasteFile } = useWorkbenchStore(
    useShallow((s) => ({
      health: s.health,
      recentToolIds: s.recentToolIds,
      pendingPasteFile: s.pendingPasteFile,
      setPendingPasteFile: s.setPendingPasteFile,
    }))
  );

  const [activeCategory, setActiveCategory] = useState<ToolCategoryId>("all");
  const [query, setQuery] = useState("");

  const backend = health?.inference_backend;
  const backendLabel =
    backend === "pytorch" ? "完整模式 (PyTorch)" : backend === "onnx" ? "轻量模式 (ONNX)" : "检测中";

  const visibleTools = useMemo(
    () => filterTools(query, activeCategory, recentToolIds),
    [query, activeCategory, recentToolIds]
  );

  const categoryCounts = useMemo(() => {
    const counts: Record<ToolCategoryId, number> = {
      all: TOOL_REGISTRY.length,
      recent: recentToolIds.length,
      cutout: 0,
      enhance: 0,
      lighting: 0,
      depth: 0,
      color: 0,
    };
    for (const t of TOOL_REGISTRY) {
      counts[t.category] += 1;
    }
    return counts;
  }, [recentToolIds.length]);

  const activeCategoryMeta = TOOL_CATEGORIES.find((c) => c.id === activeCategory);

  const handleOpenWithPaste = (id: AtomicToolId) => {
    const file = pendingPasteFile;
    setPendingPasteFile(null);
    onOpenTool(id, file);
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#0e0e10] text-zinc-100 overflow-hidden">
      {/* Top Bar */}
      <header className="h-12 shrink-0 px-4 bg-[#121214] border-b border-white/[0.07] flex items-center justify-between gap-4">
        <div className="flex items-center gap-2 shrink-0">
          <img
            src="/app-icon.png"
            alt="AniMelt"
            className="w-5 h-5 rounded-[5px] object-cover ring-1 ring-white/[0.12]"
          />
          <span className="text-[13.5px] font-semibold tracking-tight text-zinc-100">
            AniMelt
          </span>
          <span className="text-[11px] text-zinc-500 hidden sm:inline">暗房工具箱</span>
        </div>

        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="w-full max-w-md h-8 px-3 rounded-md bg-[#0e0e10] border border-white/[0.08] hover:border-white/[0.16] flex items-center justify-between gap-2 text-[12px] text-zinc-500 transition-colors"
        >
          <span className="inline-flex items-center gap-2 truncate">
            <Search className="w-3.5 h-3.5 shrink-0" />
            <span>搜索工具或功能...</span>
          </span>
          <kbd className="px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.08] text-[10px] text-zinc-400 shrink-0 font-sans">
            Ctrl K
          </kbd>
        </button>

        <div className="flex items-center gap-2 shrink-0">
          <span
            className="hidden md:inline-flex items-center gap-1.5 px-2.5 h-7 rounded-md bg-white/[0.03] border border-white/[0.07] text-[11px] text-zinc-400"
            title="当前推理引擎模式，可在设置中切换"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                health ? "bg-emerald-400" : "bg-amber-400"
              }`}
            />
            {backendLabel}
          </span>
          <button
            type="button"
            onClick={onOpenSettings}
            className="h-7 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.07] text-[11.5px] text-zinc-300 inline-flex items-center gap-1.5 transition-colors"
            title="打开模型与偏好设置"
          >
            <Settings className="w-3.5 h-3.5" />
            <span>设置</span>
          </button>
        </div>
      </header>

      {/* Main Layout */}
      <div className="flex-1 flex min-h-0">
        {/* Left Category Navigation */}
        <aside className="w-[200px] shrink-0 bg-[#121214] border-r border-white/[0.07] flex flex-col p-2.5">
          <nav className="flex-1 space-y-0.5 overflow-y-auto">
            {TOOL_CATEGORIES.map((cat) => {
              const active = activeCategory === cat.id;
              return (
                <button
                  key={cat.id}
                  type="button"
                  onClick={() => setActiveCategory(cat.id)}
                  className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-[12px] transition-colors ${
                    active
                      ? "bg-white/[0.09] text-zinc-100 font-medium"
                      : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
                  }`}
                >
                  <span className="inline-flex items-center gap-2 truncate">
                    {categoryIcon(cat.id)}
                    <span className="truncate">{cat.label}</span>
                  </span>
                  <span
                    className={`text-[10.5px] tabular-nums ${
                      active ? "text-zinc-300" : "text-zinc-600"
                    }`}
                  >
                    {categoryCounts[cat.id]}
                  </span>
                </button>
              );
            })}
          </nav>

          <div className="pt-2.5 mt-2 border-t border-white/[0.07]">
            <button
              type="button"
              onClick={() => onOpenTool("workbench")}
              className="w-full flex items-center gap-2.5 px-2.5 py-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-left transition-colors group"
            >
              <LayoutGrid className="w-4 h-4 text-zinc-200 shrink-0" />
              <div className="min-w-0 flex-1">
                <div className="text-[12px] font-medium text-zinc-100 truncate">
                  实景融合工作台
                </div>
                <div className="text-[10px] text-zinc-500 truncate">多工程完整版</div>
              </div>
              <ArrowRight className="w-3.5 h-3.5 text-zinc-500 group-hover:text-zinc-200 shrink-0" />
            </button>
          </div>
        </aside>

        {/* Right Tool Grid */}
        <section className="flex-1 min-w-0 overflow-y-auto px-6 py-5 bg-[#0c0c0e]">
          <div className="max-w-5xl mx-auto">
            {/* Clipboard Paste Router Banner */}
            {pendingPasteFile && (
              <div className="mb-4 px-3.5 py-2.5 rounded-lg bg-[#18181b] border border-white/[0.14] flex flex-wrap items-center justify-between gap-3">
                <div className="inline-flex items-center gap-2 text-[12px] text-zinc-200">
                  <ClipboardPaste className="w-4 h-4 text-zinc-300 shrink-0" />
                  <span>
                    已捕获剪贴板图片（{pendingPasteFile.name || "clipboard.png"}），选择要直接打开的工具：
                  </span>
                </div>
                <div className="flex items-center gap-1.5 flex-wrap">
                  <button
                    type="button"
                    onClick={() => handleOpenWithPaste("matting")}
                    className="h-7 px-2.5 rounded bg-zinc-100 text-zinc-950 text-[11.5px] font-medium hover:bg-white transition-colors"
                  >
                    AI 发丝抠图
                  </button>
                  <button
                    type="button"
                    onClick={() => handleOpenWithPaste("upscale")}
                    className="h-7 px-2.5 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.08] text-[11.5px] text-zinc-200 transition-colors"
                  >
                    二次元超分
                  </button>
                  <button
                    type="button"
                    onClick={() => handleOpenWithPaste("depth")}
                    className="h-7 px-2.5 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.08] text-[11.5px] text-zinc-200 transition-colors"
                  >
                    Depth 深度图
                  </button>
                  <button
                    type="button"
                    onClick={() => handleOpenWithPaste("film_grade")}
                    className="h-7 px-2.5 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.08] text-[11.5px] text-zinc-200 transition-colors"
                  >
                    胶片调色
                  </button>
                  <button
                    type="button"
                    onClick={() => setPendingPasteFile(null)}
                    className="p-1 rounded text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06]"
                    title="忽略此剪贴板图片"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}

            {/* Header Row */}
            <div className="flex flex-wrap items-end justify-between gap-3 mb-4">
              <div>
                <h1 className="text-[16px] font-semibold text-zinc-100 tracking-tight">
                  {activeCategoryMeta?.label || "全部工具"}
                </h1>
                <p className="text-[12px] text-zinc-400 mt-0.5">
                  免建工程即开即用 · 支持点击选图、分层 .psd 与 Ctrl+V 粘贴直接回流 Photoshop
                </p>
              </div>
              <div className="flex items-center gap-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="筛选当前列表..."
                    className="h-7 w-44 pl-8 pr-6 rounded-md bg-[#141416] border border-white/[0.08] focus:border-white/[0.2] text-[11.5px] text-zinc-200 placeholder:text-zinc-500 focus:outline-none"
                  />
                  {query && (
                    <button
                      type="button"
                      onClick={() => setQuery("")}
                      className="absolute right-1.5 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-200"
                      title="清除筛选"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
                <span className="text-[11px] text-zinc-500 tabular-nums shrink-0">
                  {visibleTools.length} 项
                </span>
              </div>
            </div>

            {/* Grid */}
            {visibleTools.length === 0 ? (
              <div className="py-16 px-4 rounded-lg border border-dashed border-white/[0.1] bg-[#121214]/60 text-center">
                <p className="text-[13px] text-zinc-300">
                  {activeCategory === "recent"
                    ? "还没有最近使用的工具记录"
                    : `未找到匹配「${query}」的工具`}
                </p>
                <p className="text-[11.5px] text-zinc-500 mt-1">
                  {activeCategory === "recent"
                    ? "从全部工具中打开任意一项，下次会出现在这里"
                    : "可以尝试清空筛选词或切换到全部工具"}
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setActiveCategory("all");
                    setQuery("");
                  }}
                  className="mt-4 h-8 px-4 rounded-md bg-zinc-100 text-zinc-950 text-[12px] font-medium hover:bg-white transition-colors"
                >
                  查看全部工具
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {visibleTools.map((tool) => {
                  const st = resolveToolStatus(tool, backend);
                  return (
                    <ToolCard
                      key={tool.id}
                      tool={tool}
                      statusLabel={st.label}
                      statusTone={st.tone}
                      onOpen={(id) => onOpenTool(id)}
                    />
                  );
                })}
              </div>
            )}

            {/* Full Workbench Featured Entry */}
            <div className="mt-5 p-4 rounded-lg bg-[#141416] border border-white/[0.08] flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-start gap-3 min-w-0">
                <div className="w-9 h-9 rounded-md bg-white/[0.05] border border-white/[0.08] flex items-center justify-center text-zinc-100 shrink-0">
                  <LayoutGrid className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-[13.5px] font-medium text-zinc-100">
                    实景融合完整工作台
                  </div>
                  <p className="text-[11.5px] text-zinc-400 mt-0.5">
                    需要多工程管理、底图 + 角色同屏透视融合、完整 4 步调色与分层 .psd 导出时使用
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => onOpenTool("workbench")}
                className="h-8 px-4 rounded-md bg-zinc-100 text-zinc-950 text-[12px] font-medium hover:bg-white inline-flex items-center gap-1.5 transition-colors shrink-0"
              >
                <span>进入工作台</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Status Bar */}
      <footer className="h-7 shrink-0 px-4 bg-[#121214] border-t border-white/[0.07] flex items-center justify-between text-[10.5px] text-zinc-500">
        <span>提示：按 Ctrl + K 快速搜工具 · 任意页面按 Ctrl + V 可直接粘贴剪贴板图片</span>
        <span>AniMelt v1.5.0 · {backendLabel}</span>
      </footer>
    </div>
  );
};
