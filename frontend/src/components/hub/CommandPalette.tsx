import React, { useEffect, useMemo, useRef, useState } from "react";
import { CornerDownLeft, LayoutGrid, Search, X } from "lucide-react";
import { filterTools } from "../../tools/registry";
import type { ToolId } from "../../tools/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { ToolIcon } from "./ToolCard";

interface Props {
  open: boolean;
  onClose: () => void;
  onSelectTool: (id: ToolId) => void;
}

export const CommandPalette: React.FC<Props> = ({ open, onClose, onSelectTool }) => {
  const recentToolIds = useWorkbenchStore((s) => s.recentToolIds);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const items = useMemo(() => {
    const matched = filterTools(query, "all", recentToolIds).map((t) => ({
      id: t.id as ToolId,
      title: t.title,
      desc: t.shortDesc,
      badge: t.badges[0] || "",
      isWorkbench: false,
    }));
    const q = query.trim().toLowerCase();
    const showWorkbench =
      !q ||
      "实景融合完整工作台".includes(q) ||
      "workbench".includes(q) ||
      "多工程".includes(q) ||
      "工作台".includes(q);
    if (showWorkbench) {
      matched.push({
        id: "workbench",
        title: "实景融合完整工作台",
        desc: "多工程管理 · 底图/角色/打光/调色/分层 PSD 全流程",
        badge: "综合",
        isWorkbench: true,
      });
    }
    return matched;
  }, [query, recentToolIds]);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setActiveIndex(0);
      return;
    }
    const timer = window.setTimeout(() => inputRef.current?.focus(), 10);
    return () => window.clearTimeout(timer);
  }, [open]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIndex((prev) => (items.length ? (prev + 1) % items.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIndex((prev) => (items.length ? (prev - 1 + items.length) % items.length : 0));
      } else if (e.key === "Enter" && items[activeIndex]) {
        e.preventDefault();
        onSelectTool(items[activeIndex].id);
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, items, activeIndex, onClose, onSelectTool]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[14vh] bg-black/60 backdrop-blur-[2px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-lg mx-4 rounded-xl bg-[#18181b] border border-white/[0.12] shadow-2xl overflow-hidden">
        <div className="flex items-center gap-2.5 px-3.5 py-3 border-b border-white/[0.08]">
          <Search className="w-4 h-4 text-zinc-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索工具名称或用途（如：抠图、魔棒、超分、深度、胶片）..."
            className="flex-1 bg-transparent text-[13px] text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
          />
          {query ? (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="p-1 rounded text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06]"
              title="清空搜索"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          ) : (
            <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-[10px] text-zinc-500 border border-white/[0.08]">
              ESC
            </span>
          )}
        </div>

        <div className="max-h-[340px] overflow-y-auto p-1.5">
          {items.length === 0 ? (
            <div className="py-10 text-center">
              <p className="text-[12.5px] text-zinc-400">未找到匹配「{query}」的工具</p>
              <button
                type="button"
                onClick={() => setQuery("")}
                className="mt-2 text-[11.5px] text-zinc-300 underline underline-offset-4 hover:text-white"
              >
                清空关键词查看全部工具
              </button>
            </div>
          ) : (
            items.map((item, idx) => {
              const active = idx === activeIndex;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => {
                    onSelectTool(item.id);
                    onClose();
                  }}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-left transition-colors ${
                    active ? "bg-white/[0.08] text-zinc-100" : "text-zinc-300 hover:bg-white/[0.04]"
                  }`}
                >
                  <div className="w-7 h-7 rounded-md bg-white/[0.04] border border-white/[0.07] flex items-center justify-center shrink-0">
                    {item.isWorkbench ? (
                      <LayoutGrid className="w-3.5 h-3.5 text-zinc-200" />
                    ) : (
                      <ToolIcon toolId={item.id as Exclude<ToolId, "workbench">} className="w-3.5 h-3.5 text-zinc-200" />
                    )}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="text-[12.5px] font-medium truncate">{item.title}</div>
                    <div className="text-[11px] text-zinc-500 truncate">{item.desc}</div>
                  </div>
                  {item.badge && (
                    <span className="px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.06] text-[10px] text-zinc-400 shrink-0">
                      {item.badge}
                    </span>
                  )}
                  {active && <CornerDownLeft className="w-3.5 h-3.5 text-zinc-400 shrink-0" />}
                </button>
              );
            })
          )}
        </div>

        <div className="px-3.5 py-2 border-t border-white/[0.06] bg-[#141416] flex items-center justify-between text-[10.5px] text-zinc-500">
          <span>↑ ↓ 选择 · Enter 打开 · ESC 关闭</span>
          <span>全局快捷键 Ctrl + K</span>
        </div>
      </div>
    </div>
  );
};
