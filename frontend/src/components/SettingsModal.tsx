import React, { useEffect, useState } from "react";
import { Save, Settings, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../api";
import { useWorkbenchStore } from "../store/useWorkbenchStore";
import type { AppConfig } from "../types";
import { ToggleSwitch } from "./ui/ToggleSwitch";
import { VlmProfileEditor } from "./VlmProfileEditor";

interface Props {
  open: boolean;
  onClose: () => void;
}

export const SettingsModal: React.FC<Props> = ({ open, onClose }) => {
  const { notify, setHealth } = useWorkbenchStore(
    useShallow((s) => ({ notify: s.notify, setHealth: s.setHealth }))
  );
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    api
      .getConfig()
      .then(setCfg)
      .catch((err) => notify("error", `读取配置失败: ${err.message}`));
  }, [open, notify]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open || !cfg) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      await api.updateConfig(cfg);
      const h = await api.health();
      setHealth(h);
      notify("success", "配置已保存到 config.local.json");
      onClose();
    } catch (err) {
      notify("error", `保存失败: ${(err as Error).message}`);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-lg rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl overflow-hidden text-xs">
        <div className="px-4 py-3 border-b border-white/[0.07] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-zinc-300" />
            <h2 className="text-sm font-semibold text-zinc-100">工作台与 AI 接口配置</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-lg hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-200 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 max-h-[75vh] overflow-y-auto">
          <section className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-zinc-200 font-semibold">VLM 多模态视觉分析（OpenAI 兼容接口）</h3>
              <span className="text-[10px] text-zinc-500">各预设独立保存 Key</span>
            </div>
            <VlmProfileEditor cfg={cfg} onChange={setCfg} />
          </section>

          <section className="space-y-2.5 pt-3 border-t border-white/[0.07]">
            <h3 className="text-zinc-200 font-semibold">本地 ComfyUI 与显存策略</h3>
            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label className="text-[11px] text-zinc-400">ComfyUI API 地址</label>
                <input
                  type="text"
                  value={cfg.comfyui_url}
                  onChange={(e) => setCfg({ ...cfg, comfyui_url: e.target.value })}
                  className="w-full bg-[#0e0e10] border border-white/[0.1] focus:border-zinc-400 rounded-md px-2.5 py-1.5 text-zinc-100 focus:outline-none transition"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-zinc-400">ComfyUI 根目录</label>
                <input
                  type="text"
                  value={cfg.comfyui_dir}
                  onChange={(e) => setCfg({ ...cfg, comfyui_dir: e.target.value })}
                  className="w-full bg-[#0e0e10] border border-white/[0.1] focus:border-zinc-400 rounded-md px-2.5 py-1.5 text-zinc-100 focus:outline-none transition"
                />
              </div>
            </div>

            <div className="pt-1">
              <ToggleSwitch
                checked={cfg.auto_unload_vram}
                onChange={(checked) => setCfg({ ...cfg, auto_unload_vram: checked })}
                label="12GB 显存互斥保护（抠图/生图后自动释放显存）"
              />
            </div>
          </section>
        </div>

        <div className="px-4 py-3 border-t border-white/[0.07] bg-[#121214] flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded-md bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 transition"
          >
            取消
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={saving}
            className="px-4 py-1.5 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 text-zinc-950 font-medium flex items-center gap-1.5 transition"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? "保存中..." : "保存配置"}
          </button>
        </div>
      </div>
    </div>
  );
};
