import React, { useEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, Eye, EyeOff, Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import { api } from "../api";
import type { AppConfig, VlmModelItem, VlmProfile } from "../types";

interface Props {
  cfg: AppConfig;
  onChange: (next: AppConfig) => void;
  compact?: boolean;
}

const FALLBACK_PROFILES: VlmProfile[] = [
  {
    id: "zhipu",
    name: "智谱 GLM",
    api_base: "https://open.bigmodel.cn/api/paas/v4",
    api_key: "",
    model: "glm-4.6v-flash",
    builtin: true,
  },
  {
    id: "openai",
    name: "OpenAI",
    api_base: "https://api.openai.com/v1",
    api_key: "",
    model: "gpt-4o-mini",
    builtin: true,
  },
  {
    id: "deepseek",
    name: "DeepSeek",
    api_base: "https://api.deepseek.com/v1",
    api_key: "",
    model: "deepseek-chat",
    builtin: true,
  },
  {
    id: "qwen",
    name: "通义千问",
    api_base: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key: "",
    model: "qwen-vl-max",
    builtin: true,
  },
  {
    id: "gemini",
    name: "Gemini",
    api_base: "https://generativelanguage.googleapis.com/v1beta/openai",
    api_key: "",
    model: "gemini-2.5-flash",
    builtin: true,
  },
  {
    id: "openrouter",
    name: "OpenRouter",
    api_base: "https://openrouter.ai/api/v1",
    api_key: "",
    model: "google/gemini-2.5-flash",
    builtin: true,
  },
  {
    id: "ollama",
    name: "本地 Ollama",
    api_base: "http://127.0.0.1:11434/v1",
    api_key: "ollama",
    model: "qwen2.5vl:7b",
    builtin: true,
  },
];

export function getActiveVlmProfile(cfg: AppConfig | null): VlmProfile | null {
  if (!cfg) return null;
  const profiles =
    cfg.vlm_profiles && cfg.vlm_profiles.length > 0 ? cfg.vlm_profiles : FALLBACK_PROFILES;
  return profiles.find((p) => p.id === cfg.vlm_active_profile_id) || profiles[0] || null;
}

export const VlmProfileEditor: React.FC<Props> = ({ cfg, onChange, compact = false }) => {
  const [showKey, setShowKey] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [modelsByProfile, setModelsByProfile] = useState<Record<string, VlmModelItem[]>>({});
  const [fetchingModels, setFetchingModels] = useState(false);
  const [fetchStatus, setFetchStatus] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [modelSearch, setModelSearch] = useState("");
  const [visionOnly, setVisionOnly] = useState(false);

  const dropdownRef = useRef<HTMLDivElement>(null);

  const profiles =
    cfg.vlm_profiles && cfg.vlm_profiles.length > 0 ? cfg.vlm_profiles : FALLBACK_PROFILES;
  const active = profiles.find((p) => p.id === cfg.vlm_active_profile_id) || profiles[0];
  const fetchedModels = modelsByProfile[active.id] || [];
  const visionCount = useMemo(
    () => fetchedModels.filter((m) => m.is_vision).length,
    [fetchedModels]
  );

  useEffect(() => {
    if (!dropdownOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [dropdownOpen]);

  const filteredModels = useMemo(() => {
    const tokens = modelSearch.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return fetchedModels.filter((m) => {
      if (visionOnly && !m.is_vision) return false;
      if (tokens.length === 0) return true;
      const hay = `${m.id} ${m.owned_by || ""}`.toLowerCase();
      return tokens.every((tk) => hay.includes(tk));
    });
  }, [fetchedModels, modelSearch, visionOnly]);

  const syncWithProfiles = (nextProfiles: VlmProfile[], nextActiveId: string) => {
    const nextActive = nextProfiles.find((p) => p.id === nextActiveId) || nextProfiles[0];
    onChange({
      ...cfg,
      vlm_profiles: nextProfiles,
      vlm_active_profile_id: nextActive.id,
      vlm_api_base: nextActive.api_base,
      vlm_api_key: nextActive.api_key,
      vlm_model: nextActive.model,
    });
  };

  const handleSelectProfile = (id: string) => {
    setConfirmDeleteId(null);
    setShowKey(false);
    setDropdownOpen(false);
    setModelSearch("");
    setVisionOnly(false);
    setFetchStatus(null);
    syncWithProfiles(profiles, id);
  };

  const handlePatchActive = (patch: Partial<VlmProfile>) => {
    const nextProfiles = profiles.map((p) => (p.id === active.id ? { ...p, ...patch } : p));
    syncWithProfiles(nextProfiles, active.id);
  };

  const handleFetchModels = async () => {
    if (!active.api_base.trim() || fetchingModels) return;
    setFetchingModels(true);
    setFetchStatus(null);
    try {
      const res = await api.fetchVlmModels(active.api_base, active.api_key);
      setModelsByProfile((prev) => ({ ...prev, [active.id]: res.models }));
      setModelSearch("");
      setVisionOnly(false);
      setDropdownOpen(true);

      const exists = res.models.some((m) => m.id === active.model.trim());
      if ((!active.model.trim() || !exists) && res.recommended) {
        handlePatchActive({ model: res.recommended });
        setFetchStatus({
          kind: "ok",
          text: `已获取 ${res.total} 个模型${res.vision_count > 0 ? `（${res.vision_count} 个视觉）` : ""}，已匹配 ${res.recommended}`,
        });
      } else {
        setFetchStatus({
          kind: "ok",
          text: `已获取 ${res.total} 个模型${res.vision_count > 0 ? `（${res.vision_count} 个视觉）` : ""}`,
        });
      }
    } catch (err) {
      let msg = (err as Error).message || "拉取失败";
      try {
        const parsed = JSON.parse(msg);
        if (parsed?.detail) msg = String(parsed.detail);
      } catch {
        // keep plain text
      }
      setFetchStatus({ kind: "err", text: msg });
    } finally {
      setFetchingModels(false);
    }
  };

  const handleAddCustom = () => {
    const customCount = profiles.filter((p) => !p.builtin).length + 1;
    const newId = `custom_${Date.now().toString(36)}`;
    const created: VlmProfile = {
      id: newId,
      name: `自定义 ${customCount}`,
      api_base: "https://api.openai.com/v1",
      api_key: "",
      model: "",
      builtin: false,
    };
    setConfirmDeleteId(null);
    setShowKey(false);
    setDropdownOpen(false);
    setFetchStatus(null);
    syncWithProfiles([...profiles, created], newId);
  };

  const handleDeleteCustom = (id: string) => {
    const nextProfiles = profiles.filter((p) => p.id !== id);
    if (nextProfiles.length === 0) return;
    setConfirmDeleteId(null);
    setDropdownOpen(false);
    const nextActiveId = active.id === id ? nextProfiles[0].id : active.id;
    syncWithProfiles(nextProfiles, nextActiveId);
  };

  const inputCls = compact
    ? "w-full h-7 bg-[#141416] border border-white/[0.09] focus:border-zinc-400 rounded px-2 text-[11px] text-zinc-200 font-mono focus:outline-none transition"
    : "w-full h-8 bg-[#0e0e10] border border-white/[0.1] focus:border-zinc-400 rounded-md px-2.5 text-xs text-zinc-100 font-mono focus:outline-none transition";

  const labelCls = compact ? "block text-[10px] text-zinc-400" : "block text-[11px] text-zinc-400";

  return (
    <div className={compact ? "space-y-2" : "space-y-2.5"}>
      {/* Profile preset slots (each stores its own Base URL, API Key & Model independently) */}
      <div className="flex items-center gap-1 flex-wrap">
        {profiles.map((p) => {
          const isCur = p.id === active.id;
          const configured = Boolean(p.api_key.trim());
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => handleSelectProfile(p.id)}
              className={`h-6 px-2 rounded text-[10.5px] border flex items-center gap-1.5 transition ${
                isCur
                  ? "bg-white/[0.14] border-white/[0.24] text-zinc-100 font-medium"
                  : "bg-white/[0.03] hover:bg-white/[0.07] border-white/[0.08] text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  configured ? "bg-emerald-400" : "bg-zinc-600"
                }`}
              />
              <span className="truncate max-w-[92px]">{p.name}</span>
            </button>
          );
        })}

        <button
          type="button"
          onClick={handleAddCustom}
          className="h-6 px-2 rounded text-[10.5px] border border-dashed border-white/[0.16] hover:border-white/[0.3] bg-transparent hover:bg-white/[0.04] text-zinc-400 hover:text-zinc-200 flex items-center gap-1 transition"
        >
          <Plus className="w-3 h-3" />
          <span>自定义</span>
        </button>
      </div>

      {/* Custom profile rename + inline delete */}
      {!active.builtin && (
        <div className="flex items-end gap-1.5">
          <div className="flex-1 space-y-1">
            <label className={labelCls}>预设名称</label>
            <input
              type="text"
              value={active.name}
              onChange={(e) => handlePatchActive({ name: e.target.value })}
              placeholder="如：硅基流动 / 中转站"
              className={inputCls.replace("font-mono ", "")}
            />
          </div>
          {confirmDeleteId === active.id ? (
            <button
              type="button"
              onClick={() => handleDeleteCustom(active.id)}
              className="h-7 px-2.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-[10.5px] font-medium shrink-0 transition"
            >
              确认删除
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmDeleteId(active.id)}
              className="h-7 px-2 rounded bg-white/[0.04] hover:bg-rose-500/20 border border-white/[0.08] text-zinc-400 hover:text-rose-200 flex items-center gap-1 text-[10.5px] shrink-0 transition"
            >
              <Trash2 className="w-3 h-3" />
              删除
            </button>
          )}
        </div>
      )}

      <div className="space-y-1">
        <label className={labelCls}>API Base URL</label>
        <input
          type="text"
          value={active.api_base}
          onChange={(e) => handlePatchActive({ api_base: e.target.value })}
          placeholder="https://api.openai.com/v1"
          className={inputCls}
        />
      </div>

      <div className={compact ? "space-y-2" : "grid grid-cols-2 gap-2.5"}>
        <div className="space-y-1">
          <label className={labelCls}>API Key（独立保存于当前预设）</label>
          <div className="relative">
            <input
              type={showKey ? "text" : "password"}
              value={active.api_key}
              onChange={(e) => handlePatchActive({ api_key: e.target.value })}
              placeholder={active.id === "ollama" ? "ollama" : "sk-..."}
              className={`${inputCls} pr-7`}
            />
            <button
              type="button"
              onClick={() => setShowKey((v) => !v)}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 p-0.5 text-zinc-500 hover:text-zinc-200 transition"
              aria-label={showKey ? "隐藏 API Key" : "显示 API Key"}
            >
              {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>

        {/* Searchable Model Picker + One-Click Auto Fetch */}
        <div className="space-y-1" ref={dropdownRef}>
          <div className="flex items-center justify-between gap-1">
            <label className={labelCls}>模型名称</label>
            <button
              type="button"
              onClick={handleFetchModels}
              disabled={!active.api_base.trim() || fetchingModels}
              className="text-[10px] text-zinc-300 hover:text-white disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1 transition"
            >
              <RefreshCw className={`w-2.5 h-2.5 ${fetchingModels ? "animate-spin" : ""}`} />
              <span>{fetchingModels ? "获取中..." : "获取模型"}</span>
            </button>
          </div>

          <div className="relative">
            <input
              type="text"
              value={active.model}
              onFocus={() => {
                if (fetchedModels.length > 0) setDropdownOpen(true);
              }}
              onChange={(e) => handlePatchActive({ model: e.target.value })}
              placeholder="点击「获取模型」自动拉取匹配"
              className={`${inputCls} ${fetchedModels.length > 0 ? "pr-7" : ""}`}
            />
            {fetchedModels.length > 0 && (
              <button
                type="button"
                onClick={() => setDropdownOpen((v) => !v)}
                className="absolute right-1.5 top-1/2 -translate-y-1/2 p-0.5 text-zinc-400 hover:text-zinc-100 transition"
                aria-label="展开模型列表"
              >
                <ChevronDown
                  className={`w-3.5 h-3.5 transition-transform ${dropdownOpen ? "rotate-180" : ""}`}
                />
              </button>
            )}

            {dropdownOpen && fetchedModels.length > 0 && (
              <div className="absolute left-0 right-0 mt-1 z-40 rounded-md bg-[#18181b] border border-white/[0.12] shadow-2xl overflow-hidden">
                <div className="p-1.5 border-b border-white/[0.07] flex items-center gap-1.5">
                  <div className="relative flex-1 min-w-0">
                    <Search className="w-3 h-3 text-zinc-500 absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={modelSearch}
                      onChange={(e) => setModelSearch(e.target.value)}
                      placeholder="搜索匹配模型..."
                      className="w-full h-6 pl-6 pr-2 rounded bg-[#0e0e10] border border-white/[0.08] focus:border-zinc-400 text-[10.5px] text-zinc-200 placeholder:text-zinc-500 focus:outline-none"
                    />
                  </div>
                  {visionCount > 0 && (
                    <button
                      type="button"
                      onClick={() => setVisionOnly((v) => !v)}
                      className={`h-6 px-1.5 rounded text-[10px] border shrink-0 transition ${
                        visionOnly
                          ? "bg-white/[0.15] border-white/[0.25] text-zinc-100 font-medium"
                          : "bg-white/[0.03] border-white/[0.08] text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      仅视觉 ({visionCount})
                    </button>
                  )}
                </div>

                <div className="max-h-44 overflow-y-auto py-1">
                  {filteredModels.length === 0 ? (
                    <p className="px-2.5 py-2 text-[10.5px] text-zinc-500 text-center">
                      无匹配模型，可直接在上方手动输入
                    </p>
                  ) : (
                    filteredModels.map((m) => {
                      const selected = m.id === active.model.trim();
                      return (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => {
                            handlePatchActive({ model: m.id });
                            setDropdownOpen(false);
                          }}
                          className={`w-full px-2.5 py-1.5 text-left text-[11px] flex items-center justify-between gap-2 transition ${
                            selected
                              ? "bg-white/[0.1] text-white font-medium"
                              : "text-zinc-300 hover:bg-white/[0.05]"
                          }`}
                        >
                          <span className="truncate font-mono">{m.id}</span>
                          <span className="flex items-center gap-1 shrink-0">
                            {m.is_vision && (
                              <span className="px-1 py-0.5 rounded bg-white/[0.08] text-[9.5px] text-zinc-300 leading-none">
                                视觉
                              </span>
                            )}
                            {selected && <Check className="w-3 h-3 text-zinc-200" />}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {fetchStatus && (
        <p
          className={`text-[10px] leading-snug ${
            fetchStatus.kind === "err" ? "text-rose-300" : "text-zinc-400"
          }`}
        >
          {fetchStatus.text}
        </p>
      )}
    </div>
  );
};
