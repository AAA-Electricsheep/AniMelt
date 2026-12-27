import React, { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  RefreshCw,
  Save,
  Settings,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../api";
import { useWorkbenchStore } from "../store/useWorkbenchStore";
import type { AppConfig, ModelStatusItem, ModelsStatusResponse } from "../types";
import { SegmentedControl } from "./ui/SegmentedControl";
import { ToggleSwitch } from "./ui/ToggleSwitch";
import { VlmProfileEditor } from "./VlmProfileEditor";

interface Props {
  open: boolean;
  onClose: () => void;
}

type SettingsTab = "models" | "general";
type EngineView = "onnx" | "pytorch";

function formatSize(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
}

export const SettingsModal: React.FC<Props> = ({ open, onClose }) => {
  const { notify, setHealth } = useWorkbenchStore(
    useShallow((s) => ({ notify: s.notify, setHealth: s.setHealth }))
  );
  const [tab, setTab] = useState<SettingsTab>("models");
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [engineView, setEngineView] = useState<EngineView>("onnx");
  const [showOtherCache, setShowOtherCache] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [settingUp, setSettingUp] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const refreshModels = useCallback(
    async (syncView = false) => {
      setLoadingModels(true);
      try {
        const st = await api.getModelsStatus();
        setModelsStatus(st);
        if (syncView) {
          setEngineView(st.runtime.effective_backend === "onnx" ? "onnx" : "pytorch");
        }
      } catch (err) {
        notify("error", `读取模型状态失败: ${(err as Error).message}`);
      } finally {
        setLoadingModels(false);
      }
    },
    [notify]
  );

  useEffect(() => {
    if (!open) return;
    setConfirmDeleteId(null);
    setShowOtherCache(false);
    api
      .getConfig()
      .then((c) => {
        setCfg(c);
        if (c.inference_backend === "onnx" || c.inference_backend === "pytorch") {
          setEngineView(c.inference_backend);
        }
      })
      .catch((err) => notify("error", `读取配置失败: ${err.message}`));
    void refreshModels(true);
  }, [open, notify, refreshModels]);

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
      const nextCfg: AppConfig = { ...cfg, inference_backend: engineView };
      await api.updateConfig(nextCfg);
      setCfg(nextCfg);
      const h = await api.health();
      setHealth(h);
      await refreshModels(false);
      notify("success", "配置已保存到 config.local.json");
      onClose();
    } catch (err) {
      notify("error", `保存失败: ${(err as Error).message}`);
    } finally {
      setSaving(false);
    }
  };

  const handleOneClickSetup = async (mode: EngineView) => {
    setSettingUp(true);
    setConfirmDeleteId(null);
    try {
      const label = mode === "onnx" ? "ONNX 轻量版" : "PyTorch 满血版";
      notify("info", `正在一键配置 ${label}（安装缺失运行库并拉取核心模型），请稍候...`);
      const res = await api.setupBackendMode(mode);
      setCfg(res.config);
      setModelsStatus(res.status);
      setEngineView(mode);
      const h = await api.health();
      setHealth(h);
      notify("success", `${label}配置完成：${res.result.message}`);
    } catch (err) {
      notify("error", `一键配置失败: ${(err as Error).message}`);
    } finally {
      setSettingUp(false);
    }
  };

  const handleDownloadModel = async (modelId: string, name: string) => {
    setBusyModelId(modelId);
    setConfirmDeleteId(null);
    try {
      notify("info", `正在按需下载 ${name}，请稍候...`);
      const res = await api.downloadModel(modelId);
      setModelsStatus(res.status);
      notify("success", `${name} 已就绪（${formatSize(res.result.size_mb)}）`);
    } catch (err) {
      notify("error", `下载失败: ${(err as Error).message}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const handleDeleteModel = async (modelId: string, name: string) => {
    setBusyModelId(modelId);
    setConfirmDeleteId(null);
    try {
      const res = await api.deleteModel(modelId);
      setModelsStatus(res.status);
      notify("success", `已清理 ${name}，释放 ${formatSize(res.result.freed_mb)}`);
    } catch (err) {
      notify("error", `清理失败: ${(err as Error).message}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const rt = modelsStatus?.runtime;
  const allModels = modelsStatus?.models ?? [];
  const currentModels = allModels.filter((m) => m.backend === engineView);
  const coreModels = currentModels.filter((m) => m.category === "core");
  const optionalModels = currentModels.filter((m) => m.category === "optional");
  const otherCachedModels = allModels.filter((m) => m.backend !== engineView && m.downloaded);
  const otherCachedMb = otherCachedModels.reduce((acc, m) => acc + m.size_mb, 0);
  const currentCachedMb = currentModels.reduce((acc, m) => acc + m.size_mb, 0);

  const runtimeReady =
    engineView === "onnx" ? Boolean(rt?.onnx_available) : Boolean(rt?.torch_available);
  const coreAllDownloaded = coreModels.length > 0 && coreModels.every((m) => m.downloaded);
  const isActiveBackend = rt?.effective_backend === engineView;
  const isCurrentModeReady = runtimeReady && coreAllDownloaded && isActiveBackend;
  const anyBusy = settingUp || busyModelId !== null;

  const renderModelRow = (m: ModelStatusItem) => {
    const isBusy = busyModelId === m.id;
    const isConfirming = confirmDeleteId === m.id;
    return (
      <div key={m.id} className="px-3 py-2.5 flex items-center justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-zinc-100 font-medium truncate">{m.name}</span>
            {m.downloaded ? (
              <span className="inline-flex items-center gap-0.5 text-[10px] text-emerald-400">
                <CheckCircle2 className="w-3 h-3" />
                已缓存 {formatSize(m.size_mb)}
              </span>
            ) : (
              <span className="text-[10px] text-zinc-500">
                未下载 · 约 {formatSize(m.est_size_mb)}
              </span>
            )}
          </div>
          <p className="text-[11px] text-zinc-400 leading-snug">{m.description}</p>
          {!m.supported && m.unsupported_reason && (
            <p className="text-[10px] text-amber-400/90">{m.unsupported_reason}</p>
          )}
        </div>

        <div className="shrink-0 flex items-center gap-1.5">
          {m.downloaded ? (
            isConfirming ? (
              <>
                <button
                  type="button"
                  onClick={() => void handleDeleteModel(m.id, m.name)}
                  disabled={anyBusy}
                  className="px-2 py-1 rounded bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 text-red-300 text-[11px] transition"
                >
                  确认清理
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmDeleteId(null)}
                  className="px-2 py-1 rounded bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 text-[11px] transition"
                >
                  取消
                </button>
              </>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmDeleteId(m.id)}
                disabled={anyBusy}
                className="px-2.5 py-1 rounded bg-white/[0.04] hover:bg-red-500/15 hover:text-red-300 border border-white/[0.08] text-zinc-300 disabled:opacity-40 flex items-center gap-1 transition"
                title="删除本地缓存以释放磁盘空间（后续可随时重新下载）"
              >
                {isBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Trash2 className="w-3 h-3" />}
                <span>清理</span>
              </button>
            )
          ) : (
            <button
              type="button"
              onClick={() => void handleDownloadModel(m.id, m.name)}
              disabled={!m.supported || anyBusy}
              title={
                !m.supported
                  ? m.unsupported_reason
                  : `按需下载 ${m.name}（约 ${formatSize(m.est_size_mb)}）`
              }
              className="px-2.5 py-1 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.1] text-zinc-200 disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1 transition"
            >
              {isBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
              <span>{isBusy ? "下载中..." : "下载"}</span>
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-xl rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl overflow-hidden text-xs">
        <div className="px-4 py-3 border-b border-white/[0.07] bg-[#121214] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-zinc-300" />
            <h2 className="text-sm font-semibold text-zinc-100">工作台设置</h2>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-48">
              <SegmentedControl<SettingsTab>
                value={tab}
                onChange={setTab}
                options={[
                  { value: "models", label: "模型与存储" },
                  { value: "general", label: "接口与显存" },
                ]}
              />
            </div>
            <button
              type="button"
              onClick={onClose}
              className="p-1 rounded-lg hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-200 transition"
              title="关闭 (Esc)"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 space-y-4 max-h-[72vh] overflow-y-auto">
          {tab === "models" ? (
            <>
              <section className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-zinc-200 font-semibold">
                    <Cpu className="w-3.5 h-3.5 text-zinc-400" />
                    <span>选择推理方案</span>
                  </div>
                  <div className="flex items-center gap-2">
                    {rt && (
                      <span className="text-[10px] px-2 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] text-zinc-300">
                        当前生效：
                        {rt.effective_backend === "onnx"
                          ? "ONNX 轻量版"
                          : rt.effective_backend === "pytorch"
                          ? rt.cuda_available
                            ? "PyTorch CUDA"
                            : "PyTorch CPU"
                          : "未配置"}
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => void refreshModels(false)}
                      disabled={loadingModels}
                      className="p-1 rounded hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-200 disabled:opacity-40 transition"
                      title="刷新环境与模型缓存状态"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? "animate-spin" : ""}`} />
                    </button>
                  </div>
                </div>

                <SegmentedControl<EngineView>
                  value={engineView}
                  onChange={(val) => {
                    setEngineView(val);
                    setConfirmDeleteId(null);
                  }}
                  options={[
                    { value: "onnx", label: "ONNX FP16 轻量版（~265 MB）" },
                    { value: "pytorch", label: "PyTorch 满血版（含扩展）" },
                  ]}
                />

                {/* Active mode summary & one-click setup bar */}
                <div className="px-3 py-2.5 rounded-lg bg-[#141416] border border-white/[0.08] flex items-center justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={`w-2 h-2 rounded-full ${
                          runtimeReady ? "bg-emerald-400" : "bg-amber-400"
                        }`}
                      />
                      <span className="text-zinc-100 font-medium">
                        {engineView === "onnx"
                          ? runtimeReady
                            ? `ONNX Runtime 已就绪（${
                                rt?.onnx_providers?.find((p) => p !== "CPUExecutionProvider") || "CPU"
                              }）`
                            : "尚未安装 onnxruntime-directml 运行库"
                          : runtimeReady
                          ? `PyTorch 已就绪（${rt?.cuda_available ? "CUDA GPU" : "CPU"}）`
                          : "尚未安装 PyTorch 运行环境"}
                      </span>
                      <span className="text-[10px] text-zinc-500">
                        本方案缓存 {formatSize(currentCachedMb)}
                      </span>
                    </div>
                    <p className="text-[11px] text-zinc-400">
                      {engineView === "onnx"
                        ? "保留原版 BiRefNet 与 Depth Anything V2 精度，硬盘占用减半，支持 DirectML / CUDA 加速。"
                        : "支持最高 2048px 抠图分辨率，以及 SAM 点选遮挡、IC-Light AI 环境光场等重型扩展。"}
                    </p>
                  </div>

                  <div className="shrink-0">
                    {isCurrentModeReady ? (
                      <span className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 text-[11px] font-medium">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        已就绪并生效
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleOneClickSetup(engineView)}
                        disabled={anyBusy || (engineView === "pytorch" && !runtimeReady)}
                        title={
                          engineView === "pytorch" && !runtimeReady
                            ? "请先按 README 安装 PyTorch CUDA 环境"
                            : engineView === "onnx"
                            ? "自动安装 onnxruntime-directml、下载核心 FP16 模型并切换为轻量版"
                            : "自动补齐核心 PyTorch 模型并切换为满血版"
                        }
                        className="px-3 py-1.5 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 disabled:cursor-not-allowed text-zinc-950 font-medium flex items-center gap-1.5 transition"
                      >
                        {settingUp ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="w-3.5 h-3.5" />
                        )}
                        <span>
                          {settingUp
                            ? "配置中..."
                            : runtimeReady && coreAllDownloaded
                            ? "切换为此方案"
                            : engineView === "onnx"
                            ? "一键配置轻量版"
                            : "一键配置满血核心"}
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              </section>

              {!modelsStatus ? (
                <div className="py-6 text-center text-zinc-500">正在扫描本地模型缓存...</div>
              ) : (
                <section className="space-y-3">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="font-medium text-zinc-300">
                        {engineView === "onnx" ? "轻量版核心模型（仅 2 项）" : "满血版核心模型"}
                      </span>
                      <span>约 {engineView === "onnx" ? "265 MB" : "520 MB"}</span>
                    </div>
                    <div className="divide-y divide-white/[0.06] border border-white/[0.07] rounded-lg bg-[#141416]">
                      {coreModels.map(renderModelRow)}
                    </div>
                  </div>

                  {optionalModels.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] text-zinc-400">
                        <span className="font-medium text-zinc-300">可选高级扩展（按需下载）</span>
                        <span>未下载不占空间</span>
                      </div>
                      <div className="divide-y divide-white/[0.06] border border-white/[0.07] rounded-lg bg-[#141416]">
                        {optionalModels.map(renderModelRow)}
                      </div>
                    </div>
                  )}

                  {otherCachedModels.length > 0 && (
                    <div className="pt-2 border-t border-white/[0.07] space-y-2">
                      <button
                        type="button"
                        onClick={() => setShowOtherCache((v) => !v)}
                        className="w-full flex items-center justify-between text-[11px] text-zinc-400 hover:text-zinc-200 transition"
                      >
                        <span className="inline-flex items-center gap-1.5">
                          {showOtherCache ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5" />
                          )}
                          <HardDrive className="w-3.5 h-3.5" />
                          <span>
                            另一方案残留缓存（{otherCachedModels.length} 项 ·{" "}
                            {formatSize(otherCachedMb)}）
                          </span>
                        </span>
                        <span className="text-[10px] text-zinc-500">
                          {showOtherCache ? "收起" : "展开清理"}
                        </span>
                      </button>
                      {showOtherCache && (
                        <div className="divide-y divide-white/[0.06] border border-white/[0.07] rounded-lg bg-[#141416]">
                          {otherCachedModels.map(renderModelRow)}
                        </div>
                      )}
                    </div>
                  )}
                </section>
              )}
            </>
          ) : (
            <>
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
                    label="显存互斥保护（抠图/生图后自动释放显存）"
                  />
                </div>
              </section>
            </>
          )}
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
            disabled={saving || settingUp}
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
