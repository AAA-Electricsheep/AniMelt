import React, { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  RefreshCw,
  Save,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../api";
import { useWorkbenchStore } from "../store/useWorkbenchStore";
import type { AppConfig, ModelsStatusResponse } from "../types";
import { SegmentedControl } from "./ui/SegmentedControl";
import { ToggleSwitch } from "./ui/ToggleSwitch";
import { VlmProfileEditor } from "./VlmProfileEditor";

interface Props {
  open: boolean;
  onClose: () => void;
}

type SettingsTab = "models" | "general";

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
  const [loadingModels, setLoadingModels] = useState(false);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const refreshModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const st = await api.getModelsStatus();
      setModelsStatus(st);
    } catch (err) {
      notify("error", `读取模型状态失败: ${(err as Error).message}`);
    } finally {
      setLoadingModels(false);
    }
  }, [notify]);

  useEffect(() => {
    if (!open) return;
    setConfirmDeleteId(null);
    api
      .getConfig()
      .then(setCfg)
      .catch((err) => notify("error", `读取配置失败: ${err.message}`));
    void refreshModels();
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
      await api.updateConfig(cfg);
      const h = await api.health();
      setHealth(h);
      await refreshModels();
      notify("success", "配置已保存到 config.local.json");
      onClose();
    } catch (err) {
      notify("error", `保存失败: ${(err as Error).message}`);
    } finally {
      setSaving(false);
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

  const backendPref = cfg.inference_backend || "auto";
  const rt = modelsStatus?.runtime;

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
              <section className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-zinc-200 font-semibold">
                    <Cpu className="w-3.5 h-3.5 text-zinc-400" />
                    <span>推理引擎（双后端自适应）</span>
                  </div>
                  {rt && (
                    <span className="text-[10px] px-2 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] text-zinc-300">
                      当前生效：
                      {rt.effective_backend === "onnx"
                        ? "ONNX FP16"
                        : rt.effective_backend === "pytorch"
                        ? rt.cuda_available
                          ? "PyTorch CUDA"
                          : "PyTorch CPU"
                        : "未检测到引擎"}
                    </span>
                  )}
                </div>

                <SegmentedControl<"auto" | "onnx" | "pytorch">
                  value={backendPref}
                  onChange={(val) => setCfg({ ...cfg, inference_backend: val })}
                  options={[
                    { value: "auto", label: "自动优选" },
                    { value: "onnx", label: "ONNX FP16（轻量）" },
                    { value: "pytorch", label: "PyTorch（满血）" },
                  ]}
                />

                <p className="text-[11px] text-zinc-400 leading-relaxed">
                  {backendPref === "onnx"
                    ? "ONNX FP16 保留原版 BiRefNet 与 Depth Anything V2 精度，硬盘占用减半且支持 DirectML / CUDA 加速（需安装 requirements-lite.txt）。"
                    : backendPref === "pytorch"
                    ? "PyTorch 满血模式支持最高 2048px 抠图分辨率及 SAM / IC-Light 等高级扩展。"
                    : "自动模式：检测到 CUDA 时默认走 PyTorch 满血加速；轻量环境（未装 PyTorch）自动切换 ONNX FP16。"}
                </p>
              </section>

              <section className="space-y-2.5 pt-3 border-t border-white/[0.07]">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-zinc-200 font-semibold">
                    <HardDrive className="w-3.5 h-3.5 text-zinc-400" />
                    <span>按需模型与本地缓存</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-zinc-400">
                      已占用{" "}
                      <span className="text-zinc-100 font-medium">
                        {modelsStatus ? formatSize(modelsStatus.total_cache_mb) : "..."}
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={() => void refreshModels()}
                      disabled={loadingModels}
                      className="p-1 rounded hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-200 disabled:opacity-40 transition"
                      title="刷新本地模型缓存占用"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? "animate-spin" : ""}`} />
                    </button>
                  </div>
                </div>

                {!modelsStatus ? (
                  <div className="py-6 text-center text-zinc-500">正在扫描本地模型缓存...</div>
                ) : (
                  <div className="divide-y divide-white/[0.06] border border-white/[0.07] rounded-lg bg-[#141416]">
                    {modelsStatus.models.map((m) => {
                      const isBusy = busyModelId === m.id;
                      const isConfirming = confirmDeleteId === m.id;
                      return (
                        <div key={m.id} className="px-3 py-2.5 flex items-center justify-between gap-3">
                          <div className="min-w-0 flex-1 space-y-0.5">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-zinc-100 font-medium truncate">{m.name}</span>
                              <span className="text-[10px] px-1.5 py-0.2 rounded bg-white/[0.05] text-zinc-400">
                                {m.category === "core" ? "核心" : "可选"}
                              </span>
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
                                    disabled={isBusy}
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
                                  disabled={busyModelId !== null}
                                  className="px-2.5 py-1 rounded bg-white/[0.04] hover:bg-red-500/15 hover:text-red-300 border border-white/[0.08] text-zinc-300 disabled:opacity-40 flex items-center gap-1 transition"
                                  title="删除本地缓存以释放磁盘空间（后续可随时重新下载）"
                                >
                                  {isBusy ? (
                                    <Loader2 className="w-3 h-3 animate-spin" />
                                  ) : (
                                    <Trash2 className="w-3 h-3" />
                                  )}
                                  <span>清理</span>
                                </button>
                              )
                            ) : (
                              <button
                                type="button"
                                onClick={() => void handleDownloadModel(m.id, m.name)}
                                disabled={!m.supported || busyModelId !== null}
                                title={
                                  !m.supported
                                    ? m.unsupported_reason
                                    : `按需下载 ${m.name}（约 ${formatSize(m.est_size_mb)}）`
                                }
                                className="px-2.5 py-1 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.1] text-zinc-200 disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1 transition"
                              >
                                {isBusy ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : (
                                  <Download className="w-3 h-3" />
                                )}
                                <span>{isBusy ? "下载中..." : "下载"}</span>
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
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
