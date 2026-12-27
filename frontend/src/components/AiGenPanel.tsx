import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  FolderOpen,
  KeyRound,
  Play,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../api";
import { useWorkbenchStore } from "../store/useWorkbenchStore";
import { VlmProfileEditor, getActiveVlmProfile } from "./VlmProfileEditor";
import type {
  AppConfig,
  CameraPitchOption,
  ComfyRecentItem,
  GenerationJobStatus,
  GenerationParams,
  PosePresetItem,
  ProjectState,
  WorkflowTemplateItem,
} from "../types";

interface Props {
  onPersistPatch: (patch: Partial<ProjectState>) => void;
  onOpenSettings: () => void;
}

type PromptTab = "main" | "face" | "hand" | "neg";
type ResolvedPitchLevel = "high" | "slight_high" | "eye_level" | "low";

const CAMERA_PITCH_LABELS: Record<ResolvedPitchLevel, string> = {
  high: "俯拍",
  slight_high: "微俯",
  eye_level: "平视",
  low: "仰拍",
};

const CAMERA_ANGLE_TAGS_CLIENT: Record<ResolvedPitchLevel, { pos: string[]; neg: string[] }> = {
  high: {
    pos: ["from above", "high angle", "looking up at viewer", "slight foreshortening"],
    neg: ["from below", "low angle", "worm's-eye view"],
  },
  slight_high: {
    pos: ["slight high angle", "from slightly above", "looking up at viewer"],
    neg: ["from below", "low angle", "top-down"],
  },
  eye_level: {
    pos: ["eye-level", "straight-on"],
    neg: ["(high angle, from above, top-down:1.15)", "from below", "low angle"],
  },
  low: {
    pos: ["from below", "low angle", "looking down at viewer"],
    neg: ["from above", "high angle", "top-down"],
  },
};

const CONFLICTING_CAMERA_TAG_RE =
  /\b(from\s+(?:slightly\s+)?above|from\s+below|(?:slight\s+)?high[\s-]angle(?:\s+view)?|(?:slight\s+)?low[\s-]angle(?:\s+view)?|top[\s-]down(?:\s+view)?|bird'?s[\s-]eye(?:\s+view)?|worm'?s[\s-]eye(?:\s+view)?|straight[\s-]on(?:\s+view)?|eye[\s-]level(?:\s+view)?|looking\s+up\s+at\s+viewer|looking\s+down\s+at\s+viewer|slight\s+foreshortening|camera\s+at\s+waist\s+height|flat\s+perspective)\b/i;

function dedupeTagList(tags: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of tags) {
    const clean = raw.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(clean);
    }
  }
  return out;
}

function splitPromptRespectingParens(prompt: string): string[] {
  const out: string[] = [];
  let cur = "";
  let depth = 0;
  for (const ch of prompt) {
    if (ch === "(") depth += 1;
    else if (ch === ")" && depth > 0) depth -= 1;
    if (ch === "," && depth === 0) {
      if (cur.trim()) out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function applyCameraPitchToPrompts(
  positive: string,
  negative: string,
  level: ResolvedPitchLevel
): { positive_prompt: string; negative_prompt: string } {
  const cfg = CAMERA_ANGLE_TAGS_CLIENT[level];

  const posParts = splitPromptRespectingParens(positive).filter(
    (t) => !CONFLICTING_CAMERA_TAG_RE.test(t)
  );
  // Insert camera tags right after triggers + 1girl/solo so attention weight matches backend
  let insertIdx = 0;
  while (insertIdx < posParts.length) {
    const low = posParts[insertIdx].toLowerCase();
    if (low.startsWith("@") || low === "1girl" || low === "1boy" || low === "solo") {
      insertIdx += 1;
    } else {
      break;
    }
  }
  const nextPos = dedupeTagList([
    ...posParts.slice(0, insertIdx),
    ...cfg.pos,
    ...posParts.slice(insertIdx),
  ]).join(", ");

  const negParts = splitPromptRespectingParens(negative).filter(
    (t) => !CONFLICTING_CAMERA_TAG_RE.test(t)
  );
  const nextNeg = dedupeTagList([...cfg.neg, ...negParts]).join(", ");

  return { positive_prompt: nextPos, negative_prompt: nextNeg };
}

const POSE_INIT_STORAGE_KEY = "animelt_pose_auto_inited_v1";

function hasAutoInitedPose(key: string): boolean {
  try {
    const raw = window.localStorage.getItem(POSE_INIT_STORAGE_KEY);
    if (!raw) return false;
    const arr = JSON.parse(raw);
    return Array.isArray(arr) && arr.includes(key);
  } catch {
    return false;
  }
}

function markAutoInitedPose(key: string): void {
  try {
    const raw = window.localStorage.getItem(POSE_INIT_STORAGE_KEY);
    const arr: string[] = raw ? JSON.parse(raw) : [];
    const next = Array.isArray(arr) ? arr.filter((k) => k !== key) : [];
    next.push(key);
    window.localStorage.setItem(POSE_INIT_STORAGE_KEY, JSON.stringify(next.slice(-100)));
  } catch {
    // ignore storage errors
  }
}

const SectionHeader: React.FC<{
  title: string;
  subtitle: string;
  action?: React.ReactNode;
}> = ({ title, subtitle, action }) => (
  <div className="space-y-0.5">
    <div className="flex items-center justify-between gap-2">
      <h4 className="text-[12px] font-medium text-zinc-100">{title}</h4>
      {action && <div className="shrink-0">{action}</div>}
    </div>
    <p className="text-[11px] text-zinc-400 leading-snug">{subtitle}</p>
  </div>
);

export const AiGenPanel: React.FC<Props> = ({ onPersistPatch }) => {
  const { project, comfyConnected, setHealth, setProject, setStep, setBusy, notify } =
    useWorkbenchStore(
      useShallow((s) => ({
        project: s.project,
        comfyConnected: Boolean(s.health?.comfyui_connected),
        setHealth: s.setHealth,
        setProject: s.setProject,
        setStep: s.setStep,
        setBusy: s.setBusy,
        notify: s.notify,
      }))
    );

  const [poses, setPoses] = useState<PosePresetItem[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowTemplateItem[]>([]);
  const [recentItems, setRecentItems] = useState<ComfyRecentItem[]>([]);
  const [showRecent, setShowRecent] = useState(false);
  const [showPromptEditor, setShowPromptEditor] = useState(false);
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [appCfg, setAppCfg] = useState<AppConfig | null>(null);
  const [savingApi, setSavingApi] = useState(false);
  const [wfMenuOpen, setWfMenuOpen] = useState(false);
  const [confirmDelWfId, setConfirmDelWfId] = useState<string | null>(null);
  const [confirmDelPoseId, setConfirmDelPoseId] = useState<string | null>(null);
  const [promptTab, setPromptTab] = useState<PromptTab>("main");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [poseDragOver, setPoseDragOver] = useState(false);
  const [job, setJob] = useState<GenerationJobStatus | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const wfInputRef = useRef<HTMLInputElement>(null);
  const poseInputRef = useRef<HTMLInputElement>(null);
  const wfMenuRef = useRef<HTMLDivElement>(null);

  const loadResources = useCallback(() => {
    api
      .listPoses()
      .then((res) => setPoses(res.poses))
      .catch(() => {});
    api
      .listComfyWorkflows()
      .then((res) => setWorkflows(res.workflows))
      .catch(() => {});
    api
      .getConfig()
      .then((cfg) => setAppCfg(cfg))
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadResources();
    return () => {
      if (pollTimerRef.current) window.clearInterval(pollTimerRef.current);
    };
  }, [loadResources]);

  useEffect(() => {
    if (!wfMenuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (wfMenuRef.current && !wfMenuRef.current.contains(e.target as Node)) {
        setWfMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [wfMenuOpen]);

  useEffect(() => {
    if (!project || !project.bg_filename) return;
    const initKey = `${project.id}:${project.bg_filename}`;
    if (hasAutoInitedPose(initKey)) return;
    markAutoInitedPose(initKey);
    if (!project.pose_guide?.enabled && project.pose_guide?.pose_id !== "") {
      const nextPg = {
        ...(project.pose_guide || {
          pose_id: "stand_relaxed",
          cx: 0.5,
          cy: 0.55,
          scale: 0.65,
          rotation: 0,
          flip_x: false,
          opacity: 0.68,
        }),
        enabled: true,
        pose_id: project.pose_guide?.pose_id || "stand_relaxed",
      };
      setProject({ ...project, pose_guide: nextPg });
      onPersistPatch({ pose_guide: nextPg });
    }
  }, [project?.id, project?.bg_filename]);

  const loadRecentOutputs = useCallback(async () => {
    try {
      const res = await api.listComfyRecent(12);
      setRecentItems(res.items);
    } catch (err) {
      notify("error", `读取最近出图失败: ${(err as Error).message}`);
    }
  }, [notify]);

  const activeWorkflow = useMemo(() => {
    const wfId = project?.gen_params?.workflow_id || "";
    return workflows.find((w) => w.id === wfId) || workflows[0] || null;
  }, [workflows, project?.gen_params?.workflow_id]);

  const activePose = useMemo(() => {
    if (!project?.pose_guide?.enabled) return null;
    return poses.find((p) => p.id === project.pose_guide.pose_id) || null;
  }, [poses, project?.pose_guide?.enabled, project?.pose_guide?.pose_id]);

  if (!project) return null;

  const gp = project.gen_params;
  const pg = project.pose_guide || {
    enabled: false,
    pose_id: "stand_relaxed",
    cx: 0.5,
    cy: 0.55,
    scale: 0.65,
    rotation: 0,
    flip_x: false,
    opacity: 0.68,
  };
  const hasPoseSlot = Boolean(activeWorkflow?.slots.includes("pose_image"));
  const hasDepthSlot = Boolean(activeWorkflow?.slots.includes("depth_image"));
  const hasAnyPrompt = Boolean(gp.positive_prompt.trim());
  const activeVlmProfile = getActiveVlmProfile(appCfg);
  const hasVlmKey = Boolean((activeVlmProfile?.api_key ?? appCfg?.vlm_api_key ?? "").trim());

  const updateGenParams = (patch: Partial<GenerationParams>) => {
    const next = { ...gp, ...patch };
    setProject({ ...project, gen_params: next });
    onPersistPatch({ gen_params: next });
  };

  const handleChangeCameraPitch = (val: CameraPitchOption) => {
    if (val === "auto") {
      const detected = project.vlm_analysis?.camera?.pitch_level;
      if (detected && gp.positive_prompt.trim()) {
        const synced = applyCameraPitchToPrompts(
          gp.positive_prompt,
          gp.negative_prompt,
          detected
        );
        updateGenParams({ camera_pitch: "auto", ...synced });
        notify("info", `已切回自动机位（${CAMERA_PITCH_LABELS[detected]}），提示词已同步`);
      } else {
        updateGenParams({ camera_pitch: "auto" });
      }
      return;
    }

    if (gp.positive_prompt.trim()) {
      const synced = applyCameraPitchToPrompts(gp.positive_prompt, gp.negative_prompt, val);
      updateGenParams({ camera_pitch: val, ...synced });
      notify("info", `机位已切换为「${CAMERA_PITCH_LABELS[val]}」，提示词已同步`);
    } else {
      updateGenParams({ camera_pitch: val });
    }
  };

  const handleSelectPose = (pose: PosePresetItem) => {
    const nextPg = {
      ...pg,
      enabled: true,
      pose_id: pose.id,
    };
    const nextGp = {
      ...gp,
      width: pose.width,
      height: pose.height,
    };
    const bgAspect =
      project.bg_width && project.bg_height ? project.bg_width / project.bg_height : 1.5;
    const poseAspect = pose.width / Math.max(1, pose.height);
    const nh = Math.min(0.95, nextPg.scale);
    const nw = Math.min(0.95, nh * (poseAspect / bgAspect));
    const syncedBox = {
      x: Math.max(0, Math.min(1 - nw, nextPg.cx - nw / 2)),
      y: Math.max(0, Math.min(1 - nh, nextPg.cy - nh / 2)),
      w: Math.max(0.08, nw),
      h: Math.max(0.08, nh),
    };
    setProject({
      ...project,
      pose_guide: nextPg,
      gen_params: nextGp,
      bbox: syncedBox,
    });
    onPersistPatch({
      pose_guide: nextPg,
      gen_params: nextGp,
      bbox: syncedBox,
    });
  };

  const handleTogglePoseVisible = () => {
    if (!pg.pose_id) return;
    const nextPg = { ...pg, enabled: !pg.enabled };
    setProject({ ...project, pose_guide: nextPg });
    onPersistPatch({ pose_guide: nextPg });
  };

  const handleClearPose = () => {
    const nextPg = { ...pg, enabled: false, pose_id: "" };
    setProject({ ...project, pose_guide: nextPg });
    onPersistPatch({ pose_guide: nextPg });
    notify("info", "已清除画布参考图");
  };

  const handleUploadCustomPose = async (file: File) => {
    try {
      setBusy("正在导入参考姿势...");
      const res = await api.uploadCustomPose(file);
      setPoses(res.poses);
      handleSelectPose(res.pose);
      notify("success", `已加入参考姿势「${res.pose.name}」`);
    } catch (err) {
      notify("error", `导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleUploadWorkflow = async (file: File) => {
    try {
      setBusy("正在导入 ComfyUI 工作流...");
      const res = await api.uploadComfyWorkflow(file);
      setWorkflows(res.workflows);
      updateGenParams({ workflow_id: res.workflow.id });
      notify("success", `已导入工作流「${res.workflow.name}」`);
    } catch (err) {
      notify("error", `导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleOpenComfyUi = async () => {
    try {
      await api.openComfyUi();
    } catch (err) {
      notify("error", `打开 ComfyUI 失败: ${(err as Error).message}`);
    }
  };

  const handleAnalyze = async (
    useLocalFallback = false,
    overridePitch?: CameraPitchOption
  ) => {
    if (!project.bg_filename) {
      notify("info", "请先导入实景底图");
      return;
    }
    if (!useLocalFallback && !hasVlmKey) {
      setShowApiConfig(true);
      notify("info", "请先填写视觉模型 API Key 并保存");
      return;
    }
    const pitchToUse: CameraPitchOption = overridePitch ?? gp.camera_pitch ?? "auto";
    try {
      setBusy(
        useLocalFallback
          ? "正在按几何深度估算机位与光线..."
          : "正在分析实景机位、地平线与光源并生成提示词..."
      );
      const updated = await api.vlmAnalyze(
        project.id,
        project.intent_text,
        useLocalFallback,
        "clean_backdrop",
        activePose?.prompt_tags || "",
        pitchToUse
      );
      setProject(updated);
      setShowPromptEditor(true);
      const camSummary = updated.vlm_analysis?.camera?.angle
        ? ` · 机位：${updated.vlm_analysis.camera.angle}`
        : "";
      notify(
        "success",
        (updated.vlm_analysis?.source === "vlm"
          ? "提示词已生成（视觉模型分析）"
          : "提示词已生成（本地几何+光色估算）") + camSummary
      );
    } catch (err) {
      notify("error", `分析失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleSaveApiConfig = async () => {
    if (!appCfg) return;
    try {
      setSavingApi(true);
      const saved = await api.updateConfig(appCfg);
      setAppCfg(saved);
      api.health().then(setHealth).catch(() => {});
      setShowApiConfig(false);
      notify("success", "视觉模型 API 配置已保存");
    } catch (err) {
      notify("error", `保存失败: ${(err as Error).message}`);
    } finally {
      setSavingApi(false);
    }
  };

  const copyText = async (key: string, text: string) => {
    if (!text.trim()) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((cur) => (cur === key ? null : cur)), 1500);
    } catch {
      notify("error", "复制失败");
    }
  };

  const handleStartGenerate = async () => {
    if (!activeWorkflow || !hasAnyPrompt) return;
    const startedProjectId = project.id;
    try {
      const payload = { ...gp, workflow_id: activeWorkflow.id };
      const started = await api.startGeneration(startedProjectId, payload);
      setJob(started);
      if (pollTimerRef.current) window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const st = await api.getJobStatus(started.job_id);
          setJob(st);
          if (st.status === "completed" || st.status === "failed") {
            if (pollTimerRef.current) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            const curProject = useWorkbenchStore.getState().project;
            if (curProject?.id === startedProjectId) {
              const fresh = await api.getProject(startedProjectId);
              if (useWorkbenchStore.getState().project?.id === startedProjectId) {
                setProject(fresh);
              }
            }
            notify(st.status === "completed" ? "success" : "error", st.error || st.message);
          }
        } catch (err) {
          if (pollTimerRef.current) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
          notify("error", `轮询任务失败: ${(err as Error).message}`);
        }
      }, 1000);
    } catch (err) {
      notify("error", `提交生图失败: ${(err as Error).message}`);
    }
  };

  const handleSelectCandidate = async (candidateId: string) => {
    try {
      setBusy("正在抠图并 1:1 替换站位...");
      const updated = await api.selectCandidate(project.id, candidateId, true);
      setProject(updated);
      setStep("cutout");
      notify("success", "已完成抠图并落位，透明 PNG 已保存至本地 cutouts 目录");
    } catch (err) {
      notify("error", `选定失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleImportRecent = async (item: ComfyRecentItem) => {
    try {
      setBusy(`正在导入 ${item.filename} 并自动抠图...`);
      const updated = await api.importComfyRecent(project.id, item.rel_path, true);
      setProject(updated);
      setStep("cutout");
      notify("success", "已导入成图并完成抠图，透明 PNG 已保存至本地 cutouts 目录");
    } catch (err) {
      notify("error", `导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const isRunning = job?.status === "running" || job?.status === "queued";
  const pct =
    job && job.max_steps > 0 ? Math.min(100, Math.round((job.step / job.max_steps) * 100)) : 0;

  // Explicit disabled reason per desktop-ui-ux-review guideline #1
  const generateMissingReason = !activeWorkflow
    ? "还差：导入 ComfyUI API 工作流"
    : !hasAnyPrompt
    ? "还差：生成或填写主图提示词"
    : !comfyConnected
    ? "ComfyUI 未连接，请先启动本地服务"
    : null;

  const currentPromptValue =
    promptTab === "main"
      ? gp.positive_prompt
      : promptTab === "face"
      ? gp.face_positive_prompt || ""
      : promptTab === "hand"
      ? gp.hand_positive_prompt || ""
      : gp.negative_prompt;

  const setCurrentPromptValue = (val: string) => {
    if (promptTab === "main") updateGenParams({ positive_prompt: val });
    else if (promptTab === "face") updateGenParams({ face_positive_prompt: val });
    else if (promptTab === "hand") updateGenParams({ hand_positive_prompt: val });
    else updateGenParams({ negative_prompt: val });
  };

  const promptExpanded = showPromptEditor || hasAnyPrompt;

  return (
    <div className="space-y-4 text-xs">
      <input
        ref={wfInputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadWorkflow(f);
          e.target.value = "";
        }}
      />
      <input
        ref={poseInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadCustomPose(f);
          e.target.value = "";
        }}
      />

      {/* 1. ComfyUI Workflow (defines model, LoRA, character & style triggers first) */}
      <div className="space-y-2">
        <SectionHeader
          title="1. 选择工作流"
          subtitle="先选定 ComfyUI API 工作流，自动读取角色与画风触发词"
          action={
            <button
              type="button"
              onClick={handleOpenComfyUi}
              className="px-2 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-[10px] text-zinc-200 flex items-center gap-1 transition"
            >
              <ExternalLink className="w-3 h-3" />
              打开 ComfyUI
            </button>
          }
        />

        {workflows.length > 0 ? (
          <div className="flex items-center gap-1.5" ref={wfMenuRef}>
            <div className="relative flex-1 min-w-0">
              <button
                type="button"
                onClick={() => setWfMenuOpen((v) => !v)}
                className="w-full h-8 px-2.5 rounded-md bg-[#0e0e10] border border-white/[0.1] hover:border-white/[0.2] text-[11px] text-zinc-200 flex items-center justify-between gap-2 transition"
              >
                <span className="truncate">{activeWorkflow?.name || "选择工作流"}</span>
                <ChevronDown className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
              </button>

              {wfMenuOpen && (
                <div className="absolute left-0 right-0 mt-1 z-30 rounded-md bg-[#18181b] border border-white/[0.1] shadow-xl py-1 max-h-48 overflow-y-auto">
                  {workflows.map((wf) => {
                    const isCur = wf.id === activeWorkflow?.id;
                    return (
                      <div
                        key={wf.id}
                        className={`flex items-center justify-between gap-1 px-2 py-1.5 text-[11px] cursor-pointer transition ${
                          isCur
                            ? "bg-white/[0.08] text-white font-medium"
                            : "text-zinc-300 hover:bg-white/[0.05]"
                        }`}
                        onClick={() => {
                          updateGenParams({ workflow_id: wf.id });
                          setWfMenuOpen(false);
                        }}
                      >
                        <span className="truncate">{wf.name}</span>
                        {confirmDelWfId === wf.id ? (
                          <button
                            type="button"
                            onClick={async (e) => {
                              e.stopPropagation();
                              const res = await api.deleteComfyWorkflow(wf.id);
                              setWorkflows(res.workflows);
                              setConfirmDelWfId(null);
                              if (wf.id === activeWorkflow?.id) {
                                updateGenParams({ workflow_id: res.workflows[0]?.id || "" });
                              }
                              if (res.workflows.length === 0) setWfMenuOpen(false);
                              notify("info", "已删除工作流");
                            }}
                            className="px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-[10px] font-medium shrink-0 transition"
                          >
                            确认
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setConfirmDelWfId(wf.id);
                            }}
                            className="p-1 rounded text-zinc-500 hover:text-rose-300 hover:bg-rose-500/15 shrink-0 transition"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => wfInputRef.current?.click()}
              className="h-8 px-2.5 rounded-md bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.09] text-[11px] text-zinc-200 flex items-center gap-1 shrink-0 transition"
            >
              <Upload className="w-3 h-3" />
              导入
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => wfInputRef.current?.click()}
            className="w-full h-9 rounded-md border border-dashed border-white/[0.16] bg-[#0e0e10] hover:bg-white/[0.04] text-zinc-200 text-[11px] flex items-center justify-center gap-1.5 transition"
          >
            <Upload className="w-3.5 h-3.5 text-zinc-400" />
            导入 ComfyUI API 工作流 (.json)
          </button>
        )}

        {/* Quiet readout of extracted triggers / prompt prefix from the selected workflow */}
        {activeWorkflow &&
          ((activeWorkflow.triggers && activeWorkflow.triggers.length > 0) ||
            activeWorkflow.prompt_prefix) && (
            <p
              className="text-[10px] text-zinc-400 font-mono truncate px-0.5"
              title={
                [
                  activeWorkflow.triggers?.length
                    ? `触发词: ${activeWorkflow.triggers.join(", ")}`
                    : "",
                  activeWorkflow.prompt_prefix ? `参考前缀: ${activeWorkflow.prompt_prefix}` : "",
                ]
                  .filter(Boolean)
                  .join("\n")
              }
            >
              {activeWorkflow.triggers && activeWorkflow.triggers.length > 0
                ? `已识别触发词：${activeWorkflow.triggers.join(", ")}`
                : `工作流前缀：${activeWorkflow.prompt_prefix}`}
            </p>
          )}
      </div>

      {/* 2. Pose Reference (sets position, framing & local lighting region) */}
      <div className="space-y-2 pt-3.5 border-t border-white/[0.07]">
        <SectionHeader
          title="2. 站位姿势"
          subtitle="选择动作并在画布拖动定位，决定受光区域与成图比例"
          action={
            <div className="flex items-center gap-1.5">
              {Boolean(pg.pose_id) && (
                <>
                  <button
                    type="button"
                    onClick={handleTogglePoseVisible}
                    className={`px-1.5 py-0.5 rounded text-[10px] flex items-center gap-0.5 transition ${
                      pg.enabled
                        ? "bg-white/[0.06] hover:bg-white/[0.12] text-zinc-300 hover:text-white"
                        : "bg-amber-400/15 hover:bg-amber-400/25 text-amber-300"
                    }`}
                  >
                    {pg.enabled ? (
                      <>
                        <EyeOff className="w-3 h-3" />
                        隐藏
                      </>
                    ) : (
                      <>
                        <Eye className="w-3 h-3" />
                        显示
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={handleClearPose}
                    className="px-1.5 py-0.5 rounded bg-white/[0.05] hover:bg-rose-500/20 text-[10px] text-zinc-400 hover:text-rose-200 flex items-center gap-0.5 transition"
                  >
                    <X className="w-3 h-3" />
                    清除
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={() => poseInputRef.current?.click()}
                className="text-[11px] text-zinc-300 hover:text-white flex items-center gap-0.5 transition"
              >
                <Plus className="w-3 h-3" />
                参考图
              </button>
            </div>
          }
        />

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setPoseDragOver(true);
          }}
          onDragLeave={() => setPoseDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setPoseDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f && f.type.startsWith("image/")) handleUploadCustomPose(f);
          }}
          className={`grid grid-cols-3 gap-1.5 rounded-md p-1 transition ${
            poseDragOver ? "bg-white/[0.08] ring-1 ring-zinc-300" : "bg-[#0e0e10]"
          }`}
        >
          {poses.map((pose) => {
            const selected = pg.enabled && pg.pose_id === pose.id;
            const selectedHidden = !pg.enabled && pg.pose_id === pose.id;
            return (
              <div
                key={pose.id}
                onClick={() => handleSelectPose(pose)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") handleSelectPose(pose);
                }}
                className={`group relative rounded border cursor-pointer overflow-hidden transition ${
                  selected
                    ? "border-zinc-200 bg-white/[0.07]"
                    : selectedHidden
                    ? "border-amber-400/40 bg-white/[0.03]"
                    : "border-white/[0.07] bg-[#141416] hover:border-white/[0.18]"
                }`}
              >
                <div className="h-13 flex items-center justify-center bg-[#0c0c0e] p-1">
                  <img
                    src={resolveApiUrl(pose.mannequin_url)}
                    alt={pose.name}
                    className={`max-h-full max-w-full object-contain ${
                      selectedHidden ? "opacity-45" : "opacity-90"
                    }`}
                  />
                </div>
                <div
                  className={`px-1 py-1 text-[10px] text-center truncate ${
                    selected
                      ? "text-zinc-100 font-medium"
                      : selectedHidden
                      ? "text-amber-300/90"
                      : "text-zinc-400"
                  }`}
                >
                  {selectedHidden ? `${pose.name} (隐藏)` : pose.name}
                </div>
                {!pose.builtin &&
                  (confirmDelPoseId === pose.id ? (
                    <button
                      type="button"
                      onClick={async (e) => {
                        e.stopPropagation();
                        const res = await api.deleteCustomPose(pose.id);
                        setPoses(res.poses);
                        setConfirmDelPoseId(null);
                        if (pg.pose_id === pose.id) {
                          const nextPg = { ...pg, enabled: false, pose_id: "" };
                          setProject({ ...project, pose_guide: nextPg });
                          onPersistPatch({ pose_guide: nextPg });
                        }
                        notify("info", `已删除参考图「${pose.name}」`);
                      }}
                      className="absolute top-0.5 right-0.5 px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-[9px] font-medium transition"
                    >
                      确认
                    </button>
                  ) : (
                    <button
                      type="button"
                      title="删除自定义参考图"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmDelPoseId(pose.id);
                      }}
                      className="absolute top-0.5 right-0.5 p-0.5 rounded bg-black/75 text-zinc-400 hover:text-rose-300 opacity-65 group-hover:opacity-100 transition"
                    >
                      <Trash2 className="w-2.5 h-2.5" />
                    </button>
                  ))}
              </div>
            );
          })}
        </div>
      </div>

      {/* 3. Role Intent & Prompt Generation (combines workflow + local lighting + pose) */}
      <div className="space-y-2.5 pt-3.5 border-t border-white/[0.07]">
        <SectionHeader
          title="3. 描述与提示词"
          subtitle="补充服饰或神态，结合工作流触发词与站位光影生成提示词"
        />

        <textarea
          rows={2}
          value={project.intent_text}
          onChange={(e) => {
            const intent_text = e.target.value;
            setProject({ ...project, intent_text });
            onPersistPatch({ intent_text });
          }}
          placeholder="补充服饰、神态或细节（如：卡其风衣，微侧身微笑，看向镜头）"
          className="w-full bg-[#0e0e10] border border-white/[0.1] rounded-md px-2.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-zinc-400 transition"
        />

        {/* Compact Camera Pitch Selector (VLM auto detection + manual override) */}
        <div className="space-y-1">
          <div className="flex items-center justify-between gap-1 text-[10.5px] text-zinc-400">
            <span>拍摄机位</span>
            {(() => {
              const curPitch = gp.camera_pitch ?? "auto";
              const cam = project.vlm_analysis?.camera;
              if (curPitch !== "auto") {
                return (
                  <span className="text-[10px] text-zinc-300 font-mono truncate">
                    手动 · {CAMERA_PITCH_LABELS[curPitch]}
                  </span>
                );
              }
              if (cam?.pitch_level && project.vlm_analysis?.source === "vlm") {
                return (
                  <span className="text-[10px] text-zinc-400 font-mono truncate">
                    视觉识别 · {CAMERA_PITCH_LABELS[cam.pitch_level]}
                  </span>
                );
              }
              return <span className="text-[10px] text-zinc-500">自动（API 视觉判断）</span>;
            })()}
          </div>
          <div className="grid grid-cols-5 gap-1 bg-[#0e0e10] p-0.5 rounded-md border border-white/[0.08]">
            {(
              [
                ["auto", "自动"],
                ["high", "俯拍"],
                ["slight_high", "微俯"],
                ["eye_level", "平视"],
                ["low", "仰拍"],
              ] as Array<[CameraPitchOption, string]>
            ).map(([val, label]) => {
              const curPitch = gp.camera_pitch ?? "auto";
              const active = curPitch === val;
              const autoMatched =
                curPitch === "auto" &&
                val !== "auto" &&
                project.vlm_analysis?.camera?.pitch_level === val;
              return (
                <button
                  key={val}
                  type="button"
                  onClick={() => handleChangeCameraPitch(val)}
                  className={`relative h-6 rounded text-[10.5px] transition ${
                    active
                      ? "bg-white/[0.15] text-zinc-100 font-medium"
                      : autoMatched
                      ? "text-zinc-200 hover:bg-white/[0.06]"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {label}
                  {autoMatched && (
                    <span
                      className="absolute top-1 right-1 w-1 h-1 rounded-full bg-zinc-300"
                      aria-hidden="true"
                    />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Equal-level prompt generation row: [API Analyze | API Key] + [Local Analyze] */}
        <div className="space-y-1.5">
          <div className="grid grid-cols-2 gap-1.5">
            <div className="flex items-stretch">
              <button
                type="button"
                onClick={() => handleAnalyze(false)}
                disabled={!project.bg_filename}
                className="flex-1 h-8 px-2 rounded-l-md bg-white/[0.08] hover:bg-white/[0.14] disabled:opacity-35 disabled:cursor-not-allowed text-zinc-100 border border-white/[0.12] border-r-0 font-medium flex items-center justify-center gap-1 text-[11px] transition"
              >
                <Sparkles className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">API 分析</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  const next = !showApiConfig;
                  setShowApiConfig(next);
                  if (next) {
                    api
                      .getConfig()
                      .then(setAppCfg)
                      .catch(() => {});
                  }
                }}
                title={
                  activeVlmProfile
                    ? `API 预设：${activeVlmProfile.name}${hasVlmKey ? "（已配置）" : "（未填 Key）"}`
                    : "配置视觉模型 API"
                }
                className={`h-8 w-7 rounded-r-md border flex items-center justify-center shrink-0 transition ${
                  showApiConfig
                    ? "bg-white/[0.16] border-zinc-300 text-white"
                    : hasVlmKey
                    ? "bg-white/[0.05] hover:bg-white/[0.12] border-white/[0.12] text-zinc-300"
                    : "bg-amber-400/12 hover:bg-amber-400/20 border-amber-400/40 text-amber-300"
                }`}
              >
                <KeyRound className="w-3.5 h-3.5" />
              </button>
            </div>

            <button
              type="button"
              onClick={() => handleAnalyze(true)}
              disabled={!project.bg_filename}
              className="h-8 px-2 rounded-md bg-white/[0.08] hover:bg-white/[0.14] disabled:opacity-35 disabled:cursor-not-allowed text-zinc-100 border border-white/[0.12] font-medium flex items-center justify-center gap-1 text-[11px] transition"
            >
              <Cpu className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">本地分析</span>
            </button>
          </div>

          {!project.bg_filename && (
            <p className="text-[10px] text-zinc-400 text-center">还差：先在上方导入实景底图</p>
          )}

          {/* Inline VLM API Config directly beneath Generate Prompt row */}
          {showApiConfig && appCfg && (
            <div className="p-2.5 rounded-md bg-[#0e0e10] border border-white/[0.1] space-y-2.5">
              <div className="flex items-center justify-between text-[10px] text-zinc-400">
                <span>视觉模型 API 预设</span>
                <span className="text-zinc-500">各预设独立保存 Key</span>
              </div>
              <VlmProfileEditor cfg={appCfg} onChange={setAppCfg} compact />
              <div className="flex items-center justify-end gap-1.5 pt-0.5">
                <button
                  type="button"
                  onClick={() => setShowApiConfig(false)}
                  className="h-7 px-2.5 rounded text-[11px] text-zinc-400 hover:text-zinc-200 transition"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={handleSaveApiConfig}
                  disabled={savingApi}
                  className="h-7 px-3 rounded bg-zinc-200 hover:bg-white disabled:opacity-40 text-zinc-950 text-[11px] font-medium transition"
                >
                  {savingApi ? "保存中..." : "保存并启用"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Progressive disclosure for prompt editor */}
        {!promptExpanded ? (
          <button
            type="button"
            onClick={() => setShowPromptEditor(true)}
            className="w-full py-1 text-[11px] text-zinc-400 hover:text-zinc-200 flex items-center gap-1 transition"
          >
            <ChevronRight className="w-3.5 h-3.5" />
            手动编辑提示词
          </button>
        ) : (
          <div className="space-y-1.5 pt-0.5">
            <div className="flex items-center justify-between gap-1">
              <div className="flex items-center gap-1">
                {(
                  [
                    ["main", "主图"],
                    ["face", "修脸"],
                    ["hand", "修手"],
                    ["neg", "负面"],
                  ] as Array<[PromptTab, string]>
                ).map(([tab, label]) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setPromptTab(tab)}
                    className={`px-2 py-0.5 rounded text-[10px] transition ${
                      promptTab === tab
                        ? "bg-zinc-200 text-zinc-950 font-medium"
                        : "text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.06]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => copyText(promptTab, currentPromptValue)}
                className="px-1.5 py-0.5 rounded text-[10px] text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.07] flex items-center gap-1 transition"
              >
                {copiedKey === promptTab ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-400" />
                    <span className="text-emerald-400">已复制</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>复制</span>
                  </>
                )}
              </button>
            </div>

            <textarea
              rows={promptTab === "main" ? 4 : 3}
              value={currentPromptValue}
              onChange={(e) => setCurrentPromptValue(e.target.value)}
              placeholder={
                promptTab === "main"
                  ? "输入英文主图正面提示词..."
                  : promptTab === "face"
                  ? "人脸精修专用正面词..."
                  : promptTab === "hand"
                  ? "手部精修专用正面词..."
                  : "负面提示词..."
              }
              className="w-full bg-[#0e0e10] border border-white/[0.09] focus:border-zinc-400 rounded-md px-2.5 py-2 text-[11px] text-zinc-200 font-mono leading-relaxed focus:outline-none"
            />
          </div>
        )}
      </div>

      {/* 4. Execute Generation */}
      <div className="space-y-2.5 pt-3.5 border-t border-white/[0.07]">
        <SectionHeader
          title="4. 开始生成"
          subtitle="沿用工作流内底模与 LoRA，仅注入提示词、画幅与种子"
        />

        {(hasPoseSlot || hasDepthSlot) && pg.enabled && (
          <div className="flex items-center gap-3 text-[11px]">
            {hasPoseSlot && (
              <label className="flex items-center gap-1.5 text-zinc-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(gp.use_pose_control)}
                  onChange={(e) => updateGenParams({ use_pose_control: e.target.checked })}
                  className="accent-zinc-200"
                />
                注入骨架图
              </label>
            )}
            {hasDepthSlot && (
              <label className="flex items-center gap-1.5 text-zinc-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(gp.use_depth_control)}
                  onChange={(e) => updateGenParams({ use_depth_control: e.target.checked })}
                  className="accent-zinc-200"
                />
                注入深度图
              </label>
            )}
          </div>
        )}

        {/* Batch count & quiet size readout */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1 bg-[#0e0e10] p-0.5 rounded-md border border-white/[0.08]">
            {[1, 2, 4].map((cnt) => (
              <button
                key={cnt}
                type="button"
                onClick={() => updateGenParams({ batch_count: cnt })}
                className={`px-2.5 py-1 rounded text-[11px] transition ${
                  gp.batch_count === cnt
                    ? "bg-zinc-200 text-zinc-950 font-medium"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {cnt} 张
              </button>
            ))}
          </div>
          <span className="text-[11px] font-mono text-zinc-400 tabular-nums">
            {gp.width} × {gp.height}
          </span>
        </div>

        {/* Single Primary CTA in this view */}
        <div className="space-y-1">
          <button
            type="button"
            onClick={handleStartGenerate}
            disabled={isRunning || !activeWorkflow || !hasAnyPrompt}
            className="w-full h-9 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-35 disabled:cursor-not-allowed text-zinc-950 font-medium flex items-center justify-center gap-1.5 transition"
          >
            <Play className="w-3.5 h-3.5" />
            {isRunning ? "生成中..." : `开始生成 (${gp.batch_count} 张)`}
          </button>

          {generateMissingReason && (
            <p className="text-[10px] text-zinc-400 text-center">{generateMissingReason}</p>
          )}
        </div>

        {job && (
          <div className="p-2.5 rounded-md bg-[#0e0e10] border border-white/[0.08] space-y-1.5">
            <div className="flex justify-between text-[11px] text-zinc-200">
              <span>{job.message}</span>
              {isRunning && <span className="font-mono text-amber-300">{pct}%</span>}
            </div>
            {isRunning && (
              <div className="w-full h-1 bg-white/[0.08] rounded-full overflow-hidden">
                <div
                  className="h-full bg-zinc-200 transition-all duration-300"
                  style={{ width: `${pct}%` }}
                />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Candidate Gallery */}
      {project.candidates.length > 0 && (
        <div className="space-y-2 pt-3.5 border-t border-white/[0.07]">
          <SectionHeader
            title="生成候选"
            subtitle="选定一张将自动抠图并 1:1 替换画布站位"
          />
          <div className="grid grid-cols-2 gap-2">
            {project.candidates.map((c) => (
              <div
                key={c.id}
                className="rounded-md overflow-hidden border border-white/[0.09] bg-[#0e0e10]"
              >
                <img
                  src={api.fileUrl(project.id, c.rel_path)}
                  alt={c.filename}
                  className="w-full h-32 object-cover"
                />
                <div className="p-1.5 flex items-center gap-1 bg-[#141416]">
                  <button
                    type="button"
                    onClick={() => handleSelectCandidate(c.id)}
                    className="flex-1 py-1 rounded bg-white/[0.1] hover:bg-white/[0.18] text-zinc-100 text-[10px] font-medium flex items-center justify-center gap-1 transition"
                  >
                    <CheckCircle2 className="w-3 h-3" />
                    选用并抠图
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const updated = await api.deleteCandidate(project.id, c.id);
                      setProject(updated);
                    }}
                    className="p-1 rounded bg-white/[0.04] hover:bg-rose-500/20 text-zinc-400 hover:text-rose-200 transition"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Bypass: Import from ComfyUI output folder */}
      <div className="pt-3 border-t border-white/[0.07] space-y-2">
        <button
          type="button"
          onClick={() => {
            const next = !showRecent;
            setShowRecent(next);
            if (next) loadRecentOutputs();
          }}
          className="w-full h-8 px-2.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] text-zinc-300 flex items-center justify-between text-[11px] transition"
        >
          <span className="flex items-center gap-1.5">
            <FolderOpen className="w-3.5 h-3.5 text-zinc-400" />
            读取 ComfyUI 最近出图
          </span>
          <span className="text-[10px] text-zinc-400">{showRecent ? "收起" : "展开"}</span>
        </button>

        {showRecent && (
          <div className="space-y-1.5">
            <div className="flex justify-between items-center text-[10px] text-zinc-400">
              <span>点击任意图片直接抠图并放回站位</span>
              <button
                type="button"
                onClick={loadRecentOutputs}
                className="text-zinc-200 hover:text-white flex items-center gap-0.5"
              >
                <RefreshCw className="w-2.5 h-2.5" />
                刷新
              </button>
            </div>
            {recentItems.length === 0 ? (
              <p className="text-[10px] text-zinc-400 text-center py-2">
                未在 ComfyUI output 目录找到图片
              </p>
            ) : (
              <div className="grid grid-cols-3 gap-1.5 max-h-48 overflow-y-auto pr-0.5">
                {recentItems.map((it) => (
                  <button
                    key={it.rel_path}
                    type="button"
                    onClick={() => handleImportRecent(it)}
                    className="group relative rounded overflow-hidden border border-white/[0.08] hover:border-zinc-300 bg-[#0e0e10] transition"
                  >
                    <img
                      src={resolveApiUrl(it.preview_url)}
                      alt={it.filename}
                      className="w-full h-20 object-cover"
                    />
                    <div className="absolute inset-x-0 bottom-0 bg-black/75 px-1 py-0.5 text-[9px] text-zinc-200 truncate opacity-0 group-hover:opacity-100 transition">
                      导入落位
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
