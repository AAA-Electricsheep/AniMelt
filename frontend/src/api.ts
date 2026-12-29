import type {
  AppConfig,
  ComfyModelsResponse,
  ComfyRecentItem,
  ExportRequestLike,
  FusionSettings,
  GenerationJobStatus,
  GenerationParams,
  HealthInfo,
  LayerName,
  LocalLoraOption,
  MattingSettings,
  ModelsStatusResponse,
  PosePresetItem,
  ProjectState,
  PromptStyle,
  PsdExportPayload,
  PsdImportPayload,
  PsdInspectResponse,
  SamPoint,
  VlmModelsResponse,
  WorkflowTemplateItem,
} from "./types_ext";

let _apiBase = "";

export function getApiBase(): string {
  return _apiBase;
}

export function resolveApiUrl(path: string): string {
  if (!path) return path;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${_apiBase}${path}`;
}

export async function initApiBase(): Promise<string> {
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const url = await invoke<string>("get_backend_url");
      if (url) {
        _apiBase = url.replace(/\/+$/, "");
        return _apiBase;
      }
    } catch (err) {
      console.error("Failed to query Tauri backend URL:", err);
    }
  }
  _apiBase = "";
  return _apiBase;
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(resolveApiUrl(url), init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthInfo>("/api/health"),

  getConfig: () => jsonFetch<AppConfig>("/api/config"),

  updateConfig: (cfg: AppConfig) =>
    jsonFetch<AppConfig>("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    }),

  getModelsStatus: () => jsonFetch<ModelsStatusResponse>("/api/models/status"),

  downloadModel: (modelId: string) =>
    jsonFetch<{ result: { id: string; downloaded: boolean; size_mb: number }; status: ModelsStatusResponse }>(
      `/api/models/${encodeURIComponent(modelId)}/download`,
      { method: "POST" }
    ),

  deleteModel: (modelId: string) =>
    jsonFetch<{ result: { id: string; freed_mb: number; downloaded: boolean }; status: ModelsStatusResponse }>(
      `/api/models/${encodeURIComponent(modelId)}`,
      { method: "DELETE" }
    ),

  setupBackendMode: (mode: "onnx" | "pytorch") =>
    jsonFetch<{
      result: { mode: "onnx" | "pytorch"; steps_done: string[]; message: string };
      config: AppConfig;
      status: ModelsStatusResponse;
    }>(`/api/models/setup/${mode}`, { method: "POST" }),

  fetchVlmModels: (api_base: string, api_key: string) =>
    jsonFetch<VlmModelsResponse>("/api/vlm/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_base, api_key }),
    }),

  getScratchProject: () => jsonFetch<ProjectState>("/api/toolbox/scratch"),

  resetScratchProject: () =>
    jsonFetch<ProjectState>("/api/toolbox/scratch/reset", { method: "POST" }),

  listProjects: () => jsonFetch<ProjectState[]>("/api/projects"),

  createProject: (name?: string) =>
    jsonFetch<ProjectState>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name || "未命名实景融合工程" }),
    }),

  getProject: (id: string) => jsonFetch<ProjectState>(`/api/projects/${id}`),

  patchProject: (id: string, patch: Partial<ProjectState>) =>
    jsonFetch<ProjectState>(`/api/projects/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),

  deleteProject: (id: string) =>
    jsonFetch<{ ok: boolean }>(`/api/projects/${id}`, { method: "DELETE" }),

  uploadBackground: (id: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<ProjectState>(`/api/projects/${id}/background`, {
      method: "POST",
      body: fd,
    });
  },

  clearBackground: (id: string, clearChar = true) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/background?clear_char=${clearChar}`, {
      method: "DELETE",
    }),

  resampleAmbient: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/ambient-sample`, {
      method: "POST",
    }),

  uploadCharacter: (id: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<ProjectState>(`/api/projects/${id}/character`, {
      method: "POST",
      body: fd,
    });
  },

  clearCharacter: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/character`, {
      method: "DELETE",
    }),

  runMatting: (id: string, settings?: MattingSettings) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/matting/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: settings ? JSON.stringify(settings) : undefined,
    }),

  postprocessMatting: (id: string, settings: MattingSettings) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/matting/postprocess`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    }),

  magicWand: (
    id: string,
    x: number,
    y: number,
    tolerance: number,
    expand_px = 1
  ) =>
    jsonFetch<{ state: ProjectState; removed_pixels: number }>(
      `/api/projects/${id}/matting/magic-wand`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x, y, tolerance, expand_px }),
      }
    ),

  resetMagicWand: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/matting/magic-wand/reset`, {
      method: "POST",
    }),

  undoMatting: (id: string) =>
    jsonFetch<{ state: ProjectState; undone: boolean; undo_count: number }>(
      `/api/projects/${id}/matting/undo`,
      { method: "POST" }
    ),

  applyMattingBrush: (
    id: string,
    points: Array<{ u: number; v: number }>,
    radius_norm: number,
    mode: "restore" | "erase" = "restore"
  ) =>
    jsonFetch<{ state: ProjectState; undo_count: number }>(
      `/api/projects/${id}/matting/alpha-brush`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points, radius_norm, mode }),
      }
    ),

  unloadMatting: (id: string) =>
    jsonFetch<{ ok: boolean }>(`/api/projects/${id}/matting/unload`, {
      method: "POST",
    }),

  upscaleCharacter: (id: string, scale: 2 | 4) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/character/upscale`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scale }),
    }),

  samPredict: (
    id: string,
    points: SamPoint[],
    mode: "sam" | "quick",
    feather_px: number,
    commit = true
  ) =>
    jsonFetch<{ state: ProjectState; selected_pixels: number }>(
      `/api/projects/${id}/sam/predict`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points, mode, feather_px, commit }),
      }
    ),

  samUnload: (id: string) =>
    jsonFetch<{ ok: boolean }>(`/api/projects/${id}/sam/unload`, {
      method: "POST",
    }),

  bundleDownloadUrl: (id: string) => resolveApiUrl(`/api/projects/${id}/bundle`),

  importBundle: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<ProjectState>("/api/projects/import-bundle", {
      method: "POST",
      body: fd,
    });
  },

  vlmAnalyze: (
    id: string,
    intent_text: string,
    use_local_fallback = false,
    prompt_style: PromptStyle = "clean_backdrop",
    pose_prompt_hint = "",
    camera_pitch: "auto" | "high" | "slight_high" | "eye_level" | "low" = "auto"
  ) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/vlm/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        intent_text,
        use_local_fallback,
        prompt_style,
        pose_prompt_hint,
        camera_pitch,
      }),
    }),

  estimateCamera: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/camera/estimate`, {
      method: "POST",
    }),

  listComfyLoras: () => jsonFetch<{ loras: LocalLoraOption[] }>("/api/comfyui/loras"),

  listComfyModels: () => jsonFetch<ComfyModelsResponse>("/api/comfyui/models"),

  listComfyWorkflows: () =>
    jsonFetch<{ workflows: WorkflowTemplateItem[] }>("/api/comfyui/workflows"),

  uploadComfyWorkflow: (file: File, name = "") => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    return jsonFetch<{ workflow: WorkflowTemplateItem; workflows: WorkflowTemplateItem[] }>(
      "/api/comfyui/workflows",
      { method: "POST", body: fd }
    );
  },

  deleteComfyWorkflow: (workflowId: string) =>
    jsonFetch<{ ok: boolean; workflows: WorkflowTemplateItem[] }>(
      `/api/comfyui/workflows/${encodeURIComponent(workflowId)}`,
      { method: "DELETE" }
    ),

  listComfyRecent: (limit = 12) =>
    jsonFetch<{ items: ComfyRecentItem[] }>(`/api/comfyui/recent?limit=${limit}`),

  importComfyRecent: (projectId: string, rel_path: string, select_now = true) =>
    jsonFetch<ProjectState>(`/api/projects/${projectId}/candidates/import-comfyui`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path, select_now }),
    }),

  listPoses: () => jsonFetch<{ poses: PosePresetItem[] }>("/api/poses"),

  uploadCustomPose: (file: File, name = "", prompt_tags = "") => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    if (prompt_tags) fd.append("prompt_tags", prompt_tags);
    return jsonFetch<{ pose: PosePresetItem; poses: PosePresetItem[] }>("/api/poses/custom", {
      method: "POST",
      body: fd,
    });
  },

  deleteCustomPose: (poseId: string) =>
    jsonFetch<{ ok: boolean; poses: PosePresetItem[] }>(
      `/api/poses/${encodeURIComponent(poseId)}`,
      { method: "DELETE" }
    ),

  poseAssetUrl: (poseId: string, file: "mannequin.png" | "pose.png" | "depth.png" = "mannequin.png") =>
    resolveApiUrl(`/api/poses/${encodeURIComponent(poseId)}/${file}`),

  openComfyUi: () =>
    jsonFetch<{ ok: boolean; url: string }>("/api/comfyui/open", { method: "POST" }),

  freeComfyVram: () => jsonFetch<{ ok: boolean }>("/api/comfyui/free", { method: "POST" }),

  startGeneration: (id: string, params: GenerationParams) =>
    jsonFetch<GenerationJobStatus>(`/api/projects/${id}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  getJobStatus: (jobId: string) => jsonFetch<GenerationJobStatus>(`/api/jobs/${jobId}`),

  selectCandidate: (id: string, candidateId: string, autoMatting = true) =>
    jsonFetch<ProjectState>(
      `/api/projects/${id}/candidates/${candidateId}/select?auto_matting=${autoMatting}`,
      { method: "POST" }
    ),

  deleteCandidate: (id: string, candidateId: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/candidates/${candidateId}`, {
      method: "DELETE",
    }),

  uploadLayer: (id: string, layer: LayerName, blob: Blob) => {
    const fd = new FormData();
    fd.append("file", blob, `${layer}.png`);
    return jsonFetch<ProjectState>(`/api/projects/${id}/layers/${layer}`, {
      method: "PUT",
      body: fd,
    });
  },

  clearLayer: (id: string, layer: LayerName) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/layers/${layer}`, {
      method: "DELETE",
    }),

  bgDepthUrl: (id: string, cacheBust?: string | number) =>
    resolveApiUrl(`/api/projects/${id}/depth/bg${cacheBust !== undefined ? `?v=${cacheBust}` : ""}`),

  fusionPreview: async (
    id: string,
    payload?:
      | FusionSettings
      | {
          fusion?: FusionSettings;
          transform?: ProjectState["transform"];
          global_effects?: ProjectState["global_effects"];
        }
  ): Promise<Blob> => {
    const res = await fetch(resolveApiUrl(`/api/projects/${id}/fusion/preview`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload ? JSON.stringify(payload) : undefined,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.blob();
  },

  fusionAutoLight: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/fusion/auto-light`, {
      method: "POST",
    }),

  fusionAiRelight: (id: string) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/fusion/ai-relight`, {
      method: "POST",
    }),

  exportProject: (id: string, req: ExportRequestLike) =>
    jsonFetch<{ ok: boolean; filename: string; path: string; url: string }>(
      `/api/projects/${id}/export`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      }
    ),

  inspectPsd: (id: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<PsdInspectResponse>(`/api/projects/${id}/psd/inspect`, {
      method: "POST",
      body: fd,
    });
  },

  importPsd: (id: string, payload: PsdImportPayload) =>
    jsonFetch<ProjectState>(`/api/projects/${id}/psd/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  exportPsd: (id: string, req: PsdExportPayload) =>
    jsonFetch<{
      ok: boolean;
      filename: string;
      path: string;
      url: string;
      layer_count: number;
    }>(`/api/projects/${id}/export/psd`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }),

  revealExport: (id: string, filename?: string) =>
    jsonFetch<{ ok: boolean; path: string }>(`/api/projects/${id}/exports/reveal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    }),

  saveCutoutLocal: (id: string) =>
    jsonFetch<{ ok: boolean; filename: string; path: string }>(
      `/api/projects/${id}/cutout/save-local`,
      { method: "POST" }
    ),

  revealCutouts: (filename?: string) =>
    jsonFetch<{ ok: boolean; path: string }>("/api/cutouts/reveal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    }),

  downloadBlobUrl: async (url: string, filename: string) => {
    const res = await fetch(resolveApiUrl(url));
    if (!res.ok) throw new Error(`下载失败 (HTTP ${res.status})`);
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
  },

  fileUrl: (id: string, relPath: string, cacheBust?: string | number) =>
    resolveApiUrl(
      `/api/projects/${id}/files/${relPath}${cacheBust !== undefined ? `?v=${cacheBust}` : ""}`
    ),
};
