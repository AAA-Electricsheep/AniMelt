import { create } from "zustand";
import type { AtomicToolId, ViewMode } from "../tools/types";
import type {
  AtmosphereEffects,
  BBox,
  CharacterTransform,
  ColorGrading,
  FusionSettings,
  GlobalEffects,
  HealthInfo,
  MattingSettings,
  PoseGuideState,
  ProjectState,
  PsdInspectResponse,
  ToolMode,
} from "../types_ext";

export interface LastExportInfo {
  filename: string;
  url: string;
  path: string;
}

export interface BrushSettings {
  size: number;
  hardness: number; // 0..1
  opacity: number; // 0.05..1
  shadowColor: string;
  rimColor: string;
  contactColor: string;
  lassoFeather: number; // 0..2px
  wandTolerance: number; // 1..120
}

export interface BBoxPreset {
  id: string;
  label: string;
  w: number;
  h: number;
}

export const BBOX_PRESETS: BBoxPreset[] = [
  { id: "free", label: "自由", w: 0, h: 0 },
  { id: "832x1216", label: "全身 2:3", w: 832, h: 1216 },
  { id: "768x1344", label: "竖幅 9:16", w: 768, h: 1344 },
  { id: "896x1152", label: "半身 3:4", w: 896, h: 1152 },
  { id: "1024x1024", label: "方图 1:1", w: 1024, h: 1024 },
  { id: "1152x896", label: "横幅 4:3", w: 1152, h: 896 },
  { id: "1344x768", label: "宽屏 16:9", w: 1344, h: 768 },
];

export type WorkflowStep = "source" | "cutout" | "grade" | "export";
export type SourceMode = "upload" | "ai";

export const STEP_TOOLS: Record<WorkflowStep, ToolMode[]> = {
  source: ["bbox"],
  cutout: ["move", "magic_wand", "matting_erase", "matting_restore", "sam_occlude", "brush_erase", "brush_restore"],
  grade: [],
  export: [],
};

const RECENT_TOOLS_KEY = "animelt.recent_tools";
const MAX_RECENT_TOOLS = 6;
const VALID_ATOMIC_TOOLS = new Set<string>([
  "matting",
  "upscale",
  "normal_relight",
  "contact_shadow",
  "depth",
  "sam",
  "film_grade",
]);

function loadRecentTools(): AtomicToolId[] {
  try {
    const raw = window.localStorage.getItem(RECENT_TOOLS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? (parsed.filter((id) => typeof id === "string" && VALID_ATOMIC_TOOLS.has(id)) as AtomicToolId[]).slice(
          0,
          MAX_RECENT_TOOLS
        )
      : [];
  } catch {
    return [];
  }
}

function saveRecentTools(ids: AtomicToolId[]): void {
  try {
    window.localStorage.setItem(RECENT_TOOLS_KEY, JSON.stringify(ids.slice(0, MAX_RECENT_TOOLS)));
  } catch {
    // ignore storage errors
  }
}

interface WorkbenchStore {
  viewMode: ViewMode;
  activeToolId: AtomicToolId | null;
  recentToolIds: AtomicToolId[];
  pendingPasteFile: File | null;
  scratchProject: ProjectState | null;
  lastWorkbenchProjectId: string | null;

  health: HealthInfo | null;
  projects: ProjectState[];
  project: ProjectState | null;
  step: WorkflowStep;
  sourceMode: SourceMode;
  tool: ToolMode;
  brush: BrushSettings;
  showMaskOverlay: boolean;
  showBBox: boolean;
  valueCheckMode: boolean;
  compareRawMode: boolean;
  transformLocked: boolean;
  transformDirtyForFusion: boolean;
  lightDragEnabled: boolean;
  bboxPresetId: string;
  samMode: "sam" | "quick";
  occlusionReloadTick: number;
  busyText: string | null;
  toast: { type: "info" | "error" | "success"; text: string } | null;
  lastExportByProject: Record<string, LastExportInfo>;
  pendingPsd: PsdInspectResponse | null;

  setViewMode: (m: ViewMode) => void;
  openHub: () => void;
  openTool: (id: AtomicToolId) => void;
  openWorkbench: () => void;
  setPendingPasteFile: (file: File | null) => void;
  setScratchProject: (p: ProjectState | null) => void;
  setLastWorkbenchProjectId: (id: string | null) => void;

  setHealth: (h: HealthInfo) => void;
  setProjects: (list: ProjectState[]) => void;
  setProject: (p: ProjectState | null) => void;
  setStep: (s: WorkflowStep) => void;
  setSourceMode: (m: SourceMode) => void;
  setTool: (t: ToolMode) => void;
  updateBrush: (patch: Partial<BrushSettings>) => void;
  setShowMaskOverlay: (v: boolean) => void;
  setShowBBox: (v: boolean) => void;
  setValueCheckMode: (v: boolean) => void;
  setCompareRawMode: (v: boolean) => void;
  setTransformLocked: (v: boolean) => void;
  setTransformDirtyForFusion: (v: boolean) => void;
  setLightDragEnabled: (v: boolean) => void;
  setBBoxPresetId: (id: string) => void;
  setSamMode: (m: "sam" | "quick") => void;
  bumpOcclusionReload: () => void;
  setBusy: (text: string | null) => void;
  notify: (type: "info" | "error" | "success", text: string) => void;
  setLastExport: (projectId: string, info: LastExportInfo | null) => void;
  setPendingPsd: (info: PsdInspectResponse | null) => void;

  // Local optimistic state updates (synced to backend via debounce)
  updateTransform: (patch: Partial<CharacterTransform>) => void;
  updateBBox: (bbox: BBox | null) => void;
  updatePoseGuide: (patch: Partial<PoseGuideState>) => void;
  updateMatting: (patch: Partial<MattingSettings>) => void;
  updateFusion: (patch: Partial<FusionSettings>) => void;
  updateColorGrading: (patch: Partial<ColorGrading>) => void;
  updateGlobalEffects: (patch: Partial<GlobalEffects>) => void;
  updateAtmosphere: (patch: Partial<AtmosphereEffects>) => void;
}

export const useWorkbenchStore = create<WorkbenchStore>((set) => ({
  viewMode: "hub",
  activeToolId: null,
  recentToolIds: typeof window !== "undefined" ? loadRecentTools() : [],
  pendingPasteFile: null,
  scratchProject: null,
  lastWorkbenchProjectId: null,

  health: null,
  projects: [],
  project: null,
  step: "source",
  sourceMode: "upload",
  tool: "move",
  brush: {
    size: 48,
    hardness: 0.4,
    opacity: 0.28,
    shadowColor: "#2b2024",
    rimColor: "#ffe7c2",
    contactColor: "#141016",
    lassoFeather: 1.0,
    wandTolerance: 24,
  },
  showMaskOverlay: false,
  showBBox: false,
  valueCheckMode: false,
  compareRawMode: false,
  transformLocked: false,
  transformDirtyForFusion: false,
  lightDragEnabled: false,
  bboxPresetId: "832x1216",
  samMode: "sam",
  occlusionReloadTick: 0,
  busyText: null,
  toast: null,
  lastExportByProject: {},
  pendingPsd: null,

  setViewMode: (viewMode) => set({ viewMode }),
  openHub: () => set({ viewMode: "hub", showMaskOverlay: false, showBBox: false }),
  openTool: (id) =>
    set((s) => {
      const nextRecent = [id, ...s.recentToolIds.filter((x) => x !== id)].slice(0, MAX_RECENT_TOOLS);
      saveRecentTools(nextRecent);
      return {
        viewMode: "tool",
        activeToolId: id,
        recentToolIds: nextRecent,
      };
    }),
  openWorkbench: () => set({ viewMode: "workbench", activeToolId: null }),
  setPendingPasteFile: (pendingPasteFile) => set({ pendingPasteFile }),
  setScratchProject: (scratchProject) => set({ scratchProject }),
  setLastWorkbenchProjectId: (lastWorkbenchProjectId) => set({ lastWorkbenchProjectId }),

  setHealth: (health) => set({ health }),
  setProjects: (projects) => set({ projects }),
  setProject: (project) =>
    set((s) => {
      const isSwitchingProject = project !== null && s.project?.id !== project.id;
      const bgCleared = project !== null && !project.bg_filename;
      const charCleared = project !== null && !project.has_cutout;
      const nextExports =
        bgCleared && project && s.lastExportByProject[project.id]
          ? (() => {
              const copy = { ...s.lastExportByProject };
              delete copy[project.id];
              return copy;
            })()
          : s.lastExportByProject;
      return {
        project,
        lastExportByProject: nextExports,
        ...(isSwitchingProject || bgCleared || charCleared
          ? {
              compareRawMode: false,
              showMaskOverlay: false,
              transformDirtyForFusion: false,
              ...(isSwitchingProject || bgCleared ? { valueCheckMode: false } : {}),
            }
          : {}),
        brush: project
          ? {
              ...s.brush,
              shadowColor: project.ambient_sample?.shadow_color || s.brush.shadowColor,
              rimColor: project.ambient_sample?.rim_color || s.brush.rimColor,
            }
          : s.brush,
      };
    }),
  setStep: (step) =>
    set((s) => {
      const allowed = STEP_TOOLS[step];
      const nextTool =
        allowed.length === 0
          ? "move"
          : step === "source" && s.sourceMode === "upload"
          ? "move"
          : allowed.includes(s.tool)
          ? s.tool
          : allowed[0];
      return {
        step,
        tool: nextTool,
        lightDragEnabled: step === "grade" ? s.lightDragEnabled : false,
        transformDirtyForFusion: step === "grade" ? false : s.transformDirtyForFusion,
        showMaskOverlay: step === "cutout" ? s.showMaskOverlay : false,
      };
    }),
  setSourceMode: (sourceMode) =>
    set((s) => ({
      sourceMode,
      tool: s.step === "source" ? (sourceMode === "ai" ? "bbox" : "move") : s.tool,
    })),
  setTool: (tool) => set({ tool }),
  updateBrush: (patch) => set((s) => ({ brush: { ...s.brush, ...patch } })),
  setShowMaskOverlay: (showMaskOverlay) => set({ showMaskOverlay }),
  setShowBBox: (showBBox) => set({ showBBox }),
  setValueCheckMode: (valueCheckMode) => set({ valueCheckMode }),
  setCompareRawMode: (compareRawMode) => set({ compareRawMode }),
  setTransformLocked: (transformLocked) =>
    set((s) => ({
      transformLocked,
      transformDirtyForFusion: transformLocked ? false : s.transformDirtyForFusion,
    })),
  setTransformDirtyForFusion: (transformDirtyForFusion) => set({ transformDirtyForFusion }),
  setLightDragEnabled: (lightDragEnabled) => set({ lightDragEnabled }),
  setBBoxPresetId: (bboxPresetId) => set({ bboxPresetId }),
  setSamMode: (samMode) => set({ samMode }),
  bumpOcclusionReload: () =>
    set((s) => ({ occlusionReloadTick: s.occlusionReloadTick + 1 })),
  setBusy: (busyText) => set({ busyText }),
  notify: (type, text) => {
    set({ toast: { type, text } });
    setTimeout(() => {
      set((s) => (s.toast?.text === text ? { toast: null } : s));
    }, 3600);
  },
  setLastExport: (projectId, info) =>
    set((s) => {
      const next = { ...s.lastExportByProject };
      if (info) next[projectId] = info;
      else delete next[projectId];
      return { lastExportByProject: next };
    }),
  setPendingPsd: (pendingPsd) => set({ pendingPsd }),

  updateTransform: (patch) =>
    set((s) => {
      if (!s.project) return s;
      const moved2D =
        patch.cx !== undefined ||
        patch.cy !== undefined ||
        patch.scale !== undefined ||
        patch.rotation !== undefined ||
        patch.flip_x !== undefined;
      return {
        project: {
          ...s.project,
          transform: { ...s.project.transform, ...patch },
        },
        ...(moved2D && !s.transformLocked ? { transformDirtyForFusion: true } : {}),
      };
    }),

  updateBBox: (bbox) =>
    set((s) => (s.project ? { project: { ...s.project, bbox } } : s)),

  updatePoseGuide: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              pose_guide: { ...s.project.pose_guide, ...patch },
            },
          }
        : s
    ),

  updateMatting: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              matting: { ...s.project.matting, ...patch },
            },
          }
        : s
    ),

  updateFusion: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              fusion: { ...s.project.fusion, ...patch },
            },
          }
        : s
    ),

  updateColorGrading: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              color_grading: { ...s.project.color_grading, ...patch },
            },
          }
        : s
    ),

  updateGlobalEffects: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              global_effects: { ...s.project.global_effects, ...patch },
            },
          }
        : s
    ),

  updateAtmosphere: (patch) =>
    set((s) =>
      s.project
        ? {
            project: {
              ...s.project,
              atmosphere: { ...s.project.atmosphere, ...patch },
            },
          }
        : s
    ),
}));
