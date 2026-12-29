import React, { useCallback, useEffect, useRef, useState } from "react";
import { ImagePlus } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../api";
import { applyColorGradingToImageData } from "../canvas/colorGrading";
import { hexToRgb, loadImage, renderWorkbenchScene } from "../canvas/sceneRenderer";
import {
  BBOX_PRESETS,
  useWorkbenchStore,
  type BBoxPreset,
} from "../store/useWorkbenchStore";
import type { LayerName, ProjectState, SamPoint } from "../types";
import { CanvasFloatingBar } from "./canvas/CanvasFloatingBar";
import { CanvasModeDock } from "./canvas/CanvasModeDock";
import { CanvasStatusBar } from "./canvas/CanvasStatusBar";
import { StandaloneCutoutEditor } from "./canvas/StandaloneCutoutEditor";

export interface CanvasActions {
  undo: () => void;
  clearLayer: (layer: LayerName) => Promise<void>;
  fitView: () => void;
  flushDirtyLayers: () => Promise<void>;
}

interface Props {
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onPersistPatch: (patch: Partial<ProjectState>) => void;
}

interface UndoEntry {
  layer: LayerName;
  snapshot: ImageData;
}

const BRUSH_TOOLS = new Set([
  "matting_erase",
  "matting_restore",
  "brush_erase",
  "brush_restore",
  "brush_shadow",
  "brush_rim",
  "brush_contact",
]);

export const CanvasWorkspace: React.FC<Props> = ({ actionsRef, onPersistPatch }) => {
  const {
    viewMode,
    activeToolId,
    project,
    step,
    sourceMode,
    tool,
    brush,
    showMaskOverlay,
    showBBox,
    valueCheckMode,
    compareRawMode,
    transformLocked,
    transformDirtyForFusion,
    lightDragEnabled,
    bboxPresetId,
    samMode,
    occlusionReloadTick,
    setProject,
    setValueCheckMode,
    setBBoxPresetId,
    bumpOcclusionReload,
    setBusy,
    notify,
    updateTransform,
    updateBBox,
    updatePoseGuide,
    updateFusion,
  } = useWorkbenchStore(
    useShallow((s) => ({
      viewMode: s.viewMode,
      activeToolId: s.activeToolId,
      project: s.project,
      step: s.step,
      sourceMode: s.sourceMode,
      tool: s.tool,
      brush: s.brush,
      showMaskOverlay: s.showMaskOverlay,
      showBBox: s.showBBox,
      valueCheckMode: s.valueCheckMode,
      compareRawMode: s.compareRawMode,
      transformLocked: s.transformLocked,
      transformDirtyForFusion: s.transformDirtyForFusion,
      lightDragEnabled: s.lightDragEnabled,
      bboxPresetId: s.bboxPresetId,
      samMode: s.samMode,
      occlusionReloadTick: s.occlusionReloadTick,
      setProject: s.setProject,
      setValueCheckMode: s.setValueCheckMode,
      setBBoxPresetId: s.setBBoxPresetId,
      bumpOcclusionReload: s.bumpOcclusionReload,
      setBusy: s.setBusy,
      notify: s.notify,
      updateTransform: s.updateTransform,
      updateBBox: s.updateBBox,
      updatePoseGuide: s.updatePoseGuide,
      updateFusion: s.updateFusion,
    }))
  );

  const containerRef = useRef<HTMLDivElement>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement>(null);

  // Loaded images & offscreen caches
  const bgImgRef = useRef<HTMLImageElement | null>(null);
  const cutoutImgRef = useRef<HTMLImageElement | null>(null);
  const poseMannequinImgRef = useRef<HTMLImageElement | null>(null);
  const gradedCutoutCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fusionPreviewImgRef = useRef<HTMLImageElement | null>(null);
  const fusionReqSeqRef = useRef(0);
  const [fusionLoading, setFusionLoading] = useState(false);
  const bgDepthDataRef = useRef<{ key: string; w: number; h: number; lum: Uint8Array } | null>(null);
  const depthMaskCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Offscreen layer canvases (at preview image dimensions)
  const occlusionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const shadowCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rimCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const contactCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const charGroupCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Viewport transform
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [samPoints, setSamPoints] = useState<SamPoint[]>([]);
  const [cutoutLoadedTick, setCutoutLoadedTick] = useState(0);
  const [renderTick, setRenderTick] = useState(0);

  // High-frequency pointer state kept in refs to avoid React re-renders on mousemove
  const cursorImgPosRef = useRef<{ x: number; y: number } | null>(null);
  const rafIdRef = useRef<number | null>(null);

  // Interaction refs
  const isSpaceDownRef = useRef(false);
  const dragModeRef = useRef<
    "none" | "pan" | "move" | "bbox" | "bbox_move" | "pose_move" | "paint" | "light" | "matting_restore"
  >("none");
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0, cx: 0, cy: 0 });
  const lastPaintPosRef = useRef<{ x: number; y: number } | null>(null);
  const mattingStrokePtsRef = useRef<Array<{ x: number; y: number }>>([]);
  const undoStackRef = useRef<UndoEntry[]>([]);
  const dirtyLayersRef = useRef<Set<LayerName>>(new Set());
  const uploadTimerRef = useRef<number | null>(null);
  const userAdjustedViewRef = useRef(false);

  const getLayerCanvas = useCallback((name: LayerName): HTMLCanvasElement | null => {
    switch (name) {
      case "occlusion":
        return occlusionCanvasRef.current;
      case "paint_shadow":
        return shadowCanvasRef.current;
      case "paint_rim":
        return rimCanvasRef.current;
      case "contact_shadow":
        return contactCanvasRef.current;
    }
  }, []);

  const ensureLayerCanvases = useCallback((w: number, h: number) => {
    const make = (fillWhite: boolean) => {
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      if (fillWhite) {
        const ctx = c.getContext("2d")!;
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
      }
      return c;
    };
    occlusionCanvasRef.current = make(true);
    shadowCanvasRef.current = make(false);
    rimCanvasRef.current = make(false);
    contactCanvasRef.current = make(false);
    charGroupCanvasRef.current = make(false);
    workCanvasRef.current = make(false);
    scratchCanvasRef.current = make(false);
  }, []);

  const fitView = useCallback(() => {
    const container = containerRef.current;
    const bg = bgImgRef.current;
    if (!container || !bg) return;
    const rect = container.getBoundingClientRect();
    const pad = 56;
    const scale = Math.min((rect.width - pad) / bg.width, (rect.height - pad) / bg.height, 1.5);
    setZoom(Math.max(0.05, scale));
    setPan({
      x: (rect.width - bg.width * scale) / 2,
      y: (rect.height - bg.height * scale) / 2,
    });
    userAdjustedViewRef.current = false;
  }, []);

  const uploadLayerCanvas = useCallback(
    async (projectId: string, layer: LayerName) => {
      const c = getLayerCanvas(layer);
      if (!c) return;
      const blob = await new Promise<Blob | null>((resolve) =>
        c.toBlob((b) => resolve(b), "image/png")
      );
      if (!blob) return;
      await api.uploadLayer(projectId, layer, blob);
    },
    [getLayerCanvas]
  );

  const uploadOcclusionAsGrayscale = useCallback(async () => {
    if (!project || !occlusionCanvasRef.current) return;
    const src = occlusionCanvasRef.current;
    const tmp = document.createElement("canvas");
    tmp.width = src.width;
    tmp.height = src.height;
    const tctx = tmp.getContext("2d")!;
    tctx.fillStyle = "#000000";
    tctx.fillRect(0, 0, tmp.width, tmp.height);
    tctx.drawImage(src, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) =>
      tmp.toBlob((b) => resolve(b), "image/png")
    );
    if (blob) {
      await api.uploadLayer(project.id, "occlusion", blob);
    }
  }, [project]);

  const flushDirtyLayers = useCallback(async () => {
    if (!project) return;
    const layers = Array.from(dirtyLayersRef.current);
    dirtyLayersRef.current.clear();
    for (const l of layers) {
      if (l === "occlusion") {
        await uploadOcclusionAsGrayscale();
      } else {
        await uploadLayerCanvas(project.id, l);
      }
    }
  }, [project, uploadLayerCanvas, uploadOcclusionAsGrayscale]);

  const scheduleLayerUpload = useCallback(
    (layer: LayerName) => {
      dirtyLayersRef.current.add(layer);
      if (uploadTimerRef.current) window.clearTimeout(uploadTimerRef.current);
      uploadTimerRef.current = window.setTimeout(() => {
        flushDirtyLayers().catch(console.error);
      }, 650);
    },
    [flushDirtyLayers]
  );

  // Load background & saved mask layers
  useEffect(() => {
    let cancelled = false;
    fusionPreviewImgRef.current = null;
    bgDepthDataRef.current = null;
    depthMaskCanvasRef.current = null;
    if (!project || !project.bg_filename) {
      if (uploadTimerRef.current) {
        window.clearTimeout(uploadTimerRef.current);
        uploadTimerRef.current = null;
      }
      bgImgRef.current = null;
      cutoutImgRef.current = null;
      gradedCutoutCanvasRef.current = null;
      poseMannequinImgRef.current = null;
      fusionPreviewImgRef.current = null;
      bgDepthDataRef.current = null;
      depthMaskCanvasRef.current = null;
      undoStackRef.current = [];
      dirtyLayersRef.current.clear();
      setSamPoints([]);
      setRenderTick((t) => t + 1);
      return;
    }

    (async () => {
      try {
        const bgUrl = api.fileUrl(
          project.id,
          "assets/bg_preview.jpg",
          `${project.updated_at}_${Date.now()}`
        );
        const bgImg = await loadImage(bgUrl);
        if (cancelled) return;
        bgImgRef.current = bgImg;
        ensureLayerCanvases(bgImg.width, bgImg.height);
        undoStackRef.current = [];
        dirtyLayersRef.current.clear();

        const layerFlags: Array<[LayerName, boolean]> = [
          ["occlusion", project.has_occlusion_mask],
          ["paint_shadow", project.has_paint_shadow],
          ["paint_rim", project.has_paint_rim],
          ["contact_shadow", project.has_contact_shadow],
        ];
        await Promise.all(
          layerFlags.map(async ([name, exists]) => {
            if (!exists) return;
            try {
              const img = await loadImage(
                api.fileUrl(project.id, `masks/${name}.png`, project.updated_at)
              );
              if (cancelled) return;
              const c = getLayerCanvas(name);
              if (c) {
                const ctx = c.getContext("2d")!;
                ctx.clearRect(0, 0, c.width, c.height);
                ctx.drawImage(img, 0, 0, c.width, c.height);
                if (name === "occlusion") {
                  const imgData = ctx.getImageData(0, 0, c.width, c.height);
                  const d = imgData.data;
                  for (let i = 0; i < d.length; i += 4) {
                    const lum = d[i];
                    d[i] = 255;
                    d[i + 1] = 255;
                    d[i + 2] = 255;
                    d[i + 3] = lum;
                  }
                  ctx.putImageData(imgData, 0, 0);
                }
              }
            } catch {
              // ignore missing layer
            }
          })
        );

        if (!cancelled) {
          fitView();
          setRenderTick((t) => t + 1);
        }
      } catch (err) {
        console.error(err);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [project?.id, project?.bg_filename, ensureLayerCanvases, fitView, getLayerCanvas]);

  // Reload occlusion mask when SAM commits a new mask
  useEffect(() => {
    if (!project || !project.has_occlusion_mask || occlusionReloadTick === 0) return;
    let cancelled = false;
    (async () => {
      try {
        const img = await loadImage(
          api.fileUrl(
            project.id,
            "masks/occlusion.png",
            `${project.updated_at}_${occlusionReloadTick}`
          )
        );
        if (cancelled) return;
        const c = occlusionCanvasRef.current;
        if (!c) return;
        const ctx = c.getContext("2d")!;
        ctx.clearRect(0, 0, c.width, c.height);
        ctx.drawImage(img, 0, 0, c.width, c.height);
        const imgData = ctx.getImageData(0, 0, c.width, c.height);
        const d = imgData.data;
        for (let i = 0; i < d.length; i += 4) {
          const lum = d[i];
          d[i] = 255;
          d[i + 1] = 255;
          d[i + 2] = 255;
          d[i + 3] = lum;
        }
        ctx.putImageData(imgData, 0, 0);
        setRenderTick((t) => t + 1);
      } catch (err) {
        console.error(err);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [project?.id, project?.has_occlusion_mask, occlusionReloadTick]);

  // Load pose mannequin image when Step 1 AI pose_guide is enabled
  useEffect(() => {
    let cancelled = false;
    const pg = project?.pose_guide;
    if (!pg?.enabled || !pg.pose_id) {
      poseMannequinImgRef.current = null;
      setRenderTick((t) => t + 1);
      return;
    }
    (async () => {
      try {
        const img = await loadImage(api.poseAssetUrl(pg.pose_id, "mannequin.png"));
        if (cancelled) return;
        poseMannequinImgRef.current = img;
        setRenderTick((t) => t + 1);
      } catch (err) {
        console.error(err);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [project?.pose_guide?.enabled, project?.pose_guide?.pose_id]);

  // Load character cutout
  useEffect(() => {
    let cancelled = false;
    fusionPreviewImgRef.current = null;
    if (!project || !project.has_cutout) {
      if (uploadTimerRef.current) {
        window.clearTimeout(uploadTimerRef.current);
        uploadTimerRef.current = null;
      }
      cutoutImgRef.current = null;
      gradedCutoutCanvasRef.current = null;
      fusionPreviewImgRef.current = null;
      depthMaskCanvasRef.current = null;
      const bg = bgImgRef.current;
      if (bg) {
        ensureLayerCanvases(bg.width, bg.height);
        undoStackRef.current = [];
        dirtyLayersRef.current.clear();
      }
      setSamPoints([]);
      setRenderTick((t) => t + 1);
      return;
    }
    (async () => {
      try {
        const url = api.fileUrl(
          project.id,
          "assets/char_cutout.png",
          `${project.cutout_version}_${Date.now()}`
        );
        const img = await loadImage(url);
        if (cancelled) return;
        cutoutImgRef.current = img;
        setCutoutLoadedTick((t) => t + 1);
      } catch (err) {
        console.error(err);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [project?.id, project?.has_cutout, project?.cutout_version, ensureLayerCanvases]);

  // Recompute pixel-graded character canvas
  useEffect(() => {
    const img = cutoutImgRef.current;
    if (!img || !project) {
      gradedCutoutCanvasRef.current = null;
      return;
    }
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(img, 0, 0);
    const idata = ctx.getImageData(0, 0, c.width, c.height);
    applyColorGradingToImageData(idata, project.color_grading);
    ctx.putImageData(idata, 0, 0);
    gradedCutoutCanvasRef.current = c;
    setRenderTick((t) => t + 1);
  }, [
    project?.cutout_version,
    project?.has_cutout,
    project?.color_grading.exposure,
    project?.color_grading.black_lift,
    project?.color_grading.saturation,
    project?.color_grading.temperature,
    project?.color_grading.tint,
    cutoutLoadedTick,
  ]);

  // Load Depth V2 background depth map for 60fps Step 2 preview
  useEffect(() => {
    const bg = bgImgRef.current;
    if (!project || !project.bg_filename || !project.fusion?.depth_occlude_enabled || !bg) {
      return;
    }
    const cacheKey = `${project.id}:${project.bg_filename}`;
    const rebuildDepthMask = (lum: Uint8Array, w: number, h: number, z: number) => {
      let c = depthMaskCanvasRef.current;
      if (!c || c.width !== w || c.height !== h) {
        c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        depthMaskCanvasRef.current = c;
      }
      const ctx = c.getContext("2d")!;
      const idata = ctx.createImageData(w, h);
      const d = idata.data;
      const band = 0.045;
      const inv2Band = 1 / (2 * band);
      for (let i = 0; i < lum.length; i++) {
        const bgD = lum[i] / 255;
        let vis = (z - bgD + band) * inv2Band;
        if (vis < 0) vis = 0;
        else if (vis > 1) vis = 1;
        const p = i * 4;
        d[p] = 255;
        d[p + 1] = 255;
        d[p + 2] = 255;
        d[p + 3] = Math.round(vis * 255);
      }
      ctx.putImageData(idata, 0, 0);
      setRenderTick((t) => t + 1);
    };

    if (bgDepthDataRef.current && bgDepthDataRef.current.key === cacheKey) {
      rebuildDepthMask(
        bgDepthDataRef.current.lum,
        bgDepthDataRef.current.w,
        bgDepthDataRef.current.h,
        project.fusion.char_depth_z
      );
      return;
    }

    let cancelled = false;
    (async () => {
      try {
        setBusy("正在估算实景深度图 (Depth V2)...");
        const img = await loadImage(api.bgDepthUrl(project.id, project.bg_filename || ""));
        if (cancelled) return;
        const tmp = document.createElement("canvas");
        tmp.width = bg.width;
        tmp.height = bg.height;
        const tctx = tmp.getContext("2d")!;
        tctx.drawImage(img, 0, 0, bg.width, bg.height);
        const rgba = tctx.getImageData(0, 0, bg.width, bg.height).data;
        const lum = new Uint8Array(bg.width * bg.height);
        for (let i = 0; i < lum.length; i++) {
          lum[i] = rgba[i * 4];
        }
        bgDepthDataRef.current = { key: cacheKey, w: bg.width, h: bg.height, lum };
        rebuildDepthMask(lum, bg.width, bg.height, project.fusion.char_depth_z);
      } catch (err) {
        notify("error", `深度图计算失败: ${(err as Error).message}`);
      } finally {
        if (!cancelled) setBusy(null);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    project?.id,
    project?.bg_filename,
    project?.fusion?.depth_occlude_enabled,
    project?.fusion?.char_depth_z,
    setBusy,
    notify,
  ]);

  // Fetch WYSIWYG backend fusion preview in Step 3 & Step 4
  // Pause backend relighting while user is freely repositioning the character;
  // immediately switch to 60fps frontend live canvas and recompute once locked.
  useEffect(() => {
    if (transformDirtyForFusion) {
      if (fusionPreviewImgRef.current !== null) {
        fusionPreviewImgRef.current = null;
        setRenderTick((t) => t + 1);
      }
      fusionReqSeqRef.current += 1;
      setFusionLoading(false);
      return;
    }
    if (
      !project ||
      !project.bg_filename ||
      !project.has_cutout ||
      !project.fusion?.enabled ||
      (step !== "grade" && step !== "export")
    ) {
      return;
    }
    const seq = ++fusionReqSeqRef.current;
    const timer = window.setTimeout(async () => {
      try {
        setFusionLoading(true);
        const cur = useWorkbenchStore.getState().project;
        if (!cur || cur.id !== project.id) return;
        const blob = await api.fusionPreview(cur.id, {
          fusion: cur.fusion,
          transform: cur.transform,
          global_effects: cur.global_effects,
        });
        if (seq !== fusionReqSeqRef.current) return;
        const url = URL.createObjectURL(blob);
        try {
          const img = await loadImage(url);
          if (seq !== fusionReqSeqRef.current) return;
          fusionPreviewImgRef.current = img;
          setRenderTick((t) => t + 1);
        } finally {
          URL.revokeObjectURL(url);
        }
      } catch (err) {
        console.error("Fusion preview failed:", err);
      } finally {
        if (seq === fusionReqSeqRef.current) {
          setFusionLoading(false);
        }
      }
    }, 150);
    return () => window.clearTimeout(timer);
  }, [
    step,
    transformLocked,
    transformDirtyForFusion,
    project?.id,
    project?.bg_filename,
    project?.has_cutout,
    project?.cutout_version,
    project?.transform.cx,
    project?.transform.cy,
    project?.transform.scale,
    project?.transform.rotation,
    project?.transform.flip_x,
    project?.transform.yaw,
    project?.transform.pitch,
    project?.fusion?.enabled,
    project?.fusion?.strength,
    project?.fusion?.light_mode,
    project?.fusion?.preserve_original_lighting,
    project?.fusion?.light_x,
    project?.fusion?.light_y,
    project?.fusion?.light_z,
    project?.fusion?.light_strength,
    project?.fusion?.light_hardness,
    project?.fusion?.light_warmth,
    project?.fusion?.self_shadow,
    project?.fusion?.use_dsine_normal,
    project?.fusion?.chroma_protect,
    project?.fusion?.light_wrap,
    project?.fusion?.shadow_mode,
    project?.fusion?.shadow_opacity,
    project?.fusion?.depth_occlude_enabled,
    project?.fusion?.char_depth_z,
    project?.fusion?.ai_relight_enabled,
    project?.fusion?.ai_relight_strength,
    project?.fusion?.has_ai_relight_cache,
    project?.fusion?.noise_match,
    project?.fusion?.glass_reflection,
    project?.fusion?.dof_blur,
    project?.fusion?.bloom_strength,
    project?.fusion?.film_preset,
    project?.fusion?.film_strength,
    project?.global_effects.vignette_strength,
    occlusionReloadTick,
  ]);

  const renderScene = useCallback(() => {
    const canvas = displayCanvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    renderWorkbenchScene({
      displayCanvas: canvas,
      container,
      bg: bgImgRef.current,
      cutoutImg: cutoutImgRef.current,
      poseMannequinImg: poseMannequinImgRef.current,
      gradedCutout: gradedCutoutCanvasRef.current,
      fusionPreviewImg: fusionPreviewImgRef.current,
      depthMaskCanvas: depthMaskCanvasRef.current,
      occlusionCanvas: occlusionCanvasRef.current,
      shadowCanvas: shadowCanvasRef.current,
      rimCanvas: rimCanvasRef.current,
      contactCanvas: contactCanvasRef.current,
      charGroupCanvas: charGroupCanvasRef.current,
      workCanvas: workCanvasRef.current,
      scratchCanvas: scratchCanvasRef.current,
      project,
      step,
      sourceMode,
      tool,
      brushSize: brush.size,
      zoom,
      pan,
      showMaskOverlay,
      showBBox,
      valueCheckMode,
      compareRawMode,
      samPoints,
      cursorImgPos: cursorImgPosRef.current,
      mattingStrokePts: mattingStrokePtsRef.current,
    });
  }, [
    project,
    step,
    sourceMode,
    tool,
    brush.size,
    zoom,
    pan,
    showMaskOverlay,
    showBBox,
    valueCheckMode,
    compareRawMode,
    samPoints,
  ]);

  const scheduleCanvasDraw = useCallback(() => {
    if (rafIdRef.current !== null) return;
    rafIdRef.current = window.requestAnimationFrame(() => {
      rafIdRef.current = null;
      renderScene();
    });
  }, [renderScene]);

  useEffect(() => {
    renderScene();
  }, [renderScene, renderTick]);

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) window.cancelAnimationFrame(rafIdRef.current);
    };
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (!userAdjustedViewRef.current) fitView();
      renderScene();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [renderScene, fitView]);

  const clientToImage = (clientX: number, clientY: number) => {
    const canvas = displayCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: (clientX - rect.left - pan.x) / zoom,
      y: (clientY - rect.top - pan.y) / zoom,
    };
  };

  const pushUndo = useCallback(
    (layer: LayerName) => {
      const c = getLayerCanvas(layer);
      if (!c) return;
      const ctx = c.getContext("2d")!;
      const snap = ctx.getImageData(0, 0, c.width, c.height);
      undoStackRef.current.push({ layer, snapshot: snap });
      if (undoStackRef.current.length > 25) {
        undoStackRef.current.shift();
      }
    },
    [getLayerCanvas]
  );

  const undo = useCallback(() => {
    const curTool = useWorkbenchStore.getState().tool;
    const curProj = useWorkbenchStore.getState().project;
    if (
      (curTool === "magic_wand" || curTool === "matting_erase" || curTool === "matting_restore") &&
      curProj?.has_cutout
    ) {
      api
        .undoMatting(curProj.id)
        .then((res) => {
          if (res.undone) {
            setProject(res.state);
            notify("info", "已撤销上一步魔棒/抠图修补");
          } else {
            notify("info", "没有可撤销的抠图记录");
          }
        })
        .catch((err) => notify("error", `撤销失败: ${(err as Error).message}`));
      return;
    }

    const entry = undoStackRef.current.pop();
    if (!entry) {
      notify("info", "当前没有可撤销的遮挡画笔记录");
      return;
    }
    const c = getLayerCanvas(entry.layer);
    if (!c) return;
    c.getContext("2d")!.putImageData(entry.snapshot, 0, 0);
    scheduleLayerUpload(entry.layer);
    setRenderTick((t) => t + 1);
  }, [getLayerCanvas, scheduleLayerUpload, setProject, notify]);

  const clearLayer = useCallback(
    async (layer: LayerName) => {
      if (!project) return;
      const c = getLayerCanvas(layer);
      if (c) {
        pushUndo(layer);
        const ctx = c.getContext("2d")!;
        ctx.clearRect(0, 0, c.width, c.height);
        if (layer === "occlusion") {
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, c.width, c.height);
        }
        setRenderTick((t) => t + 1);
      }
      const updated = await api.clearLayer(project.id, layer);
      setProject(updated);
    },
    [project, getLayerCanvas, pushUndo, setProject]
  );

  useEffect(() => {
    actionsRef.current = {
      undo,
      clearLayer,
      fitView,
      flushDirtyLayers,
    };
  }, [actionsRef, undo, clearLayer, fitView, flushDirtyLayers]);

  const paintDab = (
    layer: LayerName,
    x: number,
    y: number,
    mode: "erase_occ" | "restore_occ" | "color",
    colorHex?: string
  ) => {
    const c = getLayerCanvas(layer);
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const r = Math.max(1, brush.size / 2);
    const innerR = r * Math.max(0.01, Math.min(0.98, brush.hardness));

    ctx.save();
    if (mode === "erase_occ") {
      ctx.globalCompositeOperation = "destination-out";
      const grad = ctx.createRadialGradient(x, y, innerR, x, y, r);
      grad.addColorStop(0, `rgba(0,0,0,${brush.opacity})`);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
    } else if (mode === "restore_occ") {
      ctx.globalCompositeOperation = "source-over";
      const grad = ctx.createRadialGradient(x, y, innerR, x, y, r);
      grad.addColorStop(0, `rgba(255,255,255,${brush.opacity})`);
      grad.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = grad;
    } else {
      const [cr, cg, cb] = hexToRgb(colorHex || "#000000");
      ctx.globalCompositeOperation = "source-over";
      const grad = ctx.createRadialGradient(x, y, innerR, x, y, r);
      grad.addColorStop(0, `rgba(${cr},${cg},${cb},${brush.opacity * 0.35})`);
      grad.addColorStop(1, `rgba(${cr},${cg},${cb},0)`);
      ctx.fillStyle = grad;
    }
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const paintStrokeSegment = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const dist = Math.hypot(to.x - from.x, to.y - from.y);
    const stepPx = Math.max(2, brush.size * 0.18);
    const count = Math.max(1, Math.ceil(dist / stepPx));

    let layer: LayerName = "occlusion";
    let mode: "erase_occ" | "restore_occ" | "color" = "erase_occ";
    let colorHex: string | undefined;

    if (tool === "brush_erase") {
      layer = "occlusion";
      mode = "erase_occ";
    } else if (tool === "brush_restore") {
      layer = "occlusion";
      mode = "restore_occ";
    } else if (tool === "brush_shadow") {
      layer = "paint_shadow";
      mode = "color";
      colorHex = brush.shadowColor;
    } else if (tool === "brush_rim") {
      layer = "paint_rim";
      mode = "color";
      colorHex = brush.rimColor;
    } else if (tool === "brush_contact") {
      layer = "contact_shadow";
      mode = "color";
      colorHex = brush.contactColor;
    }

    for (let i = 0; i <= count; i++) {
      const t = i / count;
      paintDab(
        layer,
        from.x + (to.x - from.x) * t,
        from.y + (to.y - from.y) * t,
        mode,
        colorHex
      );
    }
    scheduleCanvasDraw();
  };

  const commitSamPoints = useCallback(async () => {
    if (!project || samPoints.length === 0) return;
    try {
      setBusy(
        samMode === "sam"
          ? "SAM-ViT-Base 正在分割前景遮挡（首次需下载权重）..."
          : "快速边缘分割前景遮挡中..."
      );
      await flushDirtyLayers();
      const res = await api.samPredict(project.id, samPoints, samMode, brush.lassoFeather, true);
      setProject(res.state);
      setSamPoints([]);
      bumpOcclusionReload();
      notify("success", `已自动生成前景遮挡蒙版（覆盖 ${res.selected_pixels} 像素）`);
    } catch (err) {
      notify("error", `SAM 分割失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  }, [
    project,
    samPoints,
    samMode,
    brush.lassoFeather,
    flushDirtyLayers,
    setProject,
    bumpOcclusionReload,
    setBusy,
    notify,
  ]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.code === "Space") {
        isSpaceDownRef.current = true;
      } else if (e.key.toLowerCase() === "v" && !e.ctrlKey && !e.metaKey && !e.altKey) {
        setValueCheckMode(!useWorkbenchStore.getState().valueCheckMode);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
      } else if (e.key === "Enter" && tool === "sam_occlude" && samPoints.length > 0) {
        e.preventDefault();
        commitSamPoints();
      } else if (e.key === "Escape" && tool === "sam_occlude") {
        setSamPoints([]);
      } else if (e.key === "Backspace" && tool === "sam_occlude" && samPoints.length > 0) {
        e.preventDefault();
        setSamPoints((pts) => pts.slice(0, -1));
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") isSpaceDownRef.current = false;
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [undo, tool, samPoints.length, commitSamPoints, setValueCheckMode]);

  const handleMagicWandClick = async (imgPos: { x: number; y: number }) => {
    const bg = bgImgRef.current;
    const chImg = cutoutImgRef.current;
    if (!project || !bg || !chImg) return;

    const { cx, cy, scale, rotation, flip_x } = project.transform;
    const targetH = scale * bg.height;
    const targetW = targetH * (chImg.width / Math.max(1, chImg.height));
    const dx = imgPos.x - cx * bg.width;
    const dy = imgPos.y - cy * bg.height;
    const rad = (-rotation * Math.PI) / 180;
    let lx = dx * Math.cos(rad) - dy * Math.sin(rad);
    const ly = dx * Math.sin(rad) + dy * Math.cos(rad);
    if (flip_x) lx = -lx;

    const u = (lx + targetW / 2) / targetW;
    const v = (ly + targetH / 2) / targetH;
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      notify("info", "请点击角色图像内部的封闭白块区域");
      return;
    }

    try {
      setBusy("魔棒清除封闭白块中...");
      const res = await api.magicWand(project.id, u, v, brush.wandTolerance, 1);
      setProject(res.state);
      notify("success", `已清除 ${res.removed_pixels} 个像素的白底夹缝`);
    } catch (err) {
      notify("error", `魔棒清除失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const applyBBoxPreset = useCallback(
    (preset: BBoxPreset) => {
      setBBoxPresetId(preset.id);
      const bg = bgImgRef.current;
      if (!project || !bg || preset.id === "free") return;

      const ratio = preset.w / preset.h;
      const cur = project.bbox;
      const cx = cur ? cur.x + cur.w / 2 : 0.5;
      const cy = cur ? cur.y + cur.h / 2 : 0.55;
      let bhPx = (cur ? cur.h : 0.65) * bg.height;
      let bwPx = bhPx * ratio;
      if (bwPx > bg.width * 0.92) {
        bwPx = bg.width * 0.92;
        bhPx = bwPx / ratio;
      }
      if (bhPx > bg.height * 0.92) {
        bhPx = bg.height * 0.92;
        bwPx = bhPx * ratio;
      }
      const nw = bwPx / bg.width;
      const nh = bhPx / bg.height;
      const nx = Math.max(0, Math.min(1 - nw, cx - nw / 2));
      const ny = Math.max(0, Math.min(1 - nh, cy - nh / 2));
      const nextBox = { x: nx, y: ny, w: nw, h: nh };
      updateBBox(nextBox);
      onPersistPatch({ bbox: nextBox });
    },
    [project, setBBoxPresetId, updateBBox, onPersistPatch]
  );

  const scaleBBox = useCallback(
    (nextHeightFrac: number) => {
      const bg = bgImgRef.current;
      if (!project || !bg || !project.bbox) return;
      const cur = project.bbox;
      const curRatio = (cur.w * bg.width) / Math.max(1, cur.h * bg.height);
      const cx = cur.x + cur.w / 2;
      const cy = cur.y + cur.h / 2;
      let bhPx = nextHeightFrac * bg.height;
      let bwPx = bhPx * curRatio;
      if (bwPx > bg.width * 0.96) {
        bwPx = bg.width * 0.96;
        bhPx = bwPx / curRatio;
      }
      const nw = bwPx / bg.width;
      const nh = bhPx / bg.height;
      const nx = Math.max(0, Math.min(1 - nw, cx - nw / 2));
      const ny = Math.max(0, Math.min(1 - nh, cy - nh / 2));
      const nextBox = { x: nx, y: ny, w: nw, h: nh };
      updateBBox(nextBox);
      onPersistPatch({ bbox: nextBox });
    },
    [project, updateBBox, onPersistPatch]
  );

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!project || !bgImgRef.current) return;
    const imgPos = clientToImage(e.clientX, e.clientY);

    if (e.button === 1 || isSpaceDownRef.current || e.altKey) {
      userAdjustedViewRef.current = true;
      dragModeRef.current = "pan";
      dragStartRef.current = {
        x: e.clientX,
        y: e.clientY,
        panX: pan.x,
        panY: pan.y,
        cx: 0,
        cy: 0,
      };
      return;
    }

    if (tool === "sam_occlude" && (e.button === 0 || e.button === 2)) {
      const bg = bgImgRef.current;
      const nx = Math.max(0, Math.min(1, imgPos.x / bg.width));
      const ny = Math.max(0, Math.min(1, imgPos.y / bg.height));
      const label: 0 | 1 = e.button === 0 ? 1 : 0;
      setSamPoints((pts) => [...pts, { x: nx, y: ny, label }]);
      return;
    }

    if (e.button !== 0) return;

    if (step === "grade" && project.fusion?.enabled && lightDragEnabled) {
      const isOriginalLight =
        project.fusion.light_mode === "original" ||
        (Boolean(project.fusion.preserve_original_lighting) &&
          project.fusion.light_mode !== "ai");
      if (isOriginalLight && project.fusion.shadow_mode === "none") {
        return;
      }
      const bg = bgImgRef.current;
      dragModeRef.current = "light";
      const nx = Math.max(0.02, Math.min(0.98, imgPos.x / bg.width));
      const ny = Math.max(0.02, Math.min(0.98, imgPos.y / bg.height));
      updateFusion({ light_x: nx, light_y: ny });
      return;
    }

    if (tool === "magic_wand") {
      handleMagicWandClick(imgPos);
      return;
    }

    if (tool === "matting_restore" || tool === "matting_erase") {
      dragModeRef.current = "matting_restore";
      mattingStrokePtsRef.current = [imgPos];
      scheduleCanvasDraw();
      return;
    }

    if (tool === "move" && project.bg_filename && project.has_cutout) {
      if (transformLocked) {
        notify("info", "角色位置已锁定，点击顶部「已锁定」按钮解锁后可移动");
        return;
      }
      dragModeRef.current = "move";
      dragStartRef.current = {
        x: imgPos.x,
        y: imgPos.y,
        panX: 0,
        panY: 0,
        cx: project.transform.cx,
        cy: project.transform.cy,
      };
      return;
    }

    if (tool === "bbox") {
      if (step === "source" && sourceMode === "ai") {
        if (project.pose_guide?.enabled) {
          dragModeRef.current = "pose_move";
          dragStartRef.current = {
            x: imgPos.x,
            y: imgPos.y,
            panX: 0,
            panY: 0,
            cx: project.pose_guide.cx,
            cy: project.pose_guide.cy,
          };
        }
        return;
      }
      const bg = bgImgRef.current;
      const cur = project.bbox;
      if (
        cur &&
        imgPos.x >= cur.x * bg.width &&
        imgPos.x <= (cur.x + cur.w) * bg.width &&
        imgPos.y >= cur.y * bg.height &&
        imgPos.y <= (cur.y + cur.h) * bg.height
      ) {
        dragModeRef.current = "bbox_move";
        dragStartRef.current = {
          x: imgPos.x,
          y: imgPos.y,
          panX: 0,
          panY: 0,
          cx: cur.x,
          cy: cur.y,
        };
        return;
      }
      dragModeRef.current = "bbox";
      dragStartRef.current = {
        x: imgPos.x,
        y: imgPos.y,
        panX: 0,
        panY: 0,
        cx: 0,
        cy: 0,
      };
      return;
    }

    const layerMap: Record<string, LayerName> = {
      brush_erase: "occlusion",
      brush_restore: "occlusion",
      brush_shadow: "paint_shadow",
      brush_rim: "paint_rim",
      brush_contact: "contact_shadow",
    };
    const targetLayer = layerMap[tool];
    if (targetLayer) {
      pushUndo(targetLayer);
      dragModeRef.current = "paint";
      lastPaintPosRef.current = imgPos;
      paintStrokeSegment(imgPos, imgPos);
    }
  };

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const imgPos = clientToImage(e.clientX, e.clientY);
    cursorImgPosRef.current = imgPos;

    const bg = bgImgRef.current;
    if (!project || !bg) return;

    if (dragModeRef.current === "pan") {
      setPan({
        x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
        y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
      });
      return;
    }

    if (dragModeRef.current === "light") {
      const nx = Math.max(0.02, Math.min(0.98, imgPos.x / bg.width));
      const ny = Math.max(0.02, Math.min(0.98, imgPos.y / bg.height));
      updateFusion({ light_x: nx, light_y: ny });
      return;
    }

    if (dragModeRef.current === "move") {
      const dx = (imgPos.x - dragStartRef.current.x) / bg.width;
      const dy = (imgPos.y - dragStartRef.current.y) / bg.height;
      updateTransform({
        cx: dragStartRef.current.cx + dx,
        cy: dragStartRef.current.cy + dy,
      });
      return;
    }

    if (dragModeRef.current === "pose_move") {
      const dx = (imgPos.x - dragStartRef.current.x) / bg.width;
      const dy = (imgPos.y - dragStartRef.current.y) / bg.height;
      const ncx = Math.max(0.02, Math.min(0.98, dragStartRef.current.cx + dx));
      const ncy = Math.max(0.02, Math.min(0.98, dragStartRef.current.cy + dy));
      updatePoseGuide({ cx: ncx, cy: ncy });
      return;
    }

    if (dragModeRef.current === "bbox_move" && project.bbox) {
      const dx = (imgPos.x - dragStartRef.current.x) / bg.width;
      const dy = (imgPos.y - dragStartRef.current.y) / bg.height;
      const nx = Math.max(0, Math.min(1 - project.bbox.w, dragStartRef.current.cx + dx));
      const ny = Math.max(0, Math.min(1 - project.bbox.h, dragStartRef.current.cy + dy));
      updateBBox({ ...project.bbox, x: nx, y: ny });
      return;
    }

    if (dragModeRef.current === "bbox") {
      const preset = BBOX_PRESETS.find((p) => p.id === bboxPresetId);
      const sx = dragStartRef.current.x;
      const sy = dragStartRef.current.y;
      let ex = imgPos.x;
      let ey = imgPos.y;

      if (preset && preset.w > 0 && preset.h > 0) {
        const ratio = preset.w / preset.h;
        const dx = ex - sx;
        const dy = ey - sy;
        const absH = Math.max(Math.abs(dy), Math.abs(dx) / ratio);
        const absW = absH * ratio;
        ex = sx + (dx >= 0 ? absW : -absW);
        ey = sy + (dy >= 0 ? absH : -absH);
      }

      const x0 = Math.max(0, Math.min(sx, ex) / bg.width);
      const y0 = Math.max(0, Math.min(sy, ey) / bg.height);
      const x1 = Math.min(1, Math.max(sx, ex) / bg.width);
      const y1 = Math.min(1, Math.max(sy, ey) / bg.height);
      if (x1 - x0 > 0.01 && y1 - y0 > 0.01) {
        updateBBox({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
      }
      return;
    }

    if (dragModeRef.current === "matting_restore") {
      const pts = mattingStrokePtsRef.current;
      const prev = pts[pts.length - 1];
      if (!prev || Math.hypot(imgPos.x - prev.x, imgPos.y - prev.y) >= 3) {
        pts.push(imgPos);
        scheduleCanvasDraw();
      }
      return;
    }

    if (dragModeRef.current === "paint" && lastPaintPosRef.current) {
      paintStrokeSegment(lastPaintPosRef.current, imgPos);
      lastPaintPosRef.current = imgPos;
      return;
    }

    // Only redraw brush ring via rAF when a brush tool is active (zero React re-renders)
    if (BRUSH_TOOLS.has(tool)) {
      scheduleCanvasDraw();
    }
  };

  const onMouseUp = () => {
    if (!project) return;
    if (dragModeRef.current === "light") {
      const cur = useWorkbenchStore.getState().project;
      if (cur?.fusion) onPersistPatch({ fusion: cur.fusion });
    } else if (dragModeRef.current === "move") {
      onPersistPatch({ transform: useWorkbenchStore.getState().project!.transform });
    } else if (dragModeRef.current === "pose_move") {
      const cur = useWorkbenchStore.getState().project;
      const bg = bgImgRef.current;
      const pm = poseMannequinImgRef.current;
      if (cur?.pose_guide) {
        const pg = cur.pose_guide;
        if (bg && pm) {
          const chH = pg.scale * bg.height;
          const chW = chH * (pm.width / Math.max(1, pm.height));
          const nw = Math.min(1, chW / bg.width);
          const nh = Math.min(1, chH / bg.height);
          const syncedBox = {
            x: Math.max(0, Math.min(1 - nw, pg.cx - nw / 2)),
            y: Math.max(0, Math.min(1 - nh, pg.cy - nh / 2)),
            w: Math.max(0.05, nw),
            h: Math.max(0.05, nh),
          };
          updateBBox(syncedBox);
          onPersistPatch({ pose_guide: pg, bbox: syncedBox });
        } else {
          onPersistPatch({ pose_guide: pg });
        }
      }
    } else if (dragModeRef.current === "bbox" || dragModeRef.current === "bbox_move") {
      const cur = useWorkbenchStore.getState().project;
      if (cur?.bbox) onPersistPatch({ bbox: cur.bbox });
    } else if (dragModeRef.current === "matting_restore") {
      const strokePts = mattingStrokePtsRef.current.slice();
      mattingStrokePtsRef.current = [];
      scheduleCanvasDraw();
      const bg = bgImgRef.current;
      const chImg = cutoutImgRef.current;
      if (bg && chImg && strokePts.length > 0) {
        const { cx, cy, scale, rotation, flip_x } = project.transform;
        const targetH = scale * bg.height;
        const targetW = targetH * (chImg.width / Math.max(1, chImg.height));
        const rad = (-rotation * Math.PI) / 180;
        const cosR = Math.cos(rad);
        const sinR = Math.sin(rad);
        const uvPoints = strokePts.map((pt) => {
          const dx = pt.x - cx * bg.width;
          const dy = pt.y - cy * bg.height;
          let lx = dx * cosR - dy * sinR;
          const ly = dx * sinR + dy * cosR;
          if (flip_x) lx = -lx;
          return {
            u: (lx + targetW / 2) / targetW,
            v: (ly + targetH / 2) / targetH,
          };
        });
        const radiusNorm = (brush.size * 0.5) / Math.max(1, Math.max(targetW, targetH));
        const brushMode = tool === "matting_erase" ? "erase" : "restore";
        api
          .applyMattingBrush(project.id, uvPoints, radiusNorm, brushMode)
          .then((res) => {
            setProject(res.state);
          })
          .catch((err) =>
            notify("error", `${brushMode === "erase" ? "橡皮擦擦除" : "还原擦子"}失败: ${(err as Error).message}`)
          );
      }
    } else if (dragModeRef.current === "paint") {
      const layerMap: Record<string, LayerName> = {
        brush_erase: "occlusion",
        brush_restore: "occlusion",
        brush_shadow: "paint_shadow",
        brush_rim: "paint_rim",
        brush_contact: "contact_shadow",
      };
      const targetLayer = layerMap[tool];
      if (targetLayer) scheduleLayerUpload(targetLayer);
    }
    dragModeRef.current = "none";
    lastPaintPosRef.current = null;
  };

  const onMouseLeave = () => {
    onMouseUp();
    if (cursorImgPosRef.current) {
      cursorImgPosRef.current = null;
      if (BRUSH_TOOLS.has(tool)) scheduleCanvasDraw();
    }
  };

  const onWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = displayCanvasRef.current;
    if (!canvas) return;
    userAdjustedViewRef.current = true;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = Math.max(0.05, Math.min(8, zoom * factor));
    const ratio = nextZoom / zoom;
    setPan({
      x: mx - (mx - pan.x) * ratio,
      y: my - (my - pan.y) * ratio,
    });
    setZoom(nextZoom);
  };

  const isCharOnlyAtomicTool =
    viewMode === "tool" && (activeToolId === "matting" || activeToolId === "upscale");
  const isBgOnlyAtomicTool =
    viewMode === "tool" && (activeToolId === "depth" || activeToolId === "film_grade");
  const isDualSlotAtomicTool =
    viewMode === "tool" &&
    (activeToolId === "normal_relight" ||
      activeToolId === "contact_shadow" ||
      activeToolId === "sam");

  const missingDualSlot: "bg" | "char" | null =
    project
      ? isDualSlotAtomicTool
        ? project.has_cutout && !project.bg_filename
          ? "bg"
          : !project.has_cutout && project.bg_filename
          ? "char"
          : null
        : viewMode === "workbench" && project.has_cutout && !project.bg_filename
        ? "bg"
        : null
      : null;

  const showCharCheckerboardPreview =
    (isCharOnlyAtomicTool && Boolean(project?.has_cutout)) ||
    (!project?.bg_filename && Boolean(project?.has_cutout) && !isBgOnlyAtomicTool);

  const showEmptyOverlay = isCharOnlyAtomicTool
    ? !project?.has_cutout
    : isBgOnlyAtomicTool
    ? !project?.bg_filename
    : !project?.bg_filename && !project?.has_cutout;

  const emptyHeadline =
    viewMode === "tool" && activeToolId === "matting"
      ? "点击选择角色图片或 .psd，或按 Ctrl+V 开始抠图与修边"
      : viewMode === "tool" && activeToolId === "upscale"
      ? "点击选择二次元立绘或 .psd，准备 2×/4× 保 Alpha 超分"
      : viewMode === "tool" && activeToolId === "depth"
      ? "点击选择目标图片或 .psd，提取灰度深度图"
      : viewMode === "tool" && activeToolId === "sam"
      ? "点击选择实景照片，用左键点选前景物体生成遮罩"
      : viewMode === "tool" && activeToolId === "film_grade"
      ? "点击选择图片或 .psd，实时套用 9 款胶片暗房预设"
      : viewMode === "tool"
      ? "点击导入图片或 .psd，也可在右侧分别导入角色与参考底图"
      : step === "cutout"
      ? "点击选择角色图片或 .psd 开始独立抠图"
      : "点击选择实景照片或 .psd，或按 Ctrl+V 粘贴";

  const emptySubline =
    viewMode === "tool"
      ? "单一工具模式 · 免建工程 · 完成后可一键复制回 PS 或送往下一工具"
      : "支持分块自由使用 · 免底图可抠图 · 完成后导出分层 .psd 回 Photoshop";

  return (
    <div className="flex-1 h-full flex flex-col min-w-0 bg-[#0c0c0e]">
      <div
        ref={containerRef}
        className="relative flex-1 min-h-0 studio-canvas-bg overflow-hidden select-none"
      >
        {showCharCheckerboardPreview && project && <StandaloneCutoutEditor />}

        {missingDualSlot && project && (
          <div className="absolute top-3.5 left-1/2 -translate-x-1/2 z-30 max-w-[92%] px-3.5 py-2 rounded-lg bg-[#18181b]/95 border border-amber-400/25 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md flex flex-wrap items-center gap-3 text-[11.5px]">
            <span className="text-zinc-200">
              {missingDualSlot === "bg"
                ? viewMode === "workbench"
                  ? `已载入角色 (${project.char_width}×${project.char_height}) · 完整工作台还需导入背景图才能合成`
                  : `已载入角色 (${project.char_width}×${project.char_height}) · 还差场景底图即可继续操作`
                : activeToolId === "sam"
                ? `已载入底图 (${project.bg_width}×${project.bg_height}) · 可补入主体角色对照前后遮挡`
                : `已载入底图 (${project.bg_width}×${project.bg_height}) · 还差主体角色才能计算光影与投影`}
            </span>
            <label className="h-7 px-3 rounded-md bg-zinc-100 hover:bg-white text-zinc-950 font-medium text-[11px] inline-flex items-center gap-1.5 cursor-pointer transition shrink-0">
              <input
                type="file"
                accept="image/*,.psd"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  try {
                    if (file.name.toLowerCase().endsWith(".psd")) {
                      setBusy("正在解析 PSD 图层...");
                      const info = await api.inspectPsd(project.id, file);
                      useWorkbenchStore.getState().setPendingPsd(info);
                      return;
                    }
                    if (missingDualSlot === "bg") {
                      setBusy("正在导入参考底图...");
                      const updated = await api.uploadBackground(project.id, file);
                      setProject(updated);
                      notify("success", "参考底图已补齐，光影与投影现已就绪");
                    } else {
                      setBusy("正在导入主体角色并自动抠图...");
                      const updated = await api.uploadCharacter(project.id, file);
                      setProject(updated);
                      notify("success", "主体角色已补齐，光影与投影现已就绪");
                    }
                  } catch (err) {
                    notify("error", `导入失败: ${(err as Error).message}`);
                  } finally {
                    setBusy(null);
                  }
                }}
              />
              <ImagePlus className="w-3.5 h-3.5" />
              <span>{missingDualSlot === "bg" ? "补入参考底图 / .psd" : "补入主体角色 / .psd"}</span>
            </label>
            <span className="text-[10.5px] text-zinc-500 hidden sm:inline">或按 Ctrl+V 粘贴</span>
          </div>
        )}

        {showEmptyOverlay && (
          <div className="absolute inset-0 flex items-center justify-center p-6 pb-16 z-10 bg-[#0c0c0e]/95">
            <label
              className="max-w-sm w-full rounded-xl border border-dashed px-6 py-8 text-center transition cursor-pointer bg-[#141416]/90 hover:bg-[#18181b] border-white/[0.12] hover:border-white/[0.22]"
            >
              <input
                type="file"
                accept="image/*,.psd"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file || !project) return;
                  try {
                    if (file.name.toLowerCase().endsWith(".psd")) {
                      setBusy("正在解析 PSD 图层...");
                      const info = await api.inspectPsd(project.id, file);
                      useWorkbenchStore.getState().setPendingPsd(info);
                      return;
                    }
                    const uploadAsCharacter =
                      isCharOnlyAtomicTool || (viewMode === "workbench" && step === "cutout");
                    if (uploadAsCharacter) {
                      setBusy("导入角色并自动抠图中...");
                      const updated = await api.uploadCharacter(project.id, file);
                      setProject(updated);
                      notify("success", "已完成 AI 抠图，可直接复制或导出 .psd 回 PS");
                      return;
                    }
                    setBusy("上传并生成预览中...");
                    const updated = await api.uploadBackground(project.id, file);
                    setProject(updated);
                    notify("success", `图片已导入 (${updated.bg_width}×${updated.bg_height})`);
                  } catch (err) {
                    notify("error", `导入失败: ${(err as Error).message}`);
                  } finally {
                    setBusy(null);
                  }
                }}
              />
              <div className="w-10 h-10 rounded-full bg-white/[0.06] border border-white/[0.08] flex items-center justify-center mx-auto mb-3">
                <ImagePlus className="w-5 h-5 text-zinc-300" />
              </div>
              <p className="text-xs font-medium text-zinc-100">{emptyHeadline}</p>
              <p className="text-[11px] text-zinc-400 mt-1.5 leading-relaxed">{emptySubline}</p>
            </label>
          </div>
        )}

        <canvas
          ref={displayCanvasRef}
          className="w-full h-full block cursor-crosshair"
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseLeave}
          onWheel={onWheel}
          onContextMenu={(e) => {
            if (tool === "sam_occlude") e.preventDefault();
          }}
        />

        <CanvasFloatingBar
          samPoints={samPoints}
          onClearSamPoints={() => setSamPoints([])}
          onCommitSamPoints={commitSamPoints}
          onApplyBBoxPreset={applyBBoxPreset}
          onScaleBBox={scaleBBox}
          onPersistPatch={onPersistPatch}
        />

        <CanvasModeDock />

        {fusionLoading && (
          <div className="absolute top-0 left-0 right-0 h-[2px] bg-black/50 overflow-hidden z-20">
            <div className="h-full w-1/3 bg-zinc-200/90 animate-progress-bar" />
          </div>
        )}
      </div>

      <CanvasStatusBar zoom={zoom} fusionLoading={fusionLoading} onFitView={fitView} />
    </div>
  );
};
