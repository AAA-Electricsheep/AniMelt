import { getGrainPatternCanvas } from "./colorGrading";
import type { SourceMode, WorkflowStep } from "../store/useWorkbenchStore";
import type { ProjectState, SamPoint, ToolMode } from "../types";

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = src;
  });
}

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  const num = parseInt(
    clean.length === 3
      ? clean
          .split("")
          .map((c) => c + c)
          .join("")
      : clean,
    16
  );
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

export interface SceneRenderParams {
  displayCanvas: HTMLCanvasElement;
  container: HTMLDivElement;
  bg: HTMLImageElement | null;
  cutoutImg: HTMLImageElement | null;
  poseMannequinImg: HTMLImageElement | null;
  gradedCutout: HTMLCanvasElement | null;
  fusionPreviewImg: HTMLImageElement | null;
  depthMaskCanvas: HTMLCanvasElement | null;
  occlusionCanvas: HTMLCanvasElement | null;
  shadowCanvas: HTMLCanvasElement | null;
  rimCanvas: HTMLCanvasElement | null;
  contactCanvas: HTMLCanvasElement | null;
  charGroupCanvas: HTMLCanvasElement | null;
  workCanvas: HTMLCanvasElement | null;
  scratchCanvas: HTMLCanvasElement | null;
  project: ProjectState | null;
  step: WorkflowStep;
  sourceMode: SourceMode;
  tool: ToolMode;
  brushSize: number;
  zoom: number;
  pan: { x: number; y: number };
  showMaskOverlay: boolean;
  showBBox: boolean;
  valueCheckMode: boolean;
  compareRawMode: boolean;
  samPoints: SamPoint[];
  cursorImgPos: { x: number; y: number } | null;
  mattingStrokePts?: Array<{ x: number; y: number }>;
}

export function renderWorkbenchScene(p: SceneRenderParams): void {
  const { displayCanvas: canvas, container, bg, project } = p;
  const dpr = window.devicePixelRatio || 1;
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  const targetW = Math.round(cw * dpr);
  const targetH = Math.round(ch * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  if (!bg || !project) return;

  const w = bg.width;
  const h = bg.height;
  const work = p.workCanvas;
  const charGroup = p.charGroupCanvas;
  if (!work || !charGroup) return;

  const showPostFx = (p.step === "grade" || p.step === "export") && !p.compareRawMode;
  const useBackendFusion =
    showPostFx &&
    project.fusion?.enabled &&
    p.fusionPreviewImg !== null;

  // Steps 1 & 2 always display clean, ungraded cutout for accurate edge/occlusion inspection
  const gradedChar = showPostFx ? p.gradedCutout || p.cutoutImg : p.cutoutImg;

  // Only compose the offscreen work canvas when we're not directly displaying backend WYSIWYG fusion
  if (!useBackendFusion) {
    const wctx = work.getContext("2d")!;
    wctx.setTransform(1, 0, 0, 1, 0, 0);
    wctx.globalCompositeOperation = "source-over";
    wctx.globalAlpha = 1;
    wctx.filter = "none";
    wctx.clearRect(0, 0, w, h);

    // 1. Background
    wctx.drawImage(bg, 0, 0, w, h);

    // 2. Contact shadow below character
    if (p.contactCanvas) {
      wctx.save();
      wctx.globalCompositeOperation = "multiply";
      wctx.drawImage(p.contactCanvas, 0, 0);
      wctx.restore();
    }

    // 3. Character group (offscreen)
    if (gradedChar) {
      const cctx = charGroup.getContext("2d")!;
      cctx.setTransform(1, 0, 0, 1, 0, 0);
      cctx.globalCompositeOperation = "source-over";
      cctx.globalAlpha = 1;
      cctx.filter = "none";
      cctx.clearRect(0, 0, w, h);

      const { cx, cy, scale, rotation, flip_x } = project.transform;
      const chH = scale * h;
      const chW = chH * (gradedChar.width / Math.max(1, gradedChar.height));

      cctx.save();
      if (project.color_grading.blur_px > 0.01) {
        const scaledBlur = (project.color_grading.blur_px * h) / 2000;
        cctx.filter = `blur(${scaledBlur.toFixed(2)}px)`;
      }
      cctx.translate(cx * w, cy * h);
      cctx.rotate((rotation * Math.PI) / 180);
      if (flip_x) cctx.scale(-1, 1);
      cctx.drawImage(gradedChar, -chW / 2, -chH / 2, chW, chH);
      cctx.restore();

      const scratch = p.scratchCanvas;
      if (scratch && (p.shadowCanvas || p.rimCanvas)) {
        const sctx = scratch.getContext("2d")!;
        sctx.setTransform(1, 0, 0, 1, 0, 0);
        sctx.globalCompositeOperation = "source-over";
        sctx.clearRect(0, 0, w, h);
        sctx.drawImage(charGroup, 0, 0);

        if (p.shadowCanvas) {
          cctx.save();
          cctx.globalCompositeOperation = "multiply";
          cctx.drawImage(p.shadowCanvas, 0, 0);
          cctx.restore();
        }
        if (p.rimCanvas) {
          cctx.save();
          cctx.globalCompositeOperation = "screen";
          cctx.drawImage(p.rimCanvas, 0, 0);
          cctx.restore();
        }
        cctx.save();
        cctx.globalCompositeOperation = "destination-in";
        cctx.drawImage(scratch, 0, 0);
        cctx.restore();
      }

      if (
        project.atmosphere?.relight_enabled &&
        project.atmosphere.relight_strength > 0.01 &&
        scratch
      ) {
        const sctx = scratch.getContext("2d")!;
        sctx.setTransform(1, 0, 0, 1, 0, 0);
        sctx.globalCompositeOperation = "source-over";
        sctx.clearRect(0, 0, w, h);
        sctx.drawImage(charGroup, 0, 0);

        const x0 = cx * w - chW / 2;
        const y0 = cy * h - chH / 2;
        const dir = project.atmosphere.relight_direction;
        const str = project.atmosphere.relight_strength;
        const [lr, lg, lb] = hexToRgb(project.atmosphere.relight_color || "#ffe0b2");

        let grad: CanvasGradient;
        if (dir === "left") grad = cctx.createLinearGradient(x0, y0, x0 + chW, y0);
        else if (dir === "right") grad = cctx.createLinearGradient(x0 + chW, y0, x0, y0);
        else grad = cctx.createLinearGradient(x0, y0, x0, y0 + chH);

        if (dir === "ambient") {
          grad.addColorStop(0, `rgba(${lr},${lg},${lb},${(str * 0.25).toFixed(3)})`);
          grad.addColorStop(1, `rgba(${lr},${lg},${lb},${(str * 0.25).toFixed(3)})`);
        } else {
          grad.addColorStop(0, `rgba(${lr},${lg},${lb},${(str * 0.55).toFixed(3)})`);
          grad.addColorStop(0.55, "rgba(0,0,0,0)");
          grad.addColorStop(1, "rgba(0,0,0,0)");
        }
        cctx.save();
        cctx.globalCompositeOperation = "screen";
        cctx.fillStyle = grad;
        cctx.fillRect(x0 - 20, y0 - 20, chW + 40, chH + 40);
        cctx.restore();

        cctx.save();
        cctx.globalCompositeOperation = "destination-in";
        cctx.drawImage(scratch, 0, 0);
        cctx.restore();
      }

      if (p.occlusionCanvas) {
        cctx.save();
        cctx.globalCompositeOperation = "destination-in";
        cctx.drawImage(p.occlusionCanvas, 0, 0);
        cctx.restore();
      }

      if (project.fusion?.depth_occlude_enabled && p.depthMaskCanvas) {
        cctx.save();
        cctx.globalCompositeOperation = "destination-in";
        cctx.drawImage(p.depthMaskCanvas, 0, 0, w, h);
        cctx.restore();
      }

      wctx.drawImage(charGroup, 0, 0);
    }

    // 4. Global film grain (Step 3/4 post-FX only)
    if (showPostFx && project.global_effects.grain_strength > 0.01) {
      wctx.save();
      wctx.globalCompositeOperation = "overlay";
      wctx.globalAlpha = project.global_effects.grain_strength * 0.42;
      const pattern = wctx.createPattern(getGrainPatternCanvas(), "repeat");
      if (pattern) {
        wctx.fillStyle = pattern;
        wctx.fillRect(0, 0, w, h);
      }
      wctx.restore();
    }

    // 5. Vignette (Step 3/4 post-FX only)
    if (showPostFx && project.global_effects.vignette_strength > 0.01) {
      wctx.save();
      const grad = wctx.createRadialGradient(
        w * 0.5,
        h * 0.5,
        Math.min(w, h) * 0.28,
        w * 0.5,
        h * 0.5,
        Math.hypot(w, h) * 0.55
      );
      grad.addColorStop(0, "rgba(0,0,0,0)");
      grad.addColorStop(
        1,
        `rgba(0,0,0,${(project.global_effects.vignette_strength * 0.65).toFixed(3)})`
      );
      wctx.fillStyle = grad;
      wctx.fillRect(0, 0, w, h);
      wctx.restore();
    }
  }

  // Blit into viewport with subtle darkroom frame shadow
  ctx.save();
  ctx.translate(p.pan.x, p.pan.y);
  ctx.scale(p.zoom, p.zoom);

  // Subtle photo frame border
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
  ctx.shadowBlur = 28 / p.zoom;
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);
  ctx.restore();

  if (p.valueCheckMode) {
    ctx.filter = "grayscale(100%)";
  }
  if (useBackendFusion && p.fusionPreviewImg) {
    ctx.drawImage(p.fusionPreviewImg, 0, 0, w, h);
  } else {
    ctx.drawImage(work, 0, 0);
  }
  ctx.filter = "none";

  // Draggable Golden Sun Light Handle in Step 3 (only when directional lighting or cast shadow is active)
  const isOriginalLight =
    project.fusion?.light_mode === "original" ||
    (Boolean(project.fusion?.preserve_original_lighting) && project.fusion?.light_mode !== "ai");
  const effLightMode = isOriginalLight ? "original" : "directional";
  const showLightHandle =
    p.step === "grade" &&
    project.fusion?.enabled &&
    !p.compareRawMode &&
    (effLightMode === "directional" || project.fusion.shadow_mode !== "none");

  if (showLightHandle) {
    const lx = project.fusion.light_x * w;
    const ly = project.fusion.light_y * h;
    const cx = project.transform.cx * w;
    const cy = project.transform.cy * h;
    const lz = project.fusion.light_z ?? 0.25;
    ctx.save();
    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
    ctx.lineWidth = 1.5 / p.zoom;
    ctx.setLineDash([6 / p.zoom, 6 / p.zoom]);
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(cx, cy);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "rgba(251, 191, 36, 0.2)";
    ctx.beginPath();
    ctx.arc(lx, ly, 22 / p.zoom, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fbbf24";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5 / p.zoom;
    ctx.beginPath();
    ctx.arc(lx, ly, 10 / p.zoom, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const fontSize = Math.max(11, 12 / p.zoom);
    ctx.font = `600 ${fontSize}px sans-serif`;
    const lbl =
      effLightMode !== "directional"
        ? "投影方向"
        : lz < -0.15
        ? "逆光"
        : lz > 0.45
        ? "顺光"
        : "侧光";
    const tw = ctx.measureText(lbl).width;
    ctx.fillStyle = "rgba(18, 20, 26, 0.88)";
    ctx.fillRect(
      lx - tw / 2 - 5 / p.zoom,
      ly + 15 / p.zoom,
      tw + 10 / p.zoom,
      fontSize + 6 / p.zoom
    );
    ctx.fillStyle = "#fde68a";
    ctx.fillText(lbl, lx - tw / 2, ly + 15 / p.zoom + fontSize + 1 / p.zoom);
    ctx.restore();
  }

  // Optional red overlay showing occluded areas
  if (p.showMaskOverlay && p.occlusionCanvas && p.scratchCanvas) {
    const ov = p.scratchCanvas;
    const octx = ov.getContext("2d")!;
    octx.setTransform(1, 0, 0, 1, 0, 0);
    octx.globalCompositeOperation = "source-over";
    octx.clearRect(0, 0, w, h);
    octx.fillStyle = "rgba(244, 63, 94, 0.42)";
    octx.fillRect(0, 0, w, h);
    octx.globalCompositeOperation = "destination-out";
    octx.drawImage(p.occlusionCanvas, 0, 0);
    ctx.drawImage(ov, 0, 0);
  }

  // Pose mannequin OR BBox overlay ONLY in Step 1 AI Generation mode
  const poseActive = Boolean(
    p.step === "source" && p.sourceMode === "ai" && project.pose_guide?.enabled
  );

  if (poseActive && p.poseMannequinImg) {
    const pg = project.pose_guide;
    const chH = pg.scale * h;
    const chW = chH * (p.poseMannequinImg.width / Math.max(1, p.poseMannequinImg.height));
    ctx.save();
    ctx.translate(pg.cx * w, pg.cy * h);
    ctx.rotate((pg.rotation * Math.PI) / 180);
    ctx.save();
    if (pg.flip_x) ctx.scale(-1, 1);
    ctx.globalAlpha = Math.max(0.15, Math.min(1, pg.opacity ?? 0.68));
    ctx.drawImage(p.poseMannequinImg, -chW / 2, -chH / 2, chW, chH);
    ctx.restore();

    // Subtle mannequin guide box
    ctx.strokeStyle = "rgba(251, 191, 36, 0.78)";
    ctx.lineWidth = 1.6 / p.zoom;
    ctx.setLineDash([7 / p.zoom, 5 / p.zoom]);
    ctx.strokeRect(-chW / 2, -chH / 2, chW, chH);
    ctx.setLineDash([]);
    ctx.restore();
  } else if (p.step === "source" && p.sourceMode === "ai" && p.showBBox && project.bbox) {
    const bx = project.bbox.x * w;
    const by = project.bbox.y * h;
    const bw = project.bbox.w * w;
    const bh = project.bbox.h * h;
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2 / p.zoom;
    ctx.setLineDash([8 / p.zoom, 5 / p.zoom]);
    ctx.strokeRect(bx, by, bw, bh);
    ctx.setLineDash([]);
    if (project.recommended_gen_size) {
      ctx.fillStyle = "rgba(244, 63, 94, 0.9)";
      const fontSize = Math.max(11, 13 / p.zoom);
      ctx.font = `600 ${fontSize}px sans-serif`;
      const label = `BBox · 推荐 ${project.recommended_gen_size}`;
      const tw = ctx.measureText(label).width;
      const boxW = tw + 12 / p.zoom;
      const boxH = fontSize + 8 / p.zoom;
      const lx = Math.max(0, Math.min(bx, w - boxW));
      const ly = by - boxH >= 0 ? by - boxH : by;
      ctx.fillRect(lx, ly, boxW, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, lx + 6 / p.zoom, ly + boxH - 4 / p.zoom);
    }
  }

  // Character bounding box hint ONLY in Step 2 move mode
  if (p.step === "cutout" && p.tool === "move" && gradedChar) {
    const { cx, cy, scale, rotation } = project.transform;
    const chH = scale * h;
    const chW = chH * (gradedChar.width / Math.max(1, gradedChar.height));
    ctx.save();
    ctx.translate(cx * w, cy * h);
    ctx.rotate((rotation * Math.PI) / 180);
    ctx.strokeStyle = "rgba(129, 140, 248, 0.85)";
    ctx.lineWidth = 1.5 / p.zoom;
    ctx.setLineDash([6 / p.zoom, 4 / p.zoom]);
    ctx.strokeRect(-chW / 2, -chH / 2, chW, chH);
    ctx.restore();
  }

  // SAM interactive prompt points
  if (p.tool === "sam_occlude" && p.samPoints.length > 0) {
    for (const pt of p.samPoints) {
      const px = pt.x * w;
      const py = pt.y * h;
      ctx.fillStyle = pt.label === 1 ? "#10b981" : "#f43f5e";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2 / p.zoom;
      ctx.beginPath();
      ctx.arc(px, py, 6 / p.zoom, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Brush cursor ring
  const isBrush =
    p.tool === "matting_restore" ||
    p.tool === "brush_erase" ||
    p.tool === "brush_restore" ||
    p.tool === "brush_shadow" ||
    p.tool === "brush_rim" ||
    p.tool === "brush_contact";

  if (p.mattingStrokePts && p.mattingStrokePts.length > 0) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
    ctx.fillStyle = "rgba(16, 185, 129, 0.45)";
    ctx.lineWidth = p.brushSize;
    if (p.mattingStrokePts.length === 1) {
      ctx.beginPath();
      ctx.arc(p.mattingStrokePts[0].x, p.mattingStrokePts[0].y, p.brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.moveTo(p.mattingStrokePts[0].x, p.mattingStrokePts[0].y);
      for (let i = 1; i < p.mattingStrokePts.length; i++) {
        ctx.lineTo(p.mattingStrokePts[i].x, p.mattingStrokePts[i].y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  if (isBrush && p.cursorImgPos) {
    ctx.beginPath();
    ctx.arc(p.cursorImgPos.x, p.cursorImgPos.y, p.brushSize / 2, 0, Math.PI * 2);
    ctx.strokeStyle =
      p.tool === "brush_erase"
        ? "#f43f5e"
        : p.tool === "brush_restore" || p.tool === "matting_restore"
        ? "#10b981"
        : p.tool === "brush_rim"
        ? "#fbbf24"
        : "#818cf8";
    ctx.lineWidth = 1.5 / p.zoom;
    ctx.stroke();
  }

  ctx.restore();
}
