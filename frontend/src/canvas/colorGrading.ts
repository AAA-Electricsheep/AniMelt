import type { ColorGrading } from "../types";

/**
 * Exact pixel-level color grading synchronized with backend/core/color_ops.py.
 * Operates in-place on an ImageData buffer (only non-transparent pixels).
 */
export function applyColorGradingToImageData(
  imageData: ImageData,
  grading: ColorGrading
): void {
  const { exposure, black_lift, saturation, temperature, tint } = grading;
  if (
    Math.abs(exposure) < 1e-4 &&
    black_lift < 1e-4 &&
    Math.abs(saturation) < 1e-4 &&
    Math.abs(temperature) < 1e-4 &&
    Math.abs(tint) < 1e-4
  ) {
    return;
  }

  const data = imageData.data;
  const expMul = Math.pow(2, exposure);
  const rMul = 1.0 + temperature * 0.2 + tint * 0.08;
  const gMul = 1.0 - tint * 0.14;
  const bMul = 1.0 - temperature * 0.2 + tint * 0.08;
  const satFactor = 1.0 + saturation;
  const invLift = 1.0 - black_lift;

  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] === 0) continue;

    let r = (data[i] / 255) * expMul * rMul;
    let g = (data[i + 1] / 255) * expMul * gMul;
    let b = (data[i + 2] / 255) * expMul * bMul;

    if (Math.abs(saturation) > 1e-4) {
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      r = luma + (r - luma) * satFactor;
      g = luma + (g - luma) * satFactor;
      b = luma + (b - luma) * satFactor;
    }

    if (r < 0) r = 0;
    else if (r > 1) r = 1;
    if (g < 0) g = 0;
    else if (g > 1) g = 1;
    if (b < 0) b = 0;
    else if (b > 1) b = 1;

    if (black_lift > 1e-4) {
      r = black_lift + r * invLift;
      g = black_lift + g * invLift;
      b = black_lift + b * invLift;
    }

    data[i] = Math.round(r * 255);
    data[i + 1] = Math.round(g * 255);
    data[i + 2] = Math.round(b * 255);
  }
}

/**
 * Generates a tileable monochrome grain pattern canvas for fast real-time preview.
 */
let cachedGrainCanvas: HTMLCanvasElement | null = null;
export function getGrainPatternCanvas(): HTMLCanvasElement {
  if (cachedGrainCanvas) return cachedGrainCanvas;
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  // Deterministic LCG for crisp monochrome noise
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < d.length; i += 4) {
    // Approximate Gaussian via Box-Muller-lite (sum of 3 uniforms)
    const g = (rand() + rand() + rand() - 1.5) * 85 + 128;
    const v = Math.max(0, Math.min(255, Math.round(g)));
    d[i] = v;
    d[i + 1] = v;
    d[i + 2] = v;
    d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  cachedGrainCanvas = c;
  return c;
}
