from __future__ import annotations

import gc
import math
import threading
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from PIL import Image

from backend.models import BBox

PitchLevel = Literal["high", "slight_high", "eye_level", "low"]


class CameraCalibEngine:
    """Single-image camera pitch & horizon estimator.

    Uses GeoCalib (ECCV 2024) automatically when installed in the Python environment,
    and falls back seamlessly to a fast Depth-Anything-V2 + vertical depth/gradient
    horizon estimator (zero extra model download required).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._geo_model = None
        self._geo_available: Optional[bool] = None

    def _try_load_geocalib(self):
        if self._geo_available is False:
            return None
        if self._geo_model is not None:
            return self._geo_model
        try:
            import torch
            from geocalib import GeoCalib

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._geo_model = GeoCalib().to(device)
            self._geo_available = True
            return self._geo_model
        except Exception:
            self._geo_available = False
            return None

    def unload(self) -> None:
        with self._lock:
            if self._geo_model is not None:
                del self._geo_model
                self._geo_model = None
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def _estimate_with_geocalib(self, bg_path: Path, auto_unload: bool = False) -> Optional[dict]:
        import torch

        with self._lock:
            model = self._try_load_geocalib()
            if model is None:
                return None
            device = next(model.parameters()).device
            img_t = model.load_image(str(bg_path)).to(device)
            with torch.no_grad():
                res = model.calibrate(img_t)
            grav = res["gravity"]
            cam = res["camera"]
            # Extract pitch (radians; negative = looking down, positive = looking up) & vfov
            pitch_rad = float(grav.pitch.detach().cpu().reshape(-1)[0])
            roll_rad = float(grav.roll.detach().cpu().reshape(-1)[0])
            vfov_rad = float(cam.vfov.detach().cpu().reshape(-1)[0])
            pitch_deg = math.degrees(pitch_rad)
            roll_deg = math.degrees(roll_rad)
            vfov_deg = max(20.0, min(120.0, math.degrees(vfov_rad)))
            # Project horizon line y in normalized [0..1] image coordinates
            half_tan = math.tan(math.radians(vfov_deg) * 0.5)
            horizon_y = 0.5 + (math.tan(pitch_rad) / max(1e-4, half_tan)) * 0.5
            horizon_y = float(np.clip(horizon_y, -0.35, 1.35))
            if auto_unload:
                self.unload()
            return {
                "source": "geocalib",
                "pitch_deg": round(pitch_deg, 1),
                "roll_deg": round(roll_deg, 1),
                "vfov_deg": round(vfov_deg, 1),
                "horizon_y": round(horizon_y, 3),
            }

    def _estimate_horizon_from_lines(self, pil_rgb: Image.Image) -> Optional[tuple[float, float]]:
        """Estimate normalized horizon_y from perspective converging lines (vanishing point).

        Returns (horizon_y, confidence in [0..1]) or None if insufficient perspective lines.
        """
        im = pil_rgb.copy()
        im.thumbnail((512, 512), Image.Resampling.BILINEAR)
        gray = cv2.cvtColor(np.asarray(im, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        if h < 64 or w < 64:
            return None

        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 55, 145)
        min_len = max(24, int(min(w, h) * 0.08))
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180.0, threshold=42, minLineLength=min_len, maxLineGap=10
        )
        if lines is None or len(lines) < 4:
            return None

        # Keep diagonal perspective lines (12°..72° from horizontal)
        segs: list[tuple[float, float, float, float, float]] = []
        arr_lines = np.asarray(lines).reshape(-1, 4)
        for rx1, ry1, rx2, ry2 in arr_lines:
            x1, y1, x2, y2 = float(rx1), float(ry1), float(rx2), float(ry2)
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < min_len:
                continue
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle > 90.0:
                angle = 180.0 - angle
            if 12.0 <= angle <= 72.0:
                segs.append((x1, y1, x2, y2, length))

        if len(segs) < 4:
            return None

        # Sort by length and take top 36 strongest perspective segments
        segs.sort(key=lambda s: s[4], reverse=True)
        segs = segs[:36]

        # Intersect pairs of opposite-slope segments to find vanishing-point y candidates
        ys: list[float] = []
        ws: list[float] = []
        n = len(segs)
        for i in range(n):
            x1, y1, x2, y2, l1 = segs[i]
            s1 = (y2 - y1) / (x2 - x1 + 1e-6)
            a1 = y2 - y1
            b1 = x1 - x2
            c1 = a1 * x1 + b1 * y1
            for j in range(i + 1, n):
                x3, y3, x4, y4, l2 = segs[j]
                s2 = (y4 - y3) / (x4 - x3 + 1e-6)
                # Prefer opposite-sign slopes (left & right receding edges)
                if s1 * s2 > -0.02:
                    continue
                a2 = y4 - y3
                b2 = x3 - x4
                det = a1 * b2 - a2 * b1
                if abs(det) < 1e-3:
                    continue
                c2 = a2 * x3 + b2 * y3
                ix = (b2 * c1 - b1 * c2) / det
                iy = (a1 * c2 - a2 * c1) / det
                # Plausible vanishing point range: within [-0.35*w, 1.35*w] and [-0.35*h, 1.35*h]
                if -0.35 * w <= ix <= 1.35 * w and -0.35 * h <= iy <= 1.35 * h:
                    ys.append(iy / float(h))
                    ws.append(math.sqrt(l1 * l2))

        if len(ys) < 6:
            return None

        ys_arr = np.asarray(ys, dtype=np.float32)
        ws_arr = np.asarray(ws, dtype=np.float32)
        # Weighted median via histogram peak for robustness against outliers
        bins = np.linspace(-0.35, 1.35, 35)
        hist, edges_b = np.histogram(ys_arr, bins=bins, weights=ws_arr)
        peak_idx = int(np.argmax(hist))
        lo = edges_b[max(0, peak_idx - 1)]
        hi = edges_b[min(len(edges_b) - 1, peak_idx + 2)]
        inliers = (ys_arr >= lo) & (ys_arr <= hi)
        inlier_ratio = float(np.sum(ws_arr[inliers])) / max(1e-6, float(np.sum(ws_arr)))
        if inlier_ratio < 0.28 or int(np.sum(inliers)) < 4:
            return None

        vp_y = float(np.average(ys_arr[inliers], weights=ws_arr[inliers]))
        conf = float(np.clip((inlier_ratio - 0.25) / 0.45, 0.15, 0.85))
        return float(np.clip(vp_y, -0.2, 1.2)), conf

    def _estimate_with_depth_geometry(
        self,
        bg_path: Path,
        project_dir: Optional[Path] = None,
        auto_unload: bool = False,
    ) -> dict:
        """Estimate horizon_y & approximate pitch_deg using Depth Anything V2 + vanishing lines."""
        from backend.core.auto_fusion import depth_engine, ensure_bg_depth

        pil_rgb = Image.open(bg_path).convert("RGB")
        if project_dir is not None:
            depth = ensure_bg_depth(project_dir, pil_rgb, auto_unload=auto_unload)
        else:
            small = pil_rgb.copy()
            small.thumbnail((512, 512), Image.Resampling.LANCZOS)
            depth = depth_engine.predict_depth(small, auto_unload=auto_unload)

        # Downsample depth to 128x128 for fast geometric profile analysis
        d = cv2.resize(depth.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
        # Depth convention: 1.0 = closest, 0.0 = farthest
        row_med = np.median(d, axis=1)  # shape (128,)
        row_p20 = np.percentile(d, 20, axis=1)
        row_smooth = cv2.GaussianBlur(row_med.reshape(-1, 1), (1, 15), 0).reshape(-1)
        grad = np.gradient(row_smooth)  # positive => getting closer going downward (ground plane)

        # 1) Far-region transition horizon
        far_thresh = float(np.percentile(row_p20, 15)) + 0.08
        far_rows = np.where(row_p20 <= far_thresh)[0]
        if len(far_rows) > 0:
            horizon_far = float(np.percentile(far_rows, 80)) / 128.0
        else:
            horizon_far = 0.44

        # 2) Ground-ramp onset: find highest row where sustained positive depth gradient starts
        pos_grad = grad > 0.0045
        ramp_onset = horizon_far
        for r in range(8, 112):
            if np.mean(pos_grad[r : min(124, r + 14)]) >= 0.72 and (row_smooth[min(124, r + 20)] - row_smooth[r]) > 0.10:
                ramp_onset = r / 128.0
                break

        top_depth = float(np.mean(row_med[:28]))
        mid_depth = float(np.mean(row_med[44:84]))
        bot_depth = float(np.mean(row_med[96:]))
        ground_slope = bot_depth - top_depth

        # Combine far-region transition with ground-ramp onset
        depth_horizon = 0.55 * horizon_far + 0.45 * ramp_onset

        # Strong continuous ground ramp across most of the frame => high angle (looking down)
        if ground_slope > 0.36 and mid_depth > 0.28:
            depth_horizon = min(depth_horizon, max(0.08, 0.42 - (ground_slope - 0.30) * 0.72))
        # Top closer than bottom (rare ceiling/sky-upward indoor shot) => looking up
        elif ground_slope < -0.18 and top_depth > bot_depth + 0.15:
            depth_horizon = max(depth_horizon, min(0.88, 0.58 + (-ground_slope - 0.15) * 0.65))

        depth_horizon = float(np.clip(depth_horizon, 0.04, 0.94))

        # 3) Fuse with vanishing-point perspective lines when available
        try:
            vp_res = self._estimate_horizon_from_lines(pil_rgb)
        except Exception:
            vp_res = None
        source_tag = "depth_geometry"
        if vp_res is not None:
            vp_y, vp_conf = vp_res
            # Weight VP more when lines agree strongly
            w_vp = float(np.clip(vp_conf * 0.65, 0.15, 0.55))
            horizon_y = float(np.clip((1.0 - w_vp) * depth_horizon + w_vp * vp_y, -0.15, 1.15))
            source_tag = "depth+vanishing"
        else:
            horizon_y = depth_horizon

        # Convert horizon_y (assuming ~50 deg typical vertical FoV) to approximate camera pitch_deg
        # horizon_y < 0.5 => camera tilted DOWN (negative pitch_deg)
        # horizon_y > 0.5 => camera tilted UP (positive pitch_deg)
        half_tan = math.tan(math.radians(50.0) * 0.5)
        pitch_rad = math.atan((horizon_y - 0.5) * 2.0 * half_tan)
        pitch_deg = math.degrees(pitch_rad)

        return {
            "source": source_tag,
            "pitch_deg": round(pitch_deg, 1),
            "roll_deg": 0.0,
            "vfov_deg": 50.0,
            "horizon_y": round(horizon_y, 3),
        }

    def estimate_camera(
        self,
        bg_path: Path,
        bbox: Optional[BBox] = None,
        project_dir: Optional[Path] = None,
        auto_unload: bool = False,
    ) -> dict:
        """Estimate camera pitch, horizon_y, and character-relative pitch classification."""
        raw = self._estimate_with_geocalib(bg_path, auto_unload=auto_unload)
        if raw is None:
            raw = self._estimate_with_depth_geometry(
                bg_path, project_dir=project_dir, auto_unload=auto_unload
            )

        pitch_deg = float(raw["pitch_deg"])
        horizon_y = float(raw["horizon_y"])

        # Combine absolute camera pitch with horizon-to-character-bbox projective relationship
        if bbox is not None and bbox.h > 0.05:
            # rel_h = where horizon crosses character height (0=head top, 1=feet)
            rel_h = (horizon_y - bbox.y) / max(0.05, bbox.h)
            if pitch_deg <= -10.5 or rel_h < -0.05:
                pitch_level: PitchLevel = "high"
            elif pitch_deg <= -5.5 or rel_h < 0.18:
                pitch_level = "slight_high"
            elif pitch_deg >= 9.5 or rel_h > 0.78:
                pitch_level = "low"
            else:
                pitch_level = "eye_level"
        else:
            if pitch_deg <= -10.5:
                pitch_level = "high"
            elif pitch_deg <= -5.5:
                pitch_level = "slight_high"
            elif pitch_deg >= 9.5:
                pitch_level = "low"
            else:
                pitch_level = "eye_level"

        pitch_zh_map = {
            "high": "俯拍（机位高于人物头顶）",
            "slight_high": "微俯拍（机位略高于视线）",
            "eye_level": "平视（机位在胸口至视线高度）",
            "low": "仰拍（机位偏低，由下往上拍）",
        }

        return {
            **raw,
            "pitch_level": pitch_level,
            "pitch_zh": pitch_zh_map[pitch_level],
            "hint_zh": (
                f"几何机位估测（{raw['source']}）：{pitch_zh_map[pitch_level]}，"
                f"俯仰角约 {pitch_deg:+.1f}°，地平线位于画面纵轴 {int(round(horizon_y * 100))}% 处"
            ),
        }


camera_calib_engine = CameraCalibEngine()
