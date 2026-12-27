from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_CACHE_DIR


class SamOcclusionEngine:
    """Lazy-loaded SAM (facebook/sam-vit-base) with cached image embeddings + quick OpenCV fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._device: Optional[str] = None
        self._cached_key: Optional[tuple[str, float]] = None
        self._cached_embeddings = None
        self._cached_inputs_meta = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self, model_id: str = "facebook/sam-vit-base") -> None:
        import torch
        from transformers import SamModel, SamProcessor

        if self._model is not None:
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = SamProcessor.from_pretrained(
            model_id, cache_dir=str(MODELS_CACHE_DIR)
        )
        self._model = SamModel.from_pretrained(
            model_id, cache_dir=str(MODELS_CACHE_DIR)
        ).to(device)
        self._model.eval()
        self._device = device

    def unload(self) -> None:
        with self._lock:
            self._cached_key = None
            self._cached_embeddings = None
            self._cached_inputs_meta = None
            if self._model is not None:
                del self._model
                del self._processor
                self._model = None
                self._processor = None
                self._device = None
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def predict_mask(
        self,
        bg_path: Path,
        points: list[tuple[float, float, int]],
        mode: str = "sam",
        feather_px: float = 1.0,
    ) -> np.ndarray:
        """Return uint8 mask (255 = selected foreground occluder, 0 = background) matching bg_path size."""
        img = Image.open(bg_path).convert("RGB")
        w, h = img.size
        if not points:
            return np.zeros((h, w), dtype=np.uint8)

        if mode == "quick":
            mask = self._predict_quick_opencv(np.array(img, dtype=np.uint8), points)
        else:
            mask = self._predict_sam(bg_path, img, points)

        if feather_px > 0.05:
            k = max(3, int(round(feather_px * 2)) * 2 + 1)
            mask = cv2.GaussianBlur(mask, (k, k), float(feather_px))
        return mask

    def _predict_quick_opencv(
        self,
        rgb_u8: np.ndarray,
        points: list[tuple[float, float, int]],
    ) -> np.ndarray:
        """Zero-download fast Lab flood-fill union for positive points minus negative points."""
        h, w = rgb_u8.shape[:2]
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
        pos_mask = np.zeros((h, w), dtype=np.uint8)
        neg_mask = np.zeros((h, w), dtype=np.uint8)

        for x_norm, y_norm, label in points:
            sx = int(np.clip(round(x_norm * (w - 1)), 0, w - 1))
            sy = int(np.clip(round(y_norm * (h - 1)), 0, h - 1))
            ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
            tol = 18
            flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
            cv2.floodFill(
                lab, ff, (sx, sy), 0, loDiff=(tol, tol, tol), upDiff=(tol, tol, tol), flags=flags
            )
            region = ff[1:-1, 1:-1]
            if label == 1:
                pos_mask = np.maximum(pos_mask, region)
            else:
                neg_mask = np.maximum(neg_mask, region)

        out = np.where(neg_mask > 127, 0, pos_mask).astype(np.uint8)
        # Smooth small pinholes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
        return out

    def _predict_sam(
        self,
        bg_path: Path,
        img: Image.Image,
        points: list[tuple[float, float, int]],
    ) -> np.ndarray:
        import torch

        w, h = img.size
        input_points = [[[float(x * w), float(y * h)] for x, y, _ in points]]
        input_labels = [[int(lbl) for _, _, lbl in points]]
        cache_key = (str(bg_path.resolve()), bg_path.stat().st_mtime)

        with self._lock:
            self._ensure_loaded()
            assert self._model is not None and self._processor is not None and self._device is not None

            inputs = self._processor(
                img,
                input_points=input_points,
                input_labels=input_labels,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                if self._cached_key != cache_key or self._cached_embeddings is None:
                    self._cached_embeddings = self._model.get_image_embeddings(
                        inputs["pixel_values"]
                    )
                    self._cached_key = cache_key

                outputs = self._model(
                    image_embeddings=self._cached_embeddings,
                    input_points=inputs["input_points"],
                    input_labels=inputs["input_labels"],
                    multimask_output=True,
                )

            masks = self._processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0]
            scores = outputs.iou_scores.cpu()[0, 0]
            best_idx = int(torch.argmax(scores).item())
            best_mask = masks[0, best_idx].numpy().astype(np.uint8) * 255
            return best_mask


sam_engine = SamOcclusionEngine()
