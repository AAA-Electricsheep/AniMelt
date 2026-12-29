from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from PIL import Image, ImageOps

from backend.config import PROJECTS_DIR
from backend.models import ProjectPatch, ProjectState


SCRATCH_PROJECT_ID = "__toolbox_scratch__"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectStore:
    def __init__(self, root: Path = PROJECTS_DIR) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        return self.root / project_id

    def state_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def list_projects(self, include_scratch: bool = False) -> List[ProjectState]:
        items: List[ProjectState] = []
        for p in sorted(self.root.iterdir(), reverse=True):
            if not include_scratch and p.name == SCRATCH_PROJECT_ID:
                continue
            sp = p / "project.json"
            if p.is_dir() and sp.exists():
                try:
                    items.append(ProjectState.model_validate_json(sp.read_text(encoding="utf-8")))
                except Exception:
                    continue
        items.sort(key=lambda x: x.updated_at, reverse=True)
        return items

    def ensure_scratch_project(self) -> ProjectState:
        """Return the hidden scratch project used by standalone toolbox utilities."""
        sp = self.state_path(SCRATCH_PROJECT_ID)
        if sp.exists():
            try:
                return ProjectState.model_validate_json(sp.read_text(encoding="utf-8"))
            except Exception:
                pass
        pdir = self.project_dir(SCRATCH_PROJECT_ID)
        (pdir / "assets").mkdir(parents=True, exist_ok=True)
        (pdir / "masks").mkdir(parents=True, exist_ok=True)
        (pdir / "exports").mkdir(parents=True, exist_ok=True)
        now = _now_iso()
        state = ProjectState(
            id=SCRATCH_PROJECT_ID,
            name="工具箱临时草稿箱",
            created_at=now,
            updated_at=now,
        )
        self.save(state)
        return state

    def reset_scratch_project(self) -> ProjectState:
        """Clear all assets and masks in the hidden scratch project for a clean single-tool launch."""
        pdir = self.project_dir(SCRATCH_PROJECT_ID)
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        return self.ensure_scratch_project()

    def create_project(self, name: str = "未命名实景融合工程") -> ProjectState:
        pid = uuid.uuid4().hex[:10]
        pdir = self.project_dir(pid)
        (pdir / "assets").mkdir(parents=True, exist_ok=True)
        (pdir / "masks").mkdir(parents=True, exist_ok=True)
        (pdir / "exports").mkdir(parents=True, exist_ok=True)
        now = _now_iso()
        state = ProjectState(
            id=pid,
            name=name.strip() or "未命名实景融合工程",
            created_at=now,
            updated_at=now,
        )
        self.save(state)
        return state

    def reset_scratch_project(self) -> ProjectState:
        """Clear all assets and masks in the hidden scratch project for a clean single-tool launch."""
        pdir = self.project_dir(SCRATCH_PROJECT_ID)
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        return self.ensure_scratch_project()

    def get(self, project_id: str) -> ProjectState:
        sp = self.state_path(project_id)
        if not sp.exists():
            raise FileNotFoundError(f"Project {project_id} not found")
        return ProjectState.model_validate_json(sp.read_text(encoding="utf-8"))

    def save(self, state: ProjectState) -> ProjectState:
        state.updated_at = _now_iso()
        sp = self.state_path(state.id)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, sp)
        return state

    def patch(self, project_id: str, patch: ProjectPatch) -> ProjectState:
        state = self.get(project_id)
        for k in patch.model_fields_set:
            setattr(state, k, getattr(patch, k))
        return self.save(state)

    def delete(self, project_id: str) -> None:
        pdir = self.project_dir(project_id)
        if pdir.exists():
            shutil.rmtree(pdir)

    def save_background(
        self,
        project_id: str,
        raw_bytes: bytes,
        original_name: str,
        preview_max_side: int = 1800,
    ) -> ProjectState:
        state = self.get(project_id)
        pdir = self.project_dir(project_id)
        assets = pdir / "assets"
        assets.mkdir(parents=True, exist_ok=True)

        # Remove stale background files of any previous extension before saving new one
        for old_bg in assets.glob("bg_original.*"):
            try:
                old_bg.unlink()
            except Exception:
                pass
        old_preview = assets / "bg_preview.jpg"
        if old_preview.exists():
            try:
                old_preview.unlink()
            except Exception:
                pass

        # Normalize EXIF orientation so portrait photos don't rotate sideways
        tmp_path = assets / f"_tmp_{uuid.uuid4().hex[:6]}"
        tmp_path.write_bytes(raw_bytes)
        try:
            with Image.open(tmp_path) as im:
                im = ImageOps.exif_transpose(im)
                rgb = im.convert("RGB")
                bg_w, bg_h = rgb.size
                ext = Path(original_name).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                    ext = ".jpg"
                bg_filename = f"bg_original{ext}"
                rgb.save(
                    assets / bg_filename,
                    quality=96 if ext in (".jpg", ".jpeg", ".webp") else None,
                )

                # Downsampled preview for smooth canvas interaction
                max_dim = max(bg_w, bg_h)
                if max_dim > preview_max_side:
                    ratio = preview_max_side / float(max_dim)
                    pw = max(1, int(round(bg_w * ratio)))
                    ph = max(1, int(round(bg_h * ratio)))
                    preview = rgb.resize((pw, ph), Image.Resampling.LANCZOS)
                else:
                    pw, ph = bg_w, bg_h
                    preview = rgb
                preview.save(assets / "bg_preview.jpg", format="JPEG", quality=92)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        state.bg_filename = bg_filename
        state.bg_width = bg_w
        state.bg_height = bg_h
        state.preview_width = pw
        state.preview_height = ph
        return self.save(state)
