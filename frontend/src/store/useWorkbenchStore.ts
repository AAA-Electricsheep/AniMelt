import { create } from "zustand";
import type { Cutout } from "../api";

interface CutoutStore {
  project: Cutout | null;
  tool: "view" | "magic_wand" | "matting_erase" | "matting_restore";
  brush: { size: number; wandTolerance: number };
  busy: string | null;
  notice: { level: "success" | "error" | "info"; message: string } | null;
  setProject: (project: Cutout) => void;
  setBusy: (busy: string | null) => void;
  notify: (level: "success" | "error" | "info", message: string) => void;
}

export const useWorkbenchStore = create<CutoutStore>((set) => ({
  project: null,
  tool: "view",
  brush: { size: 36, wandTolerance: 24 },
  busy: null,
  notice: null,
  setProject: (project) => set({ project }),
  setBusy: (busy) => set({ busy }),
  notify: (level, message) => set({ notice: { level, message } }),
}));
