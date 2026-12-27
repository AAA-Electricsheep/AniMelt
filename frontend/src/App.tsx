import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { api, initApiBase } from "./api";
import { CanvasWorkspace, type CanvasActions } from "./components/CanvasWorkspace";
import { GlobalOverlays } from "./components/GlobalOverlays";
import { HeaderBar } from "./components/HeaderBar";
import { CreateProjectModal } from "./components/ui/CreateProjectModal";
import { WorkflowSidebar } from "./components/WorkflowSidebar";
import { useWorkbenchStore } from "./store/useWorkbenchStore";
import type { ProjectState } from "./types";

const SettingsModal = lazy(() =>
  import("./components/SettingsModal").then((m) => ({ default: m.SettingsModal }))
);
const ExportModal = lazy(() =>
  import("./components/ExportModal").then((m) => ({ default: m.ExportModal }))
);

export default function App() {
  const {
    projectId,
    bgFilename,
    hasCutout,
    cutoutVersion,
    projectsCount,
    setHealth,
    setProjects,
    setProject,
    notify,
  } = useWorkbenchStore(
    useShallow((s) => ({
      projectId: s.project?.id ?? null,
      bgFilename: s.project?.bg_filename ?? null,
      hasCutout: Boolean(s.project?.has_cutout),
      cutoutVersion: s.project?.cutout_version ?? 0,
      projectsCount: s.projects.length,
      setHealth: s.setHealth,
      setProjects: s.setProjects,
      setProject: s.setProject,
      notify: s.notify,
    }))
  );

  const actionsRef = useRef<CanvasActions | null>(null);
  const patchTimerRef = useRef<number | null>(null);
  const pendingPatchRef = useRef<Partial<ProjectState>>({});
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);

  // Initial load: resolve Tauri backend URL (if desktop) -> health + projects
  useEffect(() => {
    (async () => {
      try {
        await initApiBase();
        const [h, list] = await Promise.all([api.health(), api.listProjects()]);
        setHealth(h);
        setProjects(list);
        if (list.length > 0) {
          setProject(list[0]);
        } else {
          const created = await api.createProject("默认实景融合工程");
          setProjects([created]);
          setProject(created);
        }
      } catch (err) {
        notify("error", `连接后端失败，请确认 FastAPI 已启动: ${(err as Error).message}`);
      }
    })();
  }, [setHealth, setProjects, setProject, notify]);

  // Clear pending patch buffer when switching projects or when bg/character asset resets
  // so a stale 280ms debounced PATCH can never overwrite a just-cleared/replaced asset on disk!
  useEffect(() => {
    if (patchTimerRef.current) {
      window.clearTimeout(patchTimerRef.current);
      patchTimerRef.current = null;
    }
    pendingPatchRef.current = {};
  }, [projectId, bgFilename, hasCutout, cutoutVersion]);

  const handlePersistPatch = useCallback(
    (patch: Partial<ProjectState>) => {
      if (!projectId) return;
      const targetProjectId = projectId;
      pendingPatchRef.current = { ...pendingPatchRef.current, ...patch };
      if (patchTimerRef.current) window.clearTimeout(patchTimerRef.current);
      patchTimerRef.current = window.setTimeout(async () => {
        const merged = pendingPatchRef.current;
        pendingPatchRef.current = {};
        try {
          const updated = await api.patchProject(targetProjectId, merged);
          const cur = useWorkbenchStore.getState().project;
          if (
            cur &&
            cur.id === targetProjectId &&
            updated.recommended_gen_size !== cur.recommended_gen_size
          ) {
            setProject({ ...cur, recommended_gen_size: updated.recommended_gen_size });
          }
        } catch (err) {
          console.error(err);
        }
      }, 280);
    },
    [projectId, setProject]
  );

  const handleCreateProject = useCallback(
    async (name: string) => {
      try {
        await actionsRef.current?.flushDirtyLayers();
        const created = await api.createProject(name);
        const current = useWorkbenchStore.getState().projects;
        setProjects([created, ...current]);
        setProject(created);
        useWorkbenchStore.getState().setStep("source");
        notify("success", `已创建工程「${created.name}」`);
      } catch (err) {
        notify("error", `创建工程失败: ${(err as Error).message}`);
        throw err;
      }
    },
    [setProjects, setProject, notify]
  );

  return (
    <div className="h-screen w-screen flex flex-col bg-[#0e0e10] text-zinc-100 overflow-hidden">
      <HeaderBar
        actionsRef={actionsRef}
        onOpenCreateProject={() => setCreateModalOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenExport={() => setExportOpen(true)}
      />

      <main className="flex-1 flex min-h-0">
        <CanvasWorkspace actionsRef={actionsRef} onPersistPatch={handlePersistPatch} />
        <WorkflowSidebar
          actionsRef={actionsRef}
          onPersistPatch={handlePersistPatch}
          onOpenSettings={() => setSettingsOpen(true)}
        />
      </main>

      <Suspense fallback={null}>
        {settingsOpen && (
          <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
        )}
        {exportOpen && (
          <ExportModal
            open={exportOpen}
            onClose={() => setExportOpen(false)}
            actionsRef={actionsRef}
          />
        )}
      </Suspense>
      <CreateProjectModal
        open={createModalOpen}
        defaultName={`实景融合_${projectsCount + 1}`}
        onClose={() => setCreateModalOpen(false)}
        onCreate={handleCreateProject}
      />
      <GlobalOverlays />
    </div>
  );
}
