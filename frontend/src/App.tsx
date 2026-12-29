import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { api, initApiBase } from "./api";
import { CanvasWorkspace, type CanvasActions } from "./components/CanvasWorkspace";
import { GlobalOverlays } from "./components/GlobalOverlays";
import { HeaderBar } from "./components/HeaderBar";
import { CommandPalette } from "./components/hub/CommandPalette";
import { ToolboxHub } from "./components/hub/ToolboxHub";
import { AtomicToolSidebar } from "./components/tool/AtomicToolSidebar";
import { RelayFooter } from "./components/tool/RelayFooter";
import { ToolHeaderBar } from "./components/tool/ToolHeaderBar";
import { CreateProjectModal } from "./components/ui/CreateProjectModal";
import { PsdImportModal } from "./components/ui/PsdImportModal";
import { WorkflowSidebar } from "./components/WorkflowSidebar";
import { useWorkbenchStore } from "./store/useWorkbenchStore";
import { TOOL_BY_ID } from "./tools/registry";
import type { AtomicToolId, ToolId } from "./tools/types";
import type { ProjectState } from "./types";

const SettingsModal = lazy(() =>
  import("./components/SettingsModal").then((m) => ({ default: m.SettingsModal }))
);
const ExportModal = lazy(() =>
  import("./components/ExportModal").then((m) => ({ default: m.ExportModal }))
);

export default function App() {
  const {
    viewMode,
    activeToolId,
    projectId,
    bgFilename,
    hasCutout,
    cutoutVersion,
    projectsCount,
    setHealth,
    setProjects,
    setProject,
    setScratchProject,
    setLastWorkbenchProjectId,
    openHub,
    openTool,
    openWorkbench,
    setPendingPasteFile,
    notify,
  } = useWorkbenchStore(
    useShallow((s) => ({
      viewMode: s.viewMode,
      activeToolId: s.activeToolId,
      projectId: s.project?.id ?? null,
      bgFilename: s.project?.bg_filename ?? null,
      hasCutout: Boolean(s.project?.has_cutout),
      cutoutVersion: s.project?.cutout_version ?? 0,
      projectsCount: s.projects.length,
      setHealth: s.setHealth,
      setProjects: s.setProjects,
      setProject: s.setProject,
      setScratchProject: s.setScratchProject,
      setLastWorkbenchProjectId: s.setLastWorkbenchProjectId,
      openHub: s.openHub,
      openTool: s.openTool,
      openWorkbench: s.openWorkbench,
      setPendingPasteFile: s.setPendingPasteFile,
      notify: s.notify,
    }))
  );

  const actionsRef = useRef<CanvasActions | null>(null);
  const patchTimerRef = useRef<number | null>(null);
  const pendingPatchRef = useRef<Partial<ProjectState>>({});
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [isRelayedSession, setIsRelayedSession] = useState(false);

  // Initial load: resolve Tauri backend URL (if desktop) -> health + projects + hidden scratch workspace
  useEffect(() => {
    (async () => {
      try {
        await initApiBase();
        const [h, list, scratch] = await Promise.all([
          api.health(),
          api.listProjects(),
          api.getScratchProject(),
        ]);
        setHealth(h);
        setProjects(list);
        setScratchProject(scratch);
        if (list.length > 0) {
          setLastWorkbenchProjectId(list[0].id);
          setProject(list[0]);
        } else {
          const created = await api.createProject("默认实景融合工程");
          setProjects([created]);
          setLastWorkbenchProjectId(created.id);
          setProject(created);
        }
      } catch (err) {
        notify("error", `连接后端失败，请确认 FastAPI 已启动: ${(err as Error).message}`);
      }
    })();
  }, [setHealth, setProjects, setProject, setScratchProject, setLastWorkbenchProjectId, notify]);

  // Global Ctrl+K / Cmd+K Command Palette shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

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

  // Global Ctrl+V clipboard paste support (Photoshop -> AniMelt quick handoff)
  useEffect(() => {
    const onPaste = async (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      const items = e.clipboardData?.items;
      if (!items) return;
      const imgItem = Array.from(items).find((it) => it.type.startsWith("image/"));
      if (!imgItem) return;
      const file = imgItem.getAsFile();
      if (!file) return;

      const storeState = useWorkbenchStore.getState();
      if (storeState.viewMode === "hub") {
        e.preventDefault();
        setPendingPasteFile(file);
        storeState.notify("info", "已捕获剪贴板图片，请在上方选择要打开的工具");
        return;
      }

      const curProj = storeState.project;
      if (!curProj) return;
      e.preventDefault();

      try {
        if (storeState.viewMode === "tool" && storeState.activeToolId) {
          const tid = storeState.activeToolId;
          const meta = TOOL_BY_ID[tid];
          if (tid === "depth" || tid === "film_grade" || (tid === "sam" && !curProj.bg_filename)) {
            storeState.setBusy(`从剪贴板导入到「${meta.title}」...`);
            const updated = await api.uploadBackground(curProj.id, file);
            storeState.setProject(updated);
            storeState.setScratchProject(updated);
            storeState.notify("success", `已粘贴底图到「${meta.title}」`);
          } else if (tid === "matting" || tid === "upscale" || !curProj.has_cutout) {
            storeState.setBusy(`从剪贴板导入角色到「${meta.title}」...`);
            const updated = await api.uploadCharacter(curProj.id, file);
            storeState.setProject(updated);
            storeState.setScratchProject(updated);
            storeState.notify("success", `已粘贴角色到「${meta.title}」`);
          } else {
            storeState.setBusy(`从剪贴板导入底图到「${meta.title}」...`);
            const updated = await api.uploadBackground(curProj.id, file);
            storeState.setProject(updated);
            storeState.setScratchProject(updated);
            storeState.notify("success", `已粘贴参考底图到「${meta.title}」`);
          }
          return;
        }
        if (storeState.step === "cutout" || (!curProj.bg_filename && storeState.step !== "grade")) {
          storeState.setBusy("从剪贴板导入角色并自动抠图中...");
          const updated = await api.uploadCharacter(curProj.id, file);
          storeState.setProject(updated);
          storeState.setStep("cutout");
          storeState.notify("success", "已粘贴图片并完成 AI 抠图");
        } else if (!curProj.bg_filename && storeState.step === "grade") {
          storeState.setBusy("从剪贴板导入底图...");
          const updated = await api.uploadBackground(curProj.id, file);
          storeState.setProject(updated);
          storeState.notify("success", "已粘贴图片作为底图");
        } else {
          storeState.setBusy("从剪贴板更新角色并自动抠图中...");
          const updated = await api.uploadCharacter(curProj.id, file);
          storeState.setProject(updated);
          storeState.notify("success", "已用剪贴板图片更新角色");
        }
      } catch (err) {
        storeState.notify("error", `剪贴板导入失败: ${(err as Error).message}`);
      } finally {
        storeState.setBusy(null);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  const handleCreateProject = useCallback(
    async (name: string) => {
      try {
        await actionsRef.current?.flushDirtyLayers();
        const created = await api.createProject(name);
        const current = useWorkbenchStore.getState().projects;
        setProjects([created, ...current]);
        setLastWorkbenchProjectId(created.id);
        setProject(created);
        useWorkbenchStore.getState().setStep("source");
        notify("success", `已创建工程「${created.name}」`);
      } catch (err) {
        notify("error", `创建工程失败: ${(err as Error).message}`);
        throw err;
      }
    },
    [setProjects, setProject, setLastWorkbenchProjectId, notify]
  );

  const handleOpenTarget = useCallback(
    async (targetId: ToolId, pastedFile?: File | null, isHandoff = false) => {
      const st = useWorkbenchStore.getState();
      try {
        if (st.viewMode !== "hub") {
          await actionsRef.current?.flushDirtyLayers();
        }
        if (targetId === "workbench") {
          let activeProj = st.project;
          if (!isHandoff) {
            const targetIdToLoad = st.lastWorkbenchProjectId || st.projects[0]?.id;
            if (targetIdToLoad && st.project?.id !== targetIdToLoad) {
              activeProj = await api.getProject(targetIdToLoad);
              setProject(activeProj);
            }
          }
          openWorkbench();
          if (!activeProj?.bg_filename) {
            useWorkbenchStore.getState().setStep("source");
            notify(
              "info",
              activeProj?.has_cutout
                ? "已带入角色，完整工作台还需先导入背景图或 .psd"
                : "当前工程尚未导入背景图，请先导入实景底图或 .psd"
            );
          } else if (isHandoff) {
            notify("info", "已接力当前产物进入「实景融合完整工作台」");
          }
          return;
        }

        // Remember user's active workbench project when jumping out to standalone tools
        if (st.viewMode === "workbench" && st.project && st.project.id !== "__toolbox_scratch__") {
          setLastWorkbenchProjectId(st.project.id);
        }

        // Direct single-tool launch starts clean (do NOT carry stale scratch draft by default).
        // Only explicit "Send to Next Tool" handoff preserves current scratch assets.
        const scratch = isHandoff
          ? await api.getScratchProject()
          : await api.resetScratchProject();
        setScratchProject(scratch);
        setProject(scratch);
        st.setTransformLocked(false);

        const meta = TOOL_BY_ID[targetId];
        st.setStep(meta.workbenchStep);
        if (targetId === "matting") {
          st.setTool("magic_wand");
        } else if (targetId === "sam") {
          st.setTool("sam_occlude");
        } else if (targetId === "contact_shadow") {
          st.setTool("brush_contact");
        } else {
          st.setTool("move");
        }
        setIsRelayedSession(isHandoff);
        openTool(targetId);

        if (isHandoff) {
          notify("info", `已接力当前产物进入「${meta.title}」`);
        }

        if (pastedFile) {
          if (targetId === "depth" || targetId === "film_grade") {
            st.setBusy("正在载入剪贴板图片...");
            const updated = await api.uploadBackground(scratch.id, pastedFile);
            setScratchProject(updated);
            setProject(updated);
            notify("success", `已载入图片到「${meta.title}」`);
          } else {
            st.setBusy("正在载入剪贴板图片并准备处理...");
            const updated = await api.uploadCharacter(scratch.id, pastedFile);
            setScratchProject(updated);
            setProject(updated);
            notify("success", `已载入图片到「${meta.title}」`);
          }
        }
      } catch (err) {
        notify("error", `打开工具失败: ${(err as Error).message}`);
      } finally {
        useWorkbenchStore.getState().setBusy(null);
      }
    },
    [openTool, openWorkbench, setLastWorkbenchProjectId, setProject, setScratchProject, notify]
  );

  const handleBackToHub = useCallback(async () => {
    try {
      await actionsRef.current?.flushDirtyLayers();
    } catch {
      // ignore flush errors while exiting
    }
    const st = useWorkbenchStore.getState();
    if (st.viewMode === "workbench" && st.project && st.project.id !== "__toolbox_scratch__") {
      setLastWorkbenchProjectId(st.project.id);
    }
    openHub();
  }, [openHub, setLastWorkbenchProjectId]);

  const activeAtomicTool: AtomicToolId | null =
    viewMode === "tool" ? activeToolId : null;

  return (
    <div className="h-screen w-screen flex flex-col bg-[#0e0e10] text-zinc-100 overflow-hidden">
      {viewMode === "hub" ? (
        <ToolboxHub
          onOpenTool={(id, pasted) => handleOpenTarget(id, pasted, false)}
          onOpenSettings={() => setSettingsOpen(true)}
          onOpenCommandPalette={() => setPaletteOpen(true)}
        />
      ) : (
        <>
          {activeAtomicTool ? (
            <ToolHeaderBar
              toolId={activeAtomicTool}
              isRelayed={isRelayedSession}
              onBackToHub={handleBackToHub}
              onOpenCommandPalette={() => setPaletteOpen(true)}
              onOpenSettings={() => setSettingsOpen(true)}
            />
          ) : (
            <HeaderBar
              actionsRef={actionsRef}
              onOpenCreateProject={() => setCreateModalOpen(true)}
              onOpenSettings={() => setSettingsOpen(true)}
              onOpenExport={() => setExportOpen(true)}
              onBackToHub={handleBackToHub}
            />
          )}

          <main className="flex-1 flex min-h-0">
            <CanvasWorkspace actionsRef={actionsRef} onPersistPatch={handlePersistPatch} />
            {activeAtomicTool ? (
              <AtomicToolSidebar
                toolId={activeAtomicTool}
                actionsRef={actionsRef}
                onPersistPatch={handlePersistPatch}
                onOpenSettings={() => setSettingsOpen(true)}
              />
            ) : (
              <WorkflowSidebar
                actionsRef={actionsRef}
                onPersistPatch={handlePersistPatch}
                onOpenSettings={() => setSettingsOpen(true)}
              />
            )}
          </main>

          {activeAtomicTool && (
            <RelayFooter
              toolId={activeAtomicTool}
              actionsRef={actionsRef}
              onBackToHub={handleBackToHub}
              onHandoff={(tid) => handleOpenTarget(tid, null, true)}
              onOpenExport={() => setExportOpen(true)}
            />
          )}
        </>
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onSelectTool={(id) => handleOpenTarget(id, null, viewMode === "tool")}
      />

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
      <PsdImportModal />
      <GlobalOverlays />
    </div>
  );
}
