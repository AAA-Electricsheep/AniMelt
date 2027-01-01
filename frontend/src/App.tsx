import { useRef, useState, type DragEvent } from "react";
import { Download, Eraser, ImagePlus, MousePointer2, Paintbrush, ScanLine, Undo2, WandSparkles } from "lucide-react";
import { api, type Cutout, type EdgeSettings } from "./api";
import { StandaloneCutoutEditor } from "./components/canvas/StandaloneCutoutEditor";
import { SliderField } from "./components/ui/SliderField";
import { useWorkbenchStore } from "./store/useWorkbenchStore";

const tools = [
  { id: "view", title: "查看", icon: MousePointer2, hint: "滚轮缩放 · 右键或中键拖动画布" },
  { id: "magic_wand", title: "魔棒", icon: WandSparkles, hint: "点击残留背景 · 滚轮缩放 · 右键或中键拖动" },
  { id: "matting_erase", title: "擦除", icon: Eraser, hint: "左键涂抹擦除 · 滚轮缩放 · 右键或中键拖动" },
  { id: "matting_restore", title: "还原", icon: Paintbrush, hint: "左键涂抹还原 · 滚轮缩放 · 右键或中键拖动" },
] as const;

const baseButton = "inline-flex min-h-9 items-center justify-center gap-2 rounded-md px-3 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40";
const secondary = `${baseButton} border border-white/10 bg-white/[0.04] hover:enabled:bg-white/[0.09]`;
const primary = `${baseButton} bg-zinc-100 text-zinc-950 hover:enabled:bg-white`;

function downloadPng(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

export default function App() {
  const state = useWorkbenchStore();
  const { project, busy, notice, tool, brush, notify, setBusy, setProject } = state;
  const fileInput = useRef<HTMLInputElement>(null);
  const dragDepth = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [edgeDraft, setEdgeDraft] = useState<EdgeSettings | null>(null);
  const edges = edgeDraft ?? project?.settings;

  async function run(message: string, operation: () => Promise<void>) {
    if (useWorkbenchStore.getState().busy) return;
    setBusy(message);
    useWorkbenchStore.setState({ notice: null });
    try {
      await operation();
    } catch (error) {
      const message = typeof error === "string" ? error : error instanceof Error && error.message !== "Failed to fetch"
        ? error.message : "无法连接本地抠图服务，请检查 Python 依赖后重启工具。";
      notify("error", message);
    } finally {
      setBusy(null);
    }
  }

  function importFile(file: File) {
    void run("正在抠图，首次运行可能需要下载模型…", async () => {
      const result = await api.importImage(file);
      setProject(result);
      setEdgeDraft(null);
      useWorkbenchStore.setState({ tool: "view" });
      notify("success", "抠图已完成，可修边或导出 PNG。");
    });
  }

  function leaveDrop(event: DragEvent) {
    event.preventDefault();
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (!dragDepth.current) setDragging(false);
  }

  function pickFile() {
    if (!useWorkbenchStore.getState().busy) fileInput.current?.click();
  }

  function save(project: Cutout) {
    void run("正在准备 PNG…", async () => {
      const stem = project.name.replace(/\.[^.]+$/, "") || "cutout";
      const filename = `${stem}-cutout.png`;
      const blob = await api.exportImage(project.id);
      if ("__TAURI_INTERNALS__" in window) {
        const { invoke } = await import("@tauri-apps/api/core");
        const saved = await invoke<boolean>("save_png", await blob.arrayBuffer(), {
          headers: { "x-filename": encodeURIComponent(filename) },
        });
        if (!saved) return;
        notify("success", "透明 PNG 已保存。");
      } else {
        downloadPng(blob, filename);
        notify("success", "透明 PNG 已发送到浏览器下载。");
      }
    });
  }

  return (
    <main
      className="flex h-dvh min-h-0 flex-col bg-[#0e0e10] text-zinc-100"
      onDragEnter={(event) => {
        event.preventDefault();
        if (!event.dataTransfer.types.includes("Files")) return;
        dragDepth.current += 1;
        setDragging(true);
      }}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={leaveDrop}
      onDrop={(event) => {
        event.preventDefault();
        dragDepth.current = 0;
        setDragging(false);
        const file = event.dataTransfer.files[0];
        if (file) importFile(file);
      }}
    >
      <input
        ref={fileInput}
        type="file"
        accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) importFile(file);
        }}
      />
      <header className="flex min-h-14 items-center justify-between gap-4 border-b border-white/[0.07] bg-[#121214] px-5">
        <div className="flex min-w-0 items-center gap-3">
          <ScanLine className="size-5 shrink-0 text-zinc-300" aria-hidden />
          <h1 className="shrink-0 text-sm font-semibold">AniMelt 抠图</h1>
          {project && <span className="truncate border-l border-white/10 pl-3 text-xs text-zinc-400" title={project.name}>{project.name}</span>}
        </div>
        {project && (
          <div className="flex shrink-0 gap-2" title={busy ?? undefined}>
            <button className={secondary} disabled={!!busy} onClick={pickFile}><ImagePlus size={16} />导入图片</button>
            <button className={primary} disabled={!!busy} onClick={() => save(project)}><Download size={16} />导出透明 PNG</button>
          </div>
        )}
      </header>
      <div className="flex min-h-0 flex-1">
        <section className="relative min-w-0 flex-1 overflow-hidden studio-canvas-bg" aria-label="抠图画布">
          {project ? <StandaloneCutoutEditor key={project.id} /> : (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 p-6 text-center">
              <ImagePlus className="size-9 text-zinc-500" strokeWidth={1.4} aria-hidden />
              <div>
                <h2 className="text-lg font-semibold">导入图片开始抠图</h2>
                <p className="mt-1 text-sm text-zinc-400">拖入 PNG、JPG 或 WebP，自动去除背景。</p>
              </div>
              <button className={primary} disabled={!!busy} title={busy ?? undefined} onClick={pickFile}>选择图片</button>
            </div>
          )}
          {dragging && <div className="pointer-events-none absolute inset-3 z-30 grid place-items-center rounded-md border border-dashed border-zinc-400 bg-[#141416]/95 text-sm">{busy ?? "松开鼠标导入图片"}</div>}
        </section>
        {project && edges && (
          <aside className="w-64 shrink-0 overflow-y-auto border-l border-white/[0.07] bg-[#141416] p-4" aria-label="修边工具">
            <fieldset disabled={!!busy} title={busy ?? undefined} className="min-w-0 disabled:opacity-50">
              <legend className="mb-3 text-sm font-semibold">修边工具</legend>
              <div className="grid grid-cols-2 gap-2">
                {tools.map(({ id, title, icon: Icon }) => (
                  <button key={id} aria-pressed={tool === id} className={`${secondary} aria-pressed:border-white/30 aria-pressed:bg-white/10`}
                    onClick={() => useWorkbenchStore.setState({ tool: id })}>
                    <Icon size={15} />{title}
                  </button>
                ))}
              </div>
              {tool === "magic_wand" && (
                <div className="mt-4"><SliderField label="魔棒容差" value={brush.wandTolerance} min={1} max={100} step={1} defaultValue={24}
                  onChange={(wandTolerance) => useWorkbenchStore.setState({ brush: { ...brush, wandTolerance } })} /></div>
              )}
              {(tool === "matting_erase" || tool === "matting_restore") && (
                <div className="mt-4"><SliderField label="画笔大小" value={brush.size} min={4} max={128} step={1} defaultValue={36}
                  onChange={(size) => useWorkbenchStore.setState({ brush: { ...brush, size } })} /></div>
              )}
              <button className={`${secondary} mt-4 w-full`} disabled={!project.undo_count}
                title={project.undo_count ? undefined : "还没有可以撤销的笔画或魔棒操作"}
                onClick={() => void run("正在撤销…", async () => setProject(await api.undo(project.id)))}>
                <Undo2 size={15} />撤销笔画
              </button>
              <details className="mt-5 border-t border-white/[0.07] pt-4">
                <summary className="cursor-pointer text-sm text-zinc-200">边缘选项</summary>
                <div className="mt-4 space-y-3 text-sm text-zinc-300">
                  <SliderField label="收边" value={edges.erode_px} min={0} max={3} step={0.1} defaultValue={0}
                    onChange={(erode_px) => setEdgeDraft({ ...edges, erode_px })} />
                  <label className="flex items-center gap-2"><input type="checkbox" checked={edges.decontaminate} onChange={(event) => setEdgeDraft({ ...edges, decontaminate: event.target.checked })} />清理边缘杂色</label>
                  <label className="flex items-center gap-2"><input type="checkbox" checked={edges.remove_islands} onChange={(event) => setEdgeDraft({ ...edges, remove_islands: event.target.checked })} />去除零散小块</label>
                  <p className="text-xs text-zinc-400">点击数值或双击滑块复位。</p>
                  <button className={`${secondary} w-full`} onClick={() => void run("正在处理边缘…", async () => {
                    setProject(await api.edges(project.id, edges));
                    setEdgeDraft(null);
                    notify("success", "边缘设置已应用。");
                  })}>应用边缘设置</button>
                </div>
              </details>
            </fieldset>
          </aside>
        )}
      </div>
      <footer className="flex min-h-10 items-center justify-between gap-4 border-t border-white/[0.07] bg-[#121214] px-5 text-xs text-zinc-400">
        <div className={notice?.level === "error" && !busy ? "text-rose-300" : ""} role="status" aria-live="polite">
          {busy ?? notice?.message ?? (project ? `${project.width} × ${project.height}` : "支持原尺寸透明 PNG 导出")}
        </div>
        {project && <span className="shrink-0">{tools.find((item) => item.id === tool)?.hint}{tool !== "view" ? " · 双击滑块复位" : ""}</span>}
      </footer>
    </main>
  );
}
