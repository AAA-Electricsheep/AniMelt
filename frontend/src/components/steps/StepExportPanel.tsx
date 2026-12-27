import React, { useRef, useState } from "react";
import { Download, FolderOpen, Upload } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import type { CanvasActions } from "../CanvasWorkspace";
import { SectionCard } from "../SectionCard";
import { SegmentedControl } from "../ui/SegmentedControl";
import { SliderField } from "../ui/SliderField";

interface Props {
  actionsRef: React.MutableRefObject<CanvasActions | null>;
}

export const StepExportPanel: React.FC<Props> = ({ actionsRef }) => {
  const {
    project,
    projects,
    lastExportByProject,
    setProjects,
    setProject,
    setBusy,
    notify,
    setLastExport,
  } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      projects: s.projects,
      lastExportByProject: s.lastExportByProject,
      setProjects: s.setProjects,
      setProject: s.setProject,
      setBusy: s.setBusy,
      notify: s.notify,
      setLastExport: s.setLastExport,
    }))
  );

  const [exportMode, setExportMode] = useState<"aligned" | "original">("original");
  const [exportMaxSide, setExportMaxSide] = useState(3500);
  const [exportFormat, setExportFormat] = useState<"png" | "jpeg">("png");
  const bundleInputRef = useRef<HTMLInputElement>(null);

  if (!project) return null;
  const lastExport = lastExportByProject[project.id] ?? null;

  const handleExport = async () => {
    try {
      setBusy("正在高分辨率合成导出...");
      await actionsRef.current?.flushDirtyLayers();
      const res = await api.exportProject(project.id, {
        mode: exportMode,
        max_side: exportMaxSide,
        format: exportFormat,
        quality: 95,
      });
      setLastExport(project.id, {
        filename: res.filename,
        url: resolveApiUrl(res.url),
        path: res.path,
      });
      notify("success", `导出完成：${res.filename}`);
    } catch (err) {
      notify("error", `导出失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleImportBundle = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      setBusy("正在恢复工程包...");
      const imported = await api.importBundle(file);
      setProjects([imported, ...projects]);
      setProject(imported);
      notify("success", `已恢复工程「${imported.name}」`);
    } catch (err) {
      notify("error", `工程包导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
      e.target.value = "";
    }
  };

  return (
    <>
      <input
        ref={bundleInputRef}
        type="file"
        accept=".zip"
        className="hidden"
        onChange={handleImportBundle}
      />

      <SectionCard title="导出图像">
        <SegmentedControl
          value={exportMode}
          options={[
            { value: "original", label: "原图尺寸" },
            { value: "aligned", label: "限制长边" },
          ]}
          onChange={setExportMode}
        />

        {exportMode === "aligned" ? (
          <SliderField
            label="长边像素"
            value={exportMaxSide}
            min={1500}
            max={5000}
            step={100}
            defaultValue={3500}
            displayValue={`${exportMaxSide} px`}
            onChange={setExportMaxSide}
          />
        ) : (
          <div className="flex justify-between text-[11px] text-zinc-400">
            <span>输出尺寸</span>
            <span className="font-mono text-zinc-200">
              {project.bg_width || "?"} × {project.bg_height || "?"}
            </span>
          </div>
        )}

        <SegmentedControl
          value={exportFormat}
          options={[
            { value: "png", label: "PNG" },
            { value: "jpeg", label: "JPEG" },
          ]}
          onChange={setExportFormat}
        />

        <button
          type="button"
          onClick={handleExport}
          disabled={!project.bg_filename}
          title={!project.bg_filename ? "还差：先在步骤 1 导入实景底图" : "合成并导出成品图像"}
          className="w-full h-9 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-30 disabled:cursor-not-allowed text-zinc-950 font-medium flex items-center justify-center gap-1.5 transition"
        >
          <Download className="w-3.5 h-3.5" />
          <span>合成并导出</span>
        </button>

        {!project.bg_filename && (
          <p className="text-[10.5px] text-zinc-500 text-center">还差：先导入实景底图</p>
        )}
        {project.bg_filename && !project.has_cutout && (
          <p className="text-[10.5px] text-zinc-500 text-center">
            提示：当前尚未导入角色，导出将仅包含底图
          </p>
        )}

        {lastExport && (
          <div className="space-y-2 pt-2 border-t border-white/[0.06]">
            <div className="text-[10px] text-zinc-500 font-mono truncate" title={lastExport.path}>
              {lastExport.filename}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={async () => {
                  try {
                    await api.downloadBlobUrl(lastExport.url, lastExport.filename);
                    notify("success", `已保存 ${lastExport.filename}`);
                  } catch (err) {
                    notify("error", (err as Error).message);
                  }
                }}
                className="h-8 rounded-md bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100 font-medium flex items-center justify-center gap-1 text-[11px] transition"
              >
                <Download className="w-3.5 h-3.5" />
                <span>下载</span>
              </button>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await api.revealExport(project.id, lastExport.filename);
                  } catch (err) {
                    notify("error", (err as Error).message);
                  }
                }}
                className="h-8 rounded-md bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 flex items-center justify-center gap-1 text-[11px] transition"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                <span>打开目录</span>
              </button>
            </div>
          </div>
        )}
      </SectionCard>

      <SectionCard title="工程归档" badge=".zip">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={async () => {
              try {
                await api.downloadBlobUrl(
                  api.bundleDownloadUrl(project.id),
                  `project_${project.id}.zip`
                );
                notify("success", "工程包已导出");
              } catch (err) {
                notify("error", (err as Error).message);
              }
            }}
            className="h-8 rounded-md bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 flex items-center justify-center gap-1 text-[11px] transition"
          >
            <Download className="w-3.5 h-3.5" />
            <span>导出工程</span>
          </button>
          <button
            type="button"
            onClick={() => bundleInputRef.current?.click()}
            className="h-8 rounded-md bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 flex items-center justify-center gap-1 text-[11px] transition"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>导入工程</span>
          </button>
        </div>
      </SectionCard>
    </>
  );
};
