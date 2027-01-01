import React, { useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";

export const StandaloneCutoutEditor: React.FC = () => {
  const { project, tool, brush, setProject, setBusy, notify } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      tool: s.tool,
      brush: s.brush,
      setProject: s.setProject,
      setBusy: s.setBusy,
      notify: s.notify,
    }))
  );

  const imgRef = useRef<HTMLImageElement>(null);
  const strokeRef = useRef<Array<{ u: number; v: number }>>([]);
  const panStartRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  const [painting, setPainting] = useState(false);
  const [panning, setPanning] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [previewPath, setPreviewPath] = useState<Array<{ x: number; y: number }>>([]);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);

  if (!project) return null;

  const isWand = tool === "magic_wand";
  const isErase = tool === "matting_erase";
  const isRestore = tool === "matting_restore";
  const isBrush = isErase || isRestore;

  const getRel = (e: React.PointerEvent<HTMLDivElement>) => {
    const img = imgRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const lx = (e.clientX - rect.left) / zoom;
    const ly = (e.clientY - rect.top) / zoom;
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { lx, ly, u, v, rect };
  };

  const handlePointerDown = async (e: React.PointerEvent<HTMLDivElement>) => {
    // Middle or right mouse button pans when zoomed in
    if (e.button === 1 || e.button === 2) {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      setPanning(true);
      panStartRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
      return;
    }
    if (e.button !== 0 || useWorkbenchStore.getState().busy) return;

    const rel = getRel(e);
    if (!rel) return;

    if (isWand) {
      try {
        setBusy("魔棒清底中...");
        const res = await api.magicWand(project.id, rel.u, rel.v, brush.wandTolerance);
        setProject(res.state);
        if (res.removed_pixels > 0) {
          notify("success", `魔棒已清除 ${res.removed_pixels} 像素背景`);
        } else {
          notify("info", "点击区域未命中可清除像素（可调大容差或改用橡皮擦）");
        }
      } catch (err) {
        notify("error", `魔棒清底失败: ${(err as Error).message}`);
      } finally {
        setBusy(null);
      }
      return;
    }

    if (isBrush) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setPainting(true);
      strokeRef.current = [{ u: rel.u, v: rel.v }];
      setPreviewPath([{ x: rel.lx, y: rel.ly }]);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (panning && panStartRef.current) {
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      setPan({ x: panStartRef.current.px + dx, y: panStartRef.current.py + dy });
      return;
    }

    const rel = getRel(e);
    if (!rel) {
      setCursor(null);
      return;
    }
    setCursor({ x: rel.lx, y: rel.ly });
    if (!painting || !isBrush) return;
    const last = strokeRef.current[strokeRef.current.length - 1];
    if (!last || Math.hypot(rel.u - last.u, rel.v - last.v) > 0.002) {
      strokeRef.current.push({ u: rel.u, v: rel.v });
      setPreviewPath((prev) => [...prev, { x: rel.lx, y: rel.ly }]);
    }
  };

  const handlePointerUp = async () => {
    if (panning) {
      setPanning(false);
      panStartRef.current = null;
      return;
    }
    if (!painting) return;
    setPainting(false);
    const pts = strokeRef.current.slice();
    strokeRef.current = [];
    setPreviewPath([]);
    if (pts.length === 0 || useWorkbenchStore.getState().busy) return;

    const img = imgRef.current;
    const dispMax = img ? Math.max(1, Math.max(img.clientWidth, img.clientHeight)) : 512;
    const radiusNorm = Math.max(0.002, Math.min(0.25, (brush.size * 0.5) / dispMax));
    const mode: "erase" | "restore" = isErase ? "erase" : "restore";

    try {
      setBusy(isErase ? "正在擦除残留区域..." : "正在还原涂抹区域...");
      const res = await api.applyMattingBrush(project.id, pts, radiusNorm, mode);
      setProject(res.state);
      notify("success", isErase ? "已擦除涂抹残留（可点撤销回退）" : "已从原图还原涂抹区域");
    } catch (err) {
      notify("error", `${isErase ? "擦除" : "还原"}失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    setZoom((z) => {
      const next = Math.max(0.5, Math.min(6, Number((z * factor).toFixed(3))));
      if (next <= 1.01 && next >= 0.99) setPan({ x: 0, y: 0 });
      return next;
    });
  };

  const polyline = previewPath.map((p) => `${p.x},${p.y}`).join(" ");
  const strokeColor = isErase ? "rgba(244, 63, 94, 0.55)" : "rgba(74, 222, 128, 0.55)";
  const ringClass = isErase
    ? "border-rose-400/95 bg-rose-500/15"
    : "border-emerald-400/95 bg-emerald-400/15";

  return (
    <div
      className="absolute inset-0 flex items-center justify-center p-10 pb-14 z-10 bg-[#0c0c0e] overflow-hidden"
      onWheel={handleWheel}
      onContextMenu={(e) => e.preventDefault()}
    >
      {/* Zoom / Pan Hint Pill */}
      {zoom !== 1 && (
        <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2 px-3 py-1 rounded-md bg-[#18181b]/92 border border-white/[0.1] text-[11px] text-zinc-300 shadow-lg">
          <span className="font-mono tabular-nums">{Math.round(zoom * 100)}%</span>
          <span className="text-zinc-500">· 右键/中键拖动画布</span>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className="text-zinc-200 hover:text-white inline-flex items-center gap-1 ml-1"
            title="复位缩放"
          >
            <RotateCcw className="w-3 h-3" />
            <span>复位</span>
          </button>
        </div>
      )}

      <div
        className={`relative max-w-full max-h-full rounded-lg overflow-hidden border border-white/[0.1] shadow-2xl ${
          panning
            ? "cursor-grabbing"
            : isWand
            ? "cursor-crosshair"
            : isBrush
            ? "cursor-none"
            : "cursor-default"
        }`}
        style={{
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "center center",
          backgroundImage:
            "linear-gradient(45deg, #1b1b1e 25%, transparent 25%), linear-gradient(-45deg, #1b1b1e 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1b1b1e 75%), linear-gradient(-45deg, transparent 75%, #1b1b1e 75%)",
          backgroundSize: "18px 18px",
          backgroundPosition: "0 0, 0 9px, 9px -9px, -9px 0",
          backgroundColor: "#111114",
        }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          setCursor(null);
          if (painting) handlePointerUp();
        }}
      >
        <img
          ref={imgRef}
          src={api.imageUrl(project)}
          alt="透明角色预览"
          draggable={false}
          className="max-h-[68vh] max-w-full object-contain block select-none"
        />

        {/* Stroke preview overlay */}
        {previewPath.length > 0 && (
          <svg className="absolute inset-0 w-full h-full pointer-events-none">
            <polyline
              points={polyline}
              fill="none"
              stroke={strokeColor}
              strokeWidth={brush.size}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        )}

        {/* Brush cursor ring (red = erase, green = restore) */}
        {isBrush && cursor && (
          <div
            className={`absolute rounded-full border pointer-events-none ${ringClass}`}
            style={{
              width: brush.size,
              height: brush.size,
              left: cursor.x - brush.size / 2,
              top: cursor.y - brush.size / 2,
            }}
          />
        )}
      </div>
    </div>
  );
};
