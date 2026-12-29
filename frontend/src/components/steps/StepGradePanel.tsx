import React from "react";
import { Crosshair, Layers, RotateCcw, Sparkles, Sun } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import type { FilmPreset, ProjectState } from "../../types";
import { SectionCard } from "../SectionCard";
import { SegmentedControl } from "../ui/SegmentedControl";
import { SliderField } from "../ui/SliderField";
import { ToggleSwitch } from "../ui/ToggleSwitch";

interface Props {
  onPersistPatch: (patch: Partial<ProjectState>) => void;
}

const FILM_PRESETS: Array<{
  value: FilmPreset;
  label: string;
  desc: string;
  swatch: string;
}> = [
  {
    value: "none",
    label: "原图",
    desc: "保持实景与角色原始色彩直出",
    swatch: "from-zinc-700 via-zinc-500 to-zinc-300",
  },
  {
    value: "jp_airy",
    label: "日系青空",
    desc: "滨田英明清淡空气感：高抬青白暗部，低反差清透",
    swatch: "from-sky-900 via-cyan-300/80 to-zinc-100",
  },
  {
    value: "shinkai",
    label: "新海诚晴空",
    desc: "剧场版动画感：钴蓝天空、暖金高光微发光与鲜明通透",
    swatch: "from-indigo-800 via-sky-400 to-amber-200",
  },
  {
    value: "classic_neg",
    label: "富士 NC",
    desc: "Classic Negative：冷青绿暗部、复古砖红高光与硬朗反差",
    swatch: "from-teal-950 via-emerald-700/80 to-orange-300/90",
  },
  {
    value: "film_warm",
    label: "落日金光",
    desc: "柯达暖阳电影：浓郁琥珀金光晕，极适合逆光与夕阳",
    swatch: "from-slate-800 via-amber-500/85 to-yellow-200",
  },
  {
    value: "cinestill",
    label: "电影 800T",
    desc: "青橙电影调 + 真实高光橙红 Halation，夜景与室内绝杀",
    swatch: "from-cyan-950 via-teal-500/75 to-orange-500/90",
  },
  {
    value: "wkw_green",
    label: "港风胶片",
    desc: "90 年代王家卫胶片：墨绿暗部、浓郁黄暖中灰与复古光晕",
    swatch: "from-emerald-950 via-lime-700/80 to-amber-300/85",
  },
  {
    value: "retro_ccd",
    label: "复古 CCD",
    desc: "千禧年卡片机：褪色冷紫暗部、怀旧微洋红与高光溢出",
    swatch: "from-violet-950 via-fuchsia-400/70 to-rose-200",
  },
  {
    value: "bw_film",
    label: "黑白银盐",
    desc: "高反差银盐黑白（红通道亮肤），二次元与实景零色差融合",
    swatch: "from-zinc-950 via-zinc-500 to-stone-100",
  },
];

export const StepGradePanel: React.FC<Props> = ({ onPersistPatch }) => {
  const {
    project,
    health,
    lightDragEnabled,
    setProject,
    setLightDragEnabled,
    setBusy,
    notify,
    updateTransform,
    updateFusion,
    updateGlobalEffects,
  } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      health: s.health,
      lightDragEnabled: s.lightDragEnabled,
      setProject: s.setProject,
      setLightDragEnabled: s.setLightDragEnabled,
      setBusy: s.setBusy,
      notify: s.notify,
      updateTransform: s.updateTransform,
      updateFusion: s.updateFusion,
      updateGlobalEffects: s.updateGlobalEffects,
    }))
  );

  if (!project) return null;

  const isLiteMode = health?.inference_backend === "onnx";

  const fusion = project.fusion;
  const isOriginalMode =
    fusion.light_mode === "original" ||
    (Boolean(fusion.preserve_original_lighting) && fusion.light_mode !== "ai");
  const lightMode: "original" | "directional" = isOriginalMode ? "original" : "directional";
  const lightZ = fusion.light_z ?? 0.25;
  const lightHardness = fusion.light_hardness ?? 0.35;
  const lightWarmth = fusion.light_warmth ?? 0;
  const selfShadow = fusion.self_shadow ?? 0.42;
  const useDsineNormal = fusion.use_dsine_normal ?? true;
  const yaw = project.transform.yaw ?? 0;
  const pitch = project.transform.pitch ?? 0;
  const filmPreset: FilmPreset = fusion.film_preset ?? "none";
  const filmStrength = fusion.film_strength ?? 0.8;
  const bloomStrength = fusion.bloom_strength ?? 0;
  const glassReflection = fusion.glass_reflection ?? 0;
  const dofBlur = fusion.dof_blur ?? 0;

  const patchFusion = (patch: Partial<typeof project.fusion>) => {
    updateFusion({ enabled: true, ...patch });
    const cur = useWorkbenchStore.getState().project?.fusion;
    if (cur) onPersistPatch({ fusion: cur });
  };

  const handleLightModeChange = (mode: "original" | "directional") => {
    patchFusion({
      light_mode: mode,
      preserve_original_lighting: mode === "original",
    });
  };

  const handleAutoLight = async () => {
    try {
      const updated = await api.fusionAutoLight(project.id);
      setProject(updated);
      const lz = updated.fusion.light_z ?? 0.25;
      notify(
        "success",
        lz < -0.15
          ? "已锁定背景强光源并自动切入逆光模式"
          : "已按背景主亮区自动估测光源方向"
      );
    } catch (err) {
      notify("error", (err as Error).message);
    }
  };

  const handleComputeAiRelight = async () => {
    try {
      setBusy("正在运行 IC-Light (SD1.5) 计算环境基底光...");
      const updated = await api.fusionAiRelight(project.id);
      setProject(updated);
      notify("success", "IC-Light 环境补光已计算并叠加");
    } catch (err) {
      notify("error", `IC-Light 计算失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const lightZLabel =
    lightZ < -0.15
      ? `逆光 ${Math.round((-lightZ / 0.85) * 100)}%`
      : lightZ > 0.45
      ? `顺光 ${Math.round(((lightZ - 0.45) / 0.55) * 100)}%`
      : "侧光";

  const warmthLabel =
    Math.abs(lightWarmth) < 0.04
      ? "自动"
      : lightWarmth > 0
      ? `暖 +${Math.round(lightWarmth * 100)}%`
      : `冷 ${Math.round(lightWarmth * 100)}%`;

  return (
    <>
      <SectionCard
        title="光源与投影"
        collapsible
        defaultOpen={true}
        action={
          lightMode === "directional" || fusion.shadow_mode !== "none" ? (
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => {
                  const next = !lightDragEnabled;
                  setLightDragEnabled(next);
                  notify(
                    "info",
                    next ? "已开启画布移动光源：现在可点击或拖拽画布调整光源位置" : "已锁定光源位置，点击画布不再误移光源"
                  );
                }}
                title={lightDragEnabled ? "点击结束并锁定光源位置" : "点击后可在画布上拖拽调整光源位置"}
                className={`px-2 py-0.5 rounded text-[10.5px] flex items-center gap-1 transition border ${
                  lightDragEnabled
                    ? "bg-amber-500/20 border-amber-400/40 text-amber-300 font-medium"
                    : "bg-white/[0.05] hover:bg-white/[0.11] border-white/[0.08] text-zinc-300"
                }`}
              >
                <Crosshair className="w-3 h-3" />
                <span>{lightDragEnabled ? "移动光源中" : "移动光源"}</span>
              </button>
              <button
                type="button"
                onClick={handleAutoLight}
                className="px-2 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-amber-300 text-[10.5px] flex items-center gap-1 transition"
              >
                <Sun className="w-3 h-3" />
                <span>估测</span>
              </button>
            </div>
          ) : undefined
        }
      >
        <SegmentedControl
          value={lightMode}
          options={[
            { value: "original", label: "原画光影" },
            { value: "directional", label: "定向直射" },
          ]}
          onChange={handleLightModeChange}
        />

        {lightMode === "original" && (
          <p className="text-[10.5px] text-zinc-400 leading-relaxed">
            保留角色原生冷暖高光不被洗灰，仅对齐黑场、边缘融光与相机噪点。
          </p>
        )}

        {lightMode === "directional" && (
          <div className="space-y-3 pt-0.5">
            <div className="grid grid-cols-3 gap-1 bg-[#0e0e10] p-0.5 rounded-md border border-white/[0.08]">
              {(
                [
                  { label: "逆光", z: -0.7, active: lightZ < -0.15 },
                  { label: "侧光", z: 0.1, active: lightZ >= -0.15 && lightZ <= 0.45 },
                  { label: "顺光", z: 0.75, active: lightZ > 0.45 },
                ] as const
              ).map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => patchFusion({ light_z: item.z })}
                  className={`h-6 rounded text-[10.5px] transition ${
                    item.active
                      ? "bg-white/[0.15] text-zinc-100 font-medium"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <SliderField
              label="逆光 ↔ 顺光"
              value={lightZ}
              min={-0.85}
              max={1}
              step={0.05}
              defaultValue={0.25}
              accent="amber"
              displayValue={lightZLabel}
              hint="逆光自动压暗正面并叠加太阳轮廓金边与镜头冲光雾"
              onChange={(v) => patchFusion({ light_z: v })}
            />

            <SliderField
              label="直射强度"
              value={fusion.light_strength}
              min={0}
              max={1}
              step={0.02}
              defaultValue={0.75}
              accent="amber"
              displayValue={`${Math.round(fusion.light_strength * 100)}%`}
              onChange={(v) => patchFusion({ light_strength: v })}
            />

            <SliderField
              label="光线软硬"
              value={lightHardness}
              min={0}
              max={1}
              step={0.02}
              defaultValue={0.35}
              displayValue={`${Math.round(lightHardness * 100)}%`}
              hint="0% 阴天柔光过渡 · 100% 晴天清晰切边（自动护线稿）"
              onChange={(v) => patchFusion({ light_hardness: v })}
            />

            <SliderField
              label="光色冷暖"
              value={lightWarmth}
              min={-1}
              max={1}
              step={0.05}
              defaultValue={0}
              displayValue={warmthLabel}
              hint="默认自动采样实景亮区，可微调暖阳金光或冷调月光"
              onChange={(v) => patchFusion({ light_warmth: v })}
            />

            <SliderField
              label="自阴影强度"
              value={selfShadow}
              min={0}
              max={1}
              step={0.02}
              defaultValue={0.42}
              displayValue={`${Math.round(selfShadow * 100)}%`}
              hint="2D 深度自遮挡阴影：打出刘海、衣领与肢体投影（轻量/满血全支持）"
              onChange={(v) => patchFusion({ self_shadow: v })}
            />

            <div className={isLiteMode ? "opacity-60" : ""}>
              <ToggleSwitch
                checked={!isLiteMode && useDsineNormal}
                onChange={(checked) => {
                  if (isLiteMode) {
                    notify("info", "DSINE 高精度法线需在设置中切换 PyTorch 完整版");
                    return;
                  }
                  patchFusion({ use_dsine_normal: checked });
                }}
                label={isLiteMode ? "DSINE 高精度法线（需满血版）" : "DSINE 高精度表面法线"}
              />
            </div>

            {/* 2.5D Plan A Micro-Rotation (synchronized RGB / Alpha / Depth / Normal) */}
            <div className="pt-2 border-t border-white/[0.06] space-y-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-300 font-medium">2.5D 视角微旋</span>
                {(Math.abs(yaw) >= 0.1 || Math.abs(pitch) >= 0.1) && (
                  <button
                    type="button"
                    onClick={() => {
                      updateTransform({ yaw: 0, pitch: 0 });
                      const cur = useWorkbenchStore.getState().project?.transform;
                      if (cur) onPersistPatch({ transform: cur });
                    }}
                    className="text-[10px] text-zinc-400 hover:text-zinc-100 transition"
                  >
                    归零
                  </button>
                )}
              </div>
              <SliderField
                label="水平微旋 Yaw"
                value={yaw}
                min={-12}
                max={12}
                step={0.5}
                defaultValue={0}
                displayValue={`${yaw > 0 ? "+" : ""}${yaw.toFixed(1)}°`}
                hint="消除 2D 贴纸平片感，同步旋转法线方向（双击复位）"
                onChange={(v) => {
                  updateTransform({ yaw: v });
                  const cur = useWorkbenchStore.getState().project?.transform;
                  if (cur) onPersistPatch({ transform: cur });
                }}
              />
              <SliderField
                label="俯仰微旋 Pitch"
                value={pitch}
                min={-10}
                max={10}
                step={0.5}
                defaultValue={0}
                displayValue={`${pitch > 0 ? "+" : ""}${pitch.toFixed(1)}°`}
                onChange={(v) => {
                  updateTransform({ pitch: v });
                  const cur = useWorkbenchStore.getState().project?.transform;
                  if (cur) onPersistPatch({ transform: cur });
                }}
              />
            </div>

            {/* Merged IC-Light Ambient Base (cooperates with directional sunlight without double-darkening) */}
            <div className={`pt-2 border-t border-white/[0.06] space-y-2 ${isLiteMode ? "opacity-60" : ""}`}>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-300 font-medium">IC-Light 环境补光</span>
                <span className="text-[10px] font-mono text-zinc-500">
                  {isLiteMode ? "需满血版" : "SD1.5 · fbc"}
                </span>
              </div>
              <button
                type="button"
                onClick={handleComputeAiRelight}
                disabled={!project.has_cutout || isLiteMode}
                title={
                  isLiteMode
                    ? "当前为 ONNX 轻量版，请在顶部「设置」中切换为 PyTorch 满血版后使用 IC-Light"
                    : !project.has_cutout
                    ? "还差：先完成角色抠图"
                    : "使用 IC-Light 计算环境光场基底"
                }
                className="w-full h-7 rounded-md bg-white/[0.07] hover:bg-white/[0.13] disabled:opacity-35 disabled:cursor-not-allowed disabled:hover:bg-white/[0.07] text-zinc-100 font-medium flex items-center justify-center gap-1.5 text-[11px] transition"
              >
                <Sparkles className="w-3 h-3 text-amber-300" />
                <span>
                  {fusion.has_ai_relight_cache ? "重新计算 IC-Light" : "计算 IC-Light 环境光"}
                </span>
              </button>
              {isLiteMode ? (
                <p className="text-[10px] text-zinc-500 leading-relaxed">
                  当前为 ONNX 轻量版，IC-Light 需在顶部「设置」中切换为 PyTorch 满血版启用。
                </p>
              ) : (
                fusion.has_ai_relight_cache && (
                  <div className="space-y-2 pt-0.5">
                    <ToggleSwitch
                      checked={fusion.ai_relight_enabled}
                      onChange={(checked) => patchFusion({ ai_relight_enabled: checked })}
                      label="叠加 IC-Light 环境基底"
                    />
                    {fusion.ai_relight_enabled && (
                      <SliderField
                        label="补光权重"
                        value={fusion.ai_relight_strength}
                        min={0}
                        max={1}
                        step={0.02}
                        defaultValue={0.65}
                        displayValue={`${Math.round(fusion.ai_relight_strength * 100)}%`}
                        hint="自动防双重压暗，与上方定向直射协同生效"
                        onChange={(v) =>
                          patchFusion({ ai_relight_strength: v, ai_relight_enabled: true })
                        }
                      />
                    )}
                  </div>
                )
              )}
            </div>
          </div>
        )}

        <div className="pt-2 border-t border-white/[0.06] space-y-2.5">
          <SegmentedControl
            value={fusion.shadow_mode}
            options={[
              { value: "none", label: "无投影" },
              { value: "ground", label: "地面投影" },
              { value: "wall", label: "靠墙投影" },
            ]}
            onChange={(m) => patchFusion({ shadow_mode: m })}
          />

          {fusion.shadow_mode !== "none" && (
            <SliderField
              label="投影浓度"
              value={fusion.shadow_opacity}
              min={0.1}
              max={1}
              step={0.02}
              defaultValue={0.55}
              displayValue={`${Math.round(fusion.shadow_opacity * 100)}%`}
              onChange={(v) => patchFusion({ shadow_opacity: v })}
            />
          )}
        </div>
      </SectionCard>

      <SectionCard title="环境融合" collapsible defaultOpen={true}>
        <SliderField
          label="总融合强度"
          value={fusion.enabled ? fusion.strength : 0}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0.8}
          displayValue={`${Math.round((fusion.enabled ? fusion.strength : 0) * 100)}%`}
          onChange={(v) => patchFusion({ strength: v })}
        />

        <SliderField
          label="护色"
          value={fusion.chroma_protect}
          min={0.2}
          max={1}
          step={0.02}
          defaultValue={0.82}
          displayValue={`${Math.round(fusion.chroma_protect * 100)}%`}
          hint="保持发色与肤色不被环境光染偏"
          onChange={(v) => patchFusion({ chroma_protect: v })}
        />

        <SliderField
          label="边缘融光"
          value={fusion.light_wrap}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0.6}
          displayValue={`${Math.round(fusion.light_wrap * 100)}%`}
          hint="让背景光线包裹轮廓，消除贴纸感"
          onChange={(v) => patchFusion({ light_wrap: v })}
        />

        <SliderField
          label="噪点匹配"
          value={fusion.noise_match}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0.35}
          displayValue={`${Math.round(fusion.noise_match * 100)}%`}
          onChange={(v) => patchFusion({ noise_match: v })}
        />
      </SectionCard>

      <SectionCard title="胶片与镜头光学" collapsible defaultOpen={true}>
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px] text-zinc-400">
            <span>全图氛围滤镜</span>
            <span className="text-[10.5px] text-zinc-500">
              {FILM_PRESETS.find((p) => p.value === filmPreset)?.label ?? "原图"}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {FILM_PRESETS.map((preset) => {
              const active = filmPreset === preset.value;
              return (
                <button
                  key={preset.value}
                  type="button"
                  onClick={() =>
                    patchFusion({
                      film_preset: preset.value,
                      ...(preset.value !== "none" && filmStrength < 0.1 ? { film_strength: 0.8 } : {}),
                    })
                  }
                  title={preset.desc}
                  className={`p-1.5 rounded-md text-left transition flex flex-col gap-1.5 ${
                    active
                      ? "bg-white/[0.14] text-zinc-100 font-medium ring-1 ring-white/25"
                      : "bg-white/[0.04] text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-200"
                  }`}
                >
                  <span
                    className={`block w-full h-2 rounded-xs bg-gradient-to-r ${preset.swatch} opacity-90`}
                  />
                  <span className="text-[10.5px] leading-none truncate">{preset.label}</span>
                </button>
              );
            })}
          </div>
          {filmPreset !== "none" && (
            <p className="text-[10.5px] text-zinc-500 leading-relaxed">
              {FILM_PRESETS.find((p) => p.value === filmPreset)?.desc}
            </p>
          )}
        </div>

        {filmPreset !== "none" && (
          <SliderField
            label="滤镜强度"
            value={filmStrength}
            min={0}
            max={1}
            step={0.02}
            defaultValue={0.8}
            displayValue={`${Math.round(filmStrength * 100)}%`}
            onChange={(v) => patchFusion({ film_strength: v })}
          />
        )}

        <SliderField
          label="黑柔光晕"
          value={bloomStrength}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0}
          displayValue={`${Math.round(bloomStrength * 100)}%`}
          hint="全图高光柔化漫射与胶片红晕，统一实拍光学质感"
          onChange={(v) => patchFusion({ bloom_strength: v })}
        />

        <SliderField
          label="隔窗反光"
          value={glassReflection}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0}
          displayValue={`${Math.round(glassReflection * 100)}%`}
          hint="提取底图玻璃高光叠回角色表层，适合橱窗/车窗"
          onChange={(v) => patchFusion({ glass_reflection: v })}
        />

        <SliderField
          label="景深柔化"
          value={dofBlur}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0}
          displayValue={`${Math.round(dofBlur * 100)}%`}
          hint="匹配实景大光圈或远景焦外，消除过锐边缘"
          onChange={(v) => patchFusion({ dof_blur: v })}
        />
      </SectionCard>

      <SectionCard title="暗角与重置" collapsible defaultOpen={false}>
        <SliderField
          label="四周暗角"
          value={project.global_effects.vignette_strength}
          min={0}
          max={1}
          step={0.02}
          defaultValue={0}
          displayValue={`${Math.round(project.global_effects.vignette_strength * 100)}%`}
          onChange={(vignette_strength) => {
            updateGlobalEffects({ vignette_strength });
            const cur = useWorkbenchStore.getState().project?.global_effects;
            if (cur) onPersistPatch({ global_effects: cur });
          }}
        />
        <button
          type="button"
          onClick={() => {
            patchFusion({
              enabled: true,
              strength: 0.8,
              light_mode: "directional",
              preserve_original_lighting: false,
              light_z: 0.25,
              light_strength: 0.75,
              light_hardness: 0.35,
              light_warmth: 0,
              chroma_protect: 0.82,
              light_wrap: 0.6,
              shadow_mode: "none",
              shadow_opacity: 0.55,
              noise_match: 0.35,
              glass_reflection: 0,
              dof_blur: 0,
              bloom_strength: 0,
              film_preset: "none",
              film_strength: 0.65,
            });
            updateGlobalEffects({ vignette_strength: 0 });
            const curGlobal = useWorkbenchStore.getState().project?.global_effects;
            if (curGlobal) onPersistPatch({ global_effects: curGlobal });
            notify("info", "已恢复光影与滤镜默认参数（保留摆位与前景遮挡）");
          }}
          className="w-full h-7 rounded-md bg-white/[0.04] hover:bg-white/[0.09] text-zinc-400 hover:text-zinc-200 flex items-center justify-center gap-1.5 text-[11px] transition"
        >
          <RotateCcw className="w-3 h-3" />
          <span>恢复默认参数</span>
        </button>

        <button
          type="button"
          disabled={!project.bg_filename && !project.has_cutout}
          title={
            !project.bg_filename && !project.has_cutout
              ? "还差：先导入底图、角色或 .psd 文件"
              : "一键导出分层 .psd（底图 + 阴影正片叠底 + 融合角色透明层）"
          }
          onClick={async () => {
            try {
              setBusy("正在导出分层 .psd 回 Photoshop...");
              const res = await api.exportPsd(project.id, {
                mode: project.bg_filename ? "aligned" : "cutout_only",
                include_bg: true,
                include_shadow: true,
                include_fused_char: true,
              });
              useWorkbenchStore.getState().setLastExport(project.id, {
                filename: res.filename,
                url: resolveApiUrl(res.url),
                path: res.path,
              });
              await api.revealExport(project.id, res.filename);
              notify("success", `分层 PSD 已导出（${res.layer_count} 层）：${res.filename}`);
            } catch (err) {
              notify("error", `PSD 导出失败: ${(err as Error).message}`);
            } finally {
              setBusy(null);
            }
          }}
          className="w-full h-8 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-30 disabled:cursor-not-allowed text-zinc-950 font-medium flex items-center justify-center gap-1.5 text-[11.5px] transition"
        >
          <Layers className="w-3.5 h-3.5" />
          <span>导出分层 .psd 回 PS</span>
        </button>
      </SectionCard>
    </>
  );
};
