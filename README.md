# 次元暗房 · AniMelt

一款面向二次元角色与实拍照片融合的本地暗房工作台（**Tauri v2 + React 18 + FastAPI + PyTorch**），兼顾高精度 AI 抠图净色、非破坏性遮挡与真实物理光影胶片调色。

---

## 效果展示

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_night_snow.jpg" alt="暗夜雪地暖光融合" width="100%" /><br />
      <sub><b>暗夜雪地局部暖光</b> · 低照度环境色匹配、轮廓金边与地面接触阴影</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_glass_reflection.jpg" alt="古建门框遮挡与玻璃反光" width="100%" /><br />
      <sub><b>门框遮挡与玻璃反光</b> · 空间遮挡蒙版、玻璃高光反射叠加与胶片色调</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_backlight_lake.jpg" alt="湖畔强逆光冲光雾" width="100%" /><br />
      <sub><b>湖畔强逆光光学融合</b> · 自动锁太阳、发丝双层光包裹与径向镜头冲光雾</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_depth_flowers.jpg" alt="前景花丛深度遮挡" width="100%" /><br />
      <sub><b>前景花丛深度遮挡</b> · 复杂枝叶前景遮挡、浅景深光学匹配与自然边缘融合</sub>
    </td>
  </tr>
</table>

---

## 核心特性（v1.0.0）

* **二次元高精度抠图与边缘净色**
  * 集成 `BiRefNet_HR-matting`（等比 Letterbox 推理 + Fast Color Guided Filter 边缘吸附，保留细发丝与描边）。
  * 内置多尺度金字塔 **Blur Fusion** 前景净色（消除白边/彩边）与发丝保护型亚像素内缩。
  * 支持 **魔棒清底**（Lab 空间连通域填充）、**局部修补恢复画笔**（无损找回误抠像素）与 **20 步逐级撤销栈**（`Ctrl+Z`）。
* **空间遮挡与自由摆位**
  * 遮挡蒙版固定在实景坐标系，支持多边形套索、无损橡皮/恢复画笔以及基于 Depth Anything V2 的深度自动遮挡；角色可自由拖拽、缩放、旋转与水平翻转。
* **物理光学融合与强逆光引擎**
  * 自动识别实景太阳/强光源并支持 **逆光 / 侧光 / 顺光** 一键光位切换，提供法线重打光、轮廓金边、径向镜头冲光雾、双层光包裹、自动投影与接触阴影。
  * **边缘光学防贴纸**：预乘 Alpha 无振铃缩放、暗景边缘环境色漫反射渗透、轮廓带独立光学柔化（保五官锐利）与微弱镜头色散匹配。
  * 可选接入本地 **IC-Light** 环境光场与 **RealESRGAN_x4plus_anime_6B** 动漫超分。
* **电影与胶片滤镜**
  * 内置原图 + 8 款风格化胶片滤镜（日系青空、新海诚晴空、富士 NC、落日金光、电影 800T、港风胶片、复古 CCD、黑白银盐），配合高光光晕、传感器颗粒与暗角。
* **极简中性暗房桌面端**
  * Tauri v2 独立轻量桌面壳（Release 体积约 `2.86 MB`），本地离线工程管理与高分辨率无损导出（PNG / JPEG）。

---

## 快速开始

### 1. 安装 Python 依赖（推荐 Conda）

```bash
conda create -n 2d3d-milet python=3.12 -y
conda activate 2d3d-milet

# 安装与显卡匹配的 PyTorch（示例为 CUDA 12.8，请按需替换）
pip install -r backend/requirements-pytorch-cu128.txt

# 安装后端与视觉模型依赖
pip install -r backend/requirements.txt
```

### 2. 安装前端依赖并构建

```bash
cd frontend
npm install
npm run build
```

### 3. 启动工作台

* **桌面便携版**：从 [Releases](https://github.com/AAA-Electricsheep/AniMelt/releases) 下载 `AniMelt-v1.0.0-win64.exe` 放到项目根目录直接双击运行（自动发现 `.venv` 或 Conda `2d3d-milet` 环境，也可通过环境变量 `ANIMELT_PYTHON` 指定解释器）。
* **Web 生产模式**：双击根目录 `start.bat`，自动打开 `http://127.0.0.1:8000`。
* **热更新开发模式**：双击根目录 `dev.bat`（自动启动 FastAPI `8000` 与 Vite `5173`）。

---

## 从源码构建桌面端（Windows）

需要已安装 Rust 工具链与 Node.js 20+：

```powershell
cd frontend
npm install
cd ..
.\frontend\node_modules\.bin\tauri.cmd build --no-bundle
```

构建产物位于 `src-tauri/target/release/animelt-workbench.exe`。

---

## License

[MIT](LICENSE)
