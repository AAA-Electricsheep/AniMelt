# AniMelt

一款面向二次元角色与实拍照片融合的本地暗房工作台（**Tauri v2 + React 18 + FastAPI + PyTorch**），兼顾高精度 AI 抠图净色、非破坏性遮挡与真实物理光影胶片调色。

---

## 效果展示

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_night_snow.jpg" alt="showcase 1" width="100%" />
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_glass_reflection.jpg" alt="showcase 2" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_backlight_lake.jpg" alt="showcase 3" width="100%" />
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/showcase_depth_flowers.jpg" alt="showcase 4" width="100%" />
    </td>
  </tr>
</table>

---

## 核心特性（v1.5.0）

* **暗房工具箱大厅 + 综合工作台双形态**
  * 启动直达 **工具箱大厅（Hub）**（左侧分类导航 + 右侧 7 大原子工具卡片网格 + **`Ctrl + K`** 全局模糊搜索），免建工程即开即用，并完整保留多工程 **「实景融合完整工作台」**。
  * 底部统一 **「复制回 PS」/「导出 .psd」/「送往下一工具 ▾」** 接力条，按素材就绪度自动排序并标注 `可直达` / `需补底图`，缺槽时弹出画布一键补图引导条。
* **Photoshop `.psd` 双向分层互通**
  * 支持导入复杂 `.psd`（自动识别图层组、智能对象与剪贴蒙版隔离，安全裁切负坐标底图并还原角色坐标），以及导出 8-bit RLE 分层 `.psd`（独立保留底图、Multiply 阴影、融合角色、原始透明角色与深度图）。
* **二次元高精度抠图与边缘精修**
  * 集成 `BiRefNet_HR-matting` / `BiRefNet-ONNX`（等比 Letterbox 推理 + Fast Color Guided Filter + Blur Fusion 净色去白边）。
  * 内置 **魔棒清底**、**橡皮擦**（细碎杂点擦除）、**还原擦子**（从原图涂回）与 **20 步撤销栈**（`Ctrl+Z`），免底图棋盘格支持 **50%–600% 滚轮放大与右键平移** 精修边缘。
* **2.5D 几何微旋与 DSINE / 自阴影物理打光引擎**
  * 满血版新增 **`DA3-SMALL`（137 MB）** 角色深度与 **`DSINE`（291 MB，完全离线）** 混合表面法线（DSINE 内部细节 + 轮廓 Pillow 法线融合），兼得细腻立体明暗与通透金色轮廓光。
  * 新增 **2D 屏幕空间深度自阴影（Raymarch，0 MB）**、二次元 Toon Ramp 色阶与 **方案 A 2.5D 视角微旋（Yaw / Pitch，零飞点同步旋转法线）**；支持默认锁定光源的 **`移动光源`** 开关，以及 **常驻移动/缩放/旋转/锁定位置条**（自由移动 60fps 跟手，点「锁定并补光」统一重算）。
  * 可选接入本地 **IC-Light** 环境光场、**SAM** 前景遮挡与 **RealESRGAN_x4plus_anime_6B** 保 Alpha 动漫 2×/4× 超分。
* **电影与胶片滤镜**
  * 内置原图 + 8 款风格化胶片滤镜（日系青空、新海诚晴空、富士 NC、落日金光、电影 800T、港风胶片、复古 CCD、黑白银盐），配合高光光晕、传感器颗粒与暗角。
* **极简中性暗房桌面端**
  * Tauri v2 独立轻量桌面壳（Release 体积约 `2.9 MB`），完整详情见 [CHANGELOG.md](CHANGELOG.md)。

---

## 存储空间与硬件需求评估

AniMelt 支持 **ONNX FP16 轻量版（推荐，不阉割核心画质）** 与 **PyTorch CUDA 满血版** 双推理引擎，且所有模型均采用**按需下载**，可在工作台「设置 → 模型与存储」中随时查看占用、按需下载或一键清理缓存：

| 安装模式 | 底层引擎 | 实测总占用（含运行库 + 核心模型） | 适用场景 |
| :--- | :--- | :---: | :--- |
| **轻量完整版（推荐）** | `ONNX Runtime DirectML` + 原版 **FP16 ONNX** | **`~500 – 600 MB`** | **免装 PyTorch / CUDA**，N卡 / A卡 / 核显通用，完整支持高精度抠图、法线打光、深度遮挡与胶片滤镜 |
| **满血 CUDA 版（扩展）** | `PyTorch CUDA` + 原版模型 | **`~5.4 GB`**（全选可选模型约 `~8.5 GB`） | 支持最高 2048px 抠图及可选扩展（SAM 点选遮挡、IC-Light AI 环境光场、动漫超分） |

### 单项组件与模型体积明细

| 组件 / 模型 | 类别 | 体积 | 说明 |
| :--- | :---: | :---: | :--- |
| **AniMelt 桌面便携版 + 源码** | 必选 | `~4.3 MB` | 便携版 exe 仅 `2.78 MB` |
| **BiRefNet (ONNX FP16 / PyTorch)** | 核心 | `215 MB` / `424 MB` | 原版高精度角色抠图与发丝分割（FP16 体积减半、画质无损） |
| **Depth Anything V2 Small (ONNX FP16 / PyTorch)** | 核心 | `49 MB` / `95 MB` | 场景深度图提取、深度遮挡与轻量模式角色深度 |
| **Depth Anything 3 Small (`DA3-SMALL`)** | 增强（PyTorch） | `137 MB` | 高精度角色前景深度，用于 2.5D 微旋与 2D 深度自阴影 |
| **DSINE (`dsine.pt`)** | 增强（PyTorch） | `291 MB` | 离线像素级二次元表面法线估计，显著提升打光与立体层次 |
| **Segment Anything (`sam-vit-base`)** | 可选 | `358 MB` | 仅在使用 SAM 点选前景遮挡时按需下载 |
| **IC-Light (`fbc` + SD1.5 FP16)** | 可选 | `~1.9 – 2.4 GB` | 仅在使用 AI 环境光场重打光时按需下载（需安装 `requirements-iclight.txt`） |
| **Real-ESRGAN (`x4plus_anime_6B`)** | 可选 | `17 MB` | 仅在使用动漫 2×/4× 超分时加载 |

* **显存建议**：核心抠图与物理融合 **4 GB+ VRAM** 即可流畅运行（默认自动释放显存）；启用可选 IC-Light 建议 **6 – 8 GB+ VRAM**。

---

## 快速开始

### 1. 安装 Python 环境（二选一）

#### 方式 A：轻量完整版（推荐，总计 ~550 MB，免装 PyTorch / CUDA）

```bash
conda create -n animelt python=3.12 -y
conda activate animelt
pip install -r backend/requirements-lite.txt
```

#### 方式 B：PyTorch CUDA 满血版（支持 2048px 抠图与 SAM / IC-Light 扩展）

```bash
conda create -n animelt python=3.12 -y
conda activate animelt

# 安装与显卡匹配的 PyTorch（示例为 CUDA 12.8，请按需替换）
pip install -r backend/requirements-pytorch-cu128.txt
pip install -r backend/requirements.txt

# 如需启用可选 IC-Light AI 环境光场重打光：
pip install -r backend/requirements-iclight.txt
```

### 2. 启动桌面便携版

从 [Releases](https://github.com/AAA-Electricsheep/AniMelt/releases) 下载 `AniMelt-v1.0.1-win64.exe` 放到项目根目录直接双击运行（自动发现 `.venv` 或 Conda `animelt` 环境，也可通过环境变量 `ANIMELT_PYTHON` 指定解释器；首次运行可在「设置 → 模型与存储」中按需管理模型与切换引擎）。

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

## 模型与开源项目致谢

本项目依赖并致谢以下优秀的开源模型、视觉算法与软件框架：

### AI 模型与视觉算法

| 模型 / 算法 | 用途 | 上游项目 / 论文 | 许可证 |
| :--- | :--- | :--- | :--- |
| **BiRefNet** (`BiRefNet_HR-matting`) | 高分辨率角色抠图与发丝分割 | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT |
| **Depth Anything V2** (`Small`) | 人物法线重打光与背景深度自动遮挡 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | Apache-2.0（Small 权重） |
| **Segment Anything** (`sam-vit-base`) | 实景前景物体点选遮挡分割 | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | Apache-2.0 |
| **IC-Light** (`iclight_sd15_fbc`, 可选) | AI 环境光场重打光 | [lllyasviel/IC-Light](https://github.com/lllyasviel/IC-Light)（基于 SD 1.5 / Realistic Vision V5.1） | Apache-2.0 / 上游权重遵循 CreativeML Open RAIL-M |
| **Real-ESRGAN** (`x4plus_anime_6B`, 可选) | 二次元角色 2×/4× 超分 | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause |
| **GeoCalib** (可选) | 实景相机焦距与地平线估计 | [cvg/GeoCalib](https://github.com/cvg/GeoCalib) (ECCV 2024) | Apache-2.0 |
| **Fast Guided Filter / Blur Fusion** | 边缘吸附导向滤波与多尺度前景去色溢 | He & Sun (2015) / Germer et al. (ICIP 2021) | 学术算法实现 |

### 核心开源框架

* **桌面壳与前端**：[Tauri v2](https://github.com/tauri-apps/tauri) (MIT/Apache-2.0)、[React](https://github.com/facebook/react) (MIT)、[Vite](https://github.com/vitejs/vite) (MIT)、[Tailwind CSS](https://github.com/tailwindlabs/tailwindcss) (MIT)、[Zustand](https://github.com/pmndrs/zustand) (MIT)、[Lucide](https://github.com/lucide-icons/lucide) (ISC)
* **后端与图像计算**：[FastAPI](https://github.com/fastapi/fastapi) (MIT)、[PyTorch](https://github.com/pytorch/pytorch) (BSD-3-Clause)、[Transformers](https://github.com/huggingface/transformers) & [Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0)、[OpenCV](https://github.com/opencv/opencv) (Apache-2.0)、[Pillow](https://github.com/python-pillow/Pillow) (MIT-CMU)
* **可选外部联动**：[ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0，仅通过本地 HTTP API 可选通信，本仓库不包含其源码或分发包)

---

## 版权声明与开源协议

1. **软件源码许可**：本项目自身源码基于 [MIT License](LICENSE) 开源。
2. **第三方模型权重**：本仓库**不包含也不再分发**任何第三方 AI 模型权重文件。模型权重均由用户在本地运行阶段按需从官方渠道获取，使用时请严格遵守对应上游模型与开源项目的原始许可证条款（含非商业限制与 RAIL 使用约束等）。
3. **展示图与素材版权**：本页面展示图中的二次元角色形象及相关衍生作品版权均归原作者与版权方所有，仅用于本软件算法与合成效果的非商业技术演示，**禁止将展示图用于任何商业用途**；如存在版权异议，请提交 Issue 联系处理。

