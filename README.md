# AniMelt 抠图

> **原实景融合工作台已停更。** Qwen Image Edit 已覆盖我在 2D-generate 工作流里原本用 AniMelt 做的角色摆位、实景融合和打光。因此，AniMelt 结束原工作台的开发，仓库继续保留，将抠图功能保留为独立 Windows 工具。需要旧版源码或迁移历史工程时，请使用 [v1.5.0](https://github.com/AAA-Electricsheep/AniMelt/tree/v1.5.0)。

拖入或选择 PNG、JPG、WebP，自动去除背景。已有透明通道的图片会保留原始透明度，可直接用魔棒、擦除和还原画笔修边。最后导出原尺寸透明 PNG。画布支持滚轮缩放，按住鼠标右键或中键可平移。

## 从源码运行

需要 Windows、Python 3.11、Node.js 22。构建桌面端另需 Rust、Visual Studio C++ Build Tools 和 WebView2。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt onnxruntime-directml
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

浏览器打开 [本地抠图工具](http://127.0.0.1:8000)。首次运行 AI 抠图时，工具会下载 BiRefNet 权重。图片在本机处理。已有 CUDA 12.8 版 PyTorch 环境可安装 `backend/requirements-pytorch-cu128.txt`，使用 BiRefNet HR 抠图模型。

## 打包桌面版

在仓库根目录运行：

```powershell
.\frontend\node_modules\.bin\tauri.cmd build
```

Windows 安装包位于 `src-tauri/target/release/bundle/nsis/`。源码目录中的 EXE 会优先使用项目的 `.venv`。安装版需要已安装抠图依赖的 Python 环境，可通过 `ANIMELT_PYTHON` 指向其 `python.exe`。源码运行时模型缓存放在 `models_cache/` 下，安装版使用应用的本地数据目录。编辑记录在换图或退出时结束，编辑完成后请导出 PNG。

## 模型

[BiRefNet ONNX](https://huggingface.co/onnx-community/BiRefNet-ONNX) · [BiRefNet HR-matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting)

项目许可证见 [LICENSE](LICENSE)。
