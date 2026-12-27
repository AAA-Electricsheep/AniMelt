@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo   次元暗房 · AniMelt v1.0.0
echo ==========================================

set "CONDA_PY="
if exist ".venv\Scripts\python.exe" set "CONDA_PY=%~dp0.venv\Scripts\python.exe"
if not defined CONDA_PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "CONDA_PY=%CONDA_PREFIX%\python.exe"
if not defined CONDA_PY (
    for /f "delims=" %%i in ('conda run -n 2d3d-milet python -c "import sys; print(sys.executable)" 2^>nul') do set "CONDA_PY=%%i"
)

if not exist "%CONDA_PY%" (
    echo [错误] 未找到 Python 环境（.venv 或 Conda 环境 2d3d-milet），请先按照 README.md 安装依赖。
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [提示] 尚未检测到前端构建产物，正在执行 npm run build ...
    pushd frontend
    call npm run build
    popd
)

echo [启动] 后端与工作台界面：http://127.0.0.1:8000
start "" http://127.0.0.1:8000
"%CONDA_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
