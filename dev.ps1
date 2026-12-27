$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = ""
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $Py = $venvPy
} elseif ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $Py = Join-Path $env:CONDA_PREFIX "python.exe"
} else {
    $Py = (& conda run -n 2d3d-milet python -c "import sys; print(sys.executable)" 2>$null | Select-Object -Last 1)
    if ($Py) { $Py = $Py.Trim() }
}
if (-not $Py -or -not (Test-Path $Py)) {
    Write-Host "[ERROR] Python environment (.venv or Conda '2d3d-milet') not found." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# Clean any leftover process on port 8000
$existing = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $existing) {
    cmd /c "taskkill /PID $($c.OwningProcess) /T /F >nul 2>&1"
}

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  AniMelt v1.0.0 Hot-Reload Dev Mode" -ForegroundColor Cyan
Write-Host "  Frontend: http://localhost:5173" -ForegroundColor Cyan
Write-Host "  Backend:  http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

Write-Host "[1/2] Starting FastAPI backend (watching backend/)..."
$backend = Start-Process -FilePath $Py `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--reload", "--reload-dir", "backend", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -PassThru

$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 400
    if ($backend.HasExited) {
        Write-Host "[ERROR] Backend exited early (code $($backend.ExitCode))." -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    try {
        $r = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:8000/api/health" -TimeoutSec 1
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {}
}

if (-not $ready) {
    Write-Host "[WARN] Backend is still starting, continuing..." -ForegroundColor Yellow
} else {
    Write-Host "      Backend ready on http://127.0.0.1:8000" -ForegroundColor Green
}

Write-Host "[2/2] Starting Vite dev server (will auto-open browser when ready)..."
try {
    Set-Location (Join-Path $Root "frontend")
    & npm run dev -- --open
} finally {
    if ($backend -and -not $backend.HasExited) {
        cmd /c "taskkill /PID $($backend.Id) /T /F >nul 2>&1"
    }
}
