<#
.SYNOPSIS
  Starts the 3dengine server and opens the app in the browser.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\start.ps1
  powershell -ExecutionPolicy Bypass -File .\start.ps1 -Port 8100 -NoBrowser
#>
param(
  [int]$Port = 8000,
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "backend/.venv")) {
  Write-Host "Primeiro rode a instalação:  .\setup.ps1" -ForegroundColor Yellow
  exit 1
}

# Keep frontend/dist fresh when source files changed while developing or after pulls
$distIndex = "frontend/dist/index.html"
if (Test-Path "frontend/node_modules") {
  $latestSrc = Get-ChildItem -Path "frontend/src", "frontend/index.html" -Recurse -File |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
  $needBuild = (-not (Test-Path $distIndex)) -or ($latestSrc -and $latestSrc.LastWriteTimeUtc -gt (Get-Item $distIndex).LastWriteTimeUtc)
  if ($needBuild) {
    Write-Host "Recompilando interface atualizada..." -ForegroundColor Yellow
    Push-Location frontend
    npm run build
    Pop-Location
  }
}

$url = "http://127.0.0.1:$Port"
if (-not $NoBrowser) {
  # opens the browser as soon as the server answers
  Start-Job -ArgumentList $url -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 90; $i++) {
      try { Invoke-WebRequest "$u/api/system" -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; return }
      catch { Start-Sleep -Seconds 1 }
    }
  } | Out-Null
}

Write-Host "3dengine em $url  (Ctrl+C para parar)" -ForegroundColor Cyan
uv run --project backend uvicorn app.main:create_app --factory --app-dir backend --host 127.0.0.1 --port $Port
