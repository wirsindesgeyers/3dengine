<#
.SYNOPSIS
  Updates 3dengine to the latest version on GitHub and reinstalls only what changed.

.DESCRIPTION
  Run it by hand (update.cmd) or let the app start it from the "Atualizar" button: then it waits
  for the server to close, updates, and starts the app again on the same port.
    1. git pull --ff-only (never merges or overwrites local edits: it stops instead)
    2. Python packages, only if their lock files changed      -> uv sync
    3. setup.ps1 again, only if it changed (pinned third-party code, new steps)
    4. web UI, only if frontend/ changed                       -> npm ci / npm run build
    5. agent skills, only if they changed AND were installed   -> 3de install-skill
  Models, creations and settings live in storage/ and are never touched.
  The result goes to storage/update.log (the app shows its last line).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\update.ps1
#>
param(
  [switch]$Restart,
  [int]$Port = 8000,
  [int]$WaitPid = 0
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force "storage" | Out-Null
$LogFile = Join-Path $PSScriptRoot "storage/update.log"

function Log($text, $color = "Gray") {
  $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text"
  Add-Content -Path $LogFile -Value $line -Encoding utf8
  Write-Host $text -ForegroundColor $color
}
function Run($exe, [string[]]$argv, $where = $PSScriptRoot) {
  Push-Location $where
  try {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "$exe $($argv -join ' ') saiu com código $LASTEXITCODE" }
  } finally { Pop-Location }
}

Write-Host "`n3dengine: atualizando para a versão mais nova do GitHub`n" -ForegroundColor Cyan
if ($WaitPid -gt 0) {
  Write-Host "Esperando o app fechar..."
  try { Wait-Process -Id $WaitPid -Timeout 60 -ErrorAction Stop } catch { }
  for ($i = 0; $i -lt 30; $i++) {  # the port is free once the old server is really gone
    if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 1
  }
}

$ok = $true
try {
  $before = (git rev-parse HEAD).Trim()
  Run git @("pull", "--ff-only")
  $after = (git rev-parse HEAD).Trim()
  if ($before -eq $after) {
    Log "ok: já estava na versão mais nova ($($after.Substring(0, 7)))" Green
  } else {
    $changed = @(git diff --name-only $before $after)
    Write-Host "`n$($changed.Count) arquivos mudaram"
    if ($changed -match '^backend/(pyproject\.toml|uv\.lock)$') {
      Write-Host "`nAtualizando os pacotes do servidor..." -ForegroundColor Cyan
      Run uv @("sync", "--project", "backend")
    }
    if ($changed -match '^workers/envs/gpu/(pyproject\.toml|uv\.lock)$') {
      Write-Host "`nAtualizando os pacotes da GPU (pode levar alguns minutos)..." -ForegroundColor Cyan
      Run uv @("sync", "--project", "workers/envs/gpu")
    }
    if ($changed -match '^setup\.ps1$') {
      Write-Host "`nO instalador mudou: rodando de novo (pula o que já está pronto)..." -ForegroundColor Cyan
      Run powershell @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "setup.ps1"))
    } elseif ($changed -match '^frontend/') {
      $front = Join-Path $PSScriptRoot "frontend"
      if ($changed -match '^frontend/package(-lock)?\.json$' -or -not (Test-Path (Join-Path $front "node_modules"))) {
        Run npm @("ci", "--no-audit", "--no-fund") $front
      }
      Write-Host "`nMontando a interface..." -ForegroundColor Cyan
      Run npm @("run", "build", "--silent") $front
    }
    # the agent skills were copied to ~/.claude/skills by `3de install-skill`: refresh that copy (only when it exists)
    $skillCopy = Join-Path $HOME ".claude/skills/3dengine/SKILL.md"
    if ((Test-Path $skillCopy) -and ($changed -match '^cli/(SKILL\.md|skills/)')) {
      Write-Host "`nAtualizando as skills do agente..." -ForegroundColor Cyan
      $py = Join-Path $PSScriptRoot "backend/.venv/Scripts/python.exe"
      if (-not (Test-Path $py)) { $py = "python" }
      try { Run $py @((Join-Path $PSScriptRoot "cli/3de.py"), "install-skill") }
      catch { Log "aviso: não deu para atualizar as skills ($($_.Exception.Message)); rode: 3de install-skill" Yellow }
    }
    Log "ok: atualizado de $($before.Substring(0, 7)) para $($after.Substring(0, 7))" Green
  }
} catch {
  $ok = $false
  Log "erro: $($_.Exception.Message)" Red
  Write-Host "A versão anterior continua funcionando. Detalhes em storage/update.log." -ForegroundColor Yellow
}

if ($Restart) {
  Write-Host "`nAbrindo o 3dengine de novo..." -ForegroundColor Cyan
  Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
    (Join-Path $PSScriptRoot "start.ps1"), "-Port", "$Port", "-NoBrowser")
  if (-not $ok) { Read-Host "`nEnter para fechar" } else { Start-Sleep -Seconds 4 }
} elseif ($ok) {
  Write-Host "`nPronto. Abra com start.cmd" -ForegroundColor Green
}
