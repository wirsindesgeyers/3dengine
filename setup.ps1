<#
.SYNOPSIS
  Installs 3dengine on Windows: Python environments, third-party code, the web UI and (optionally) the models.

.DESCRIPTION
  Safe to run again: every step skips what is already done.
    1. checks git, uv and Node.js
    2. backend environment (FastAPI orchestrator, no torch)      -> backend/.venv
    3. GPU environment (torch + CUDA 12.8, ~6 GB)                -> workers/envs/gpu/.venv
    4. Hunyuan3D-2 code at the tested commit                     -> workers/third_party/Hunyuan3D-2
    5. web UI build                                               -> frontend/dist
    6. models of a pack, if -Pack is given (otherwise the app asks on first run)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Pack standard
#>
param(
  [ValidateSet("", "lite", "standard", "high")] [string]$Pack = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

# third-party code pinned to the commits this project was tested with
$Hunyuan = @{ Url = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"; Commit = "f8db63096c8282cb27354314d896feba5ba6ff8a" }

function Step($n, $text) { Write-Host "`n[$n/6] $text" -ForegroundColor Cyan }
function Ok($text) { Write-Host "      $text" -ForegroundColor Green }
function Fail($text) { Write-Host "`n$text" -ForegroundColor Red; exit 1 }
function Run($exe, [string[]]$argv, $where = $Root) {
  Push-Location $where
  try {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { Fail "Falhou: $exe $($argv -join ' ') (código $LASTEXITCODE)" }
  } finally { Pop-Location }
}

function Clone-Pinned($spec, $dest) {
  if (Test-Path (Join-Path $dest ".git")) { Ok "já existe: $dest"; return }
  New-Item -ItemType Directory -Force $dest | Out-Null
  Run git @("init", "-q") $dest
  Run git @("remote", "add", "origin", $spec.Url) $dest
  Run git @("fetch", "-q", "--depth", "1", "origin", $spec.Commit) $dest
  Run git @("checkout", "-q", "FETCH_HEAD") $dest
  Ok "clonado em $dest ($($spec.Commit.Substring(0, 7)))"
}

Step 1 "Ferramentas"
foreach ($tool in @(
    @{ Name = "git"; Hint = "https://git-scm.com/download/win" },
    @{ Name = "uv"; Hint = "powershell -ExecutionPolicy Bypass -c `"irm https://astral.sh/uv/install.ps1 | iex`"" },
    @{ Name = "node"; Hint = "https://nodejs.org (versão 20 ou mais nova)" })) {
  if (-not (Get-Command $tool.Name -ErrorAction SilentlyContinue)) { Fail "Falta o $($tool.Name). Instale: $($tool.Hint)" }
}
$nodeMajor = [int]((node --version).TrimStart("v").Split(".")[0])
if ($nodeMajor -lt 20) { Fail "Node.js $nodeMajor é antigo demais: instale a versão 20 ou mais nova." }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  Write-Host "      aviso: nvidia-smi não encontrado. A geração 3D precisa de uma GPU NVIDIA com driver recente." -ForegroundColor Yellow
}
Ok "git, uv e node encontrados"

Step 2 "Ambiente do servidor (backend/.venv)"
Run uv @("sync", "--project", "backend")
Ok "pronto"

Step 3 "Ambiente da GPU (torch + CUDA; o primeiro download leva alguns minutos)"
Run uv @("sync", "--project", "workers/envs/gpu")
Ok "pronto"

Step 4 "Código de terceiros"
Clone-Pinned $Hunyuan (Join-Path $Root "workers/third_party/Hunyuan3D-2")

Step 5 "Interface web (frontend/dist)"
$front = Join-Path $Root "frontend"
if (-not (Test-Path (Join-Path $front "node_modules"))) { Run npm @("ci", "--no-audit", "--no-fund") $front }
Run npm @("run", "build", "--silent") $front
Ok "pronto"

Step 6 "Modelos"
if ($Pack) {
  Run uv @("run", "--project", "backend", "python", "-m", "app.fetch_models", "--pack", $Pack) (Join-Path $Root "backend")
} else {
  Ok "o app pergunta qual pacote baixar na primeira vez que abrir (ou rode: .\setup.ps1 -Pack standard)"
}

Write-Host "`nTudo instalado. Para abrir:  .\start.ps1   (ou start.cmd)" -ForegroundColor Green
Write-Host "Dica: no Painel de Controle NVIDIA, deixe 'CUDA - Sysmem Fallback Policy' em 'Prefer No Sysmem Fallback'"
Write-Host "      para workers\envs\gpu\.venv\Scripts\python.exe (falta de VRAM vira erro claro em vez de lentidão)."
