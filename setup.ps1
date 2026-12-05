<#
.SYNOPSIS
  Zero-friction setup helper for Roshi's Transcription MCP Antigravity Plugin & CLI (Windows).
.PARAMETER InstallPlugin
  Copy this plugin into ~/.gemini/config/plugins/roshi-transcription-mcp for Antigravity auto-discovery.
.PARAMETER SkipNemoSpeech
  Skip auto-installing NVIDIA NeMo-Speech.cpp if it is missing.
.PARAMETER SkipModels
  Skip auto-pulling missing default models (nemotron-3-diarization, nemotron-3.5, parakeet-tdt).
.PARAMETER PullSortformer
  Also pull nvidia/diar_streaming_sortformer_4spk-v2 as an optional secondary diarizer.
#>
param(
    [switch]$InstallPlugin,
    [switch]$SkipNemoSpeech,
    [switch]$SkipModels,
    [switch]$PullSortformer
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot

Write-Host "==> Checking Python..." -ForegroundColor Cyan
$py = Get-Command python -ErrorAction Stop
Write-Host "    Found: $($py.Source)"

Write-Host "==> Checking NeMo-Speech.cpp runtime..." -ForegroundColor Cyan
$nemoBin = Join-Path $env:LOCALAPPDATA "Programs\NeMoSpeech\bin\nemo-speech.exe"
if (-not (Test-Path $nemoBin)) {
    $cmd = Get-Command nemo-speech -ErrorAction SilentlyContinue
    if ($cmd) { $nemoBin = $cmd.Source }
}
if (-not (Test-Path $nemoBin)) {
    if ($SkipNemoSpeech) {
        Write-Warning "nemo-speech.exe not found (skipped auto-install via -SkipNemoSpeech)."
    } else {
        Write-Host "    nemo-speech.exe not found. Installing via NVIDIA NeMo-Speech.cpp official installer..." -ForegroundColor Yellow
        Invoke-RestMethod "https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.ps1" | Invoke-Expression
        $nemoBin = Join-Path $env:LOCALAPPDATA "Programs\NeMoSpeech\bin\nemo-speech.exe"
    }
}
if (Test-Path $nemoBin) {
    Write-Host "    Found: $nemoBin" -ForegroundColor Green
    & $nemoBin doctor
} else {
    Write-Warning "nemo-speech.exe is still not found. Run: irm https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.ps1 | iex"
}

Write-Host "==> Checking FFmpeg..." -ForegroundColor Cyan
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ffmpeg) {
    Write-Host "    Found system FFmpeg: $($ffmpeg.Source)" -ForegroundColor Green
} else {
    Write-Host "    System FFmpeg not on PATH — bundled imageio-ffmpeg will be installed into the plugin venv automatically." -ForegroundColor Yellow
}

if ($InstallPlugin) {
    $Target = Join-Path $env:USERPROFILE ".gemini\config\plugins\roshi-transcription-mcp"
    Write-Host "==> Installing Roshi's Transcription MCP plugin to $Target ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $Items = @(
        "plugin.json",
        "mcp_config.json",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "bootstrap_mcp.py",
        "run_mcp.py",
        "setup.ps1",
        "setup.sh",
        "transcription-tool.ps1",
        "assets",
        "rules",
        "skills",
        "diarization_mcp"
    )
    foreach ($item in $Items) {
        $src = Join-Path $RepoRoot $item
        $dst = Join-Path $Target $item
        if (Test-Path $src) {
            if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
            Copy-Item -Recurse -Force $src $dst
        }
    }
    Get-ChildItem -Path $Target -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "    Plugin installed!" -ForegroundColor Green
}

Write-Host "==> Pre-warming Python environment (mcp, reportlab, python-docx, imageio-ffmpeg)..." -ForegroundColor Cyan
$VenvDir = Join-Path $env:USERPROFILE ".cache\roshi-transcription-mcp\venv"
if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    python -m venv $VenvDir
}
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPy -m pip install --quiet --upgrade pip
& $VenvPy -m pip install --quiet "mcp>=2.0.0" "reportlab>=4.2.0" "python-docx>=1.1.0" "imageio-ffmpeg>=0.5.1"
"ok" | Set-Content -Path (Join-Path $VenvDir ".deps_ready_v2") -Encoding ASCII
Write-Host "    Python environment ready at $VenvDir" -ForegroundColor Green

if ((-not $SkipModels) -and (Test-Path $nemoBin)) {
    Write-Host "==> Ensuring required models are cached (nemotron-3-diarization, nemotron-3.5, parakeet-tdt)..." -ForegroundColor Cyan
    $env:PYTHONPATH = $RepoRoot
    & $VenvPy -m diarization_mcp.cli setup --profile dual --no-nemo --no-ffmpeg | Out-Null
    Write-Host "    Model check/pull complete!" -ForegroundColor Green
}

if ($PullSortformer -and (Test-Path $nemoBin)) {
    Write-Host "==> Pulling sortformer into NeMoSpeech model cache..." -ForegroundColor Cyan
    & $nemoBin pull sortformer
}

Write-Host ""
Write-Host "All set! Next steps:" -ForegroundColor Green
Write-Host "  - In Antigravity, ask: 'Run diarization doctor to verify my GPU and models'"
Write-Host "  - Or from CLI: .\transcription-tool.ps1 transcribe 'C:\path\to\hearing.mp3' --profile dual"
