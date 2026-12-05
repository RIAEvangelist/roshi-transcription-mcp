<#
.SYNOPSIS
  Convenience PowerShell launcher for Roshi's Transcription CLI using the cached plugin venv.
.EXAMPLE
  .\transcription-tool.ps1 doctor
  .\transcription-tool.ps1 transcribe "C:\path\to\hearing.wav" --profile dual --court "SUPERIOR COURT OF THE STATE OF CALIFORNIA"
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$VenvPy = Join-Path $env:USERPROFILE ".cache\roshi-transcription-mcp\venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    $LocalPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $LocalPy) {
        $VenvPy = $LocalPy
    } else {
        $VenvPy = (Get-Command python -ErrorAction Stop).Source
    }
}

$env:PYTHONPATH = $RepoRoot + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
& $VenvPy -m diarization_mcp.cli @CliArgs
exit $LASTEXITCODE
