# Activate phase0 virtual environment
# Run: .\activate.ps1  (or: & .\activate.ps1)
$ErrorActionPreference = "Stop"
$venvPath = Join-Path $PSScriptRoot "venv"
$activateScript = Join-Path $venvPath "Scripts" "Activate.ps1"
if (-not (Test-Path $activateScript)) {
    Write-Host "Creating venv..."
    python -m venv $venvPath
}
& $activateScript
Write-Host "Phase0 venv activated. Use 'deactivate' to exit."
