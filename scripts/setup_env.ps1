param(
    [string]$Python = "python",
    [string]$TorchIndexUrl = ""
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
$VenvRoot = Join-Path $AppRoot ".venv"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv $VenvRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the virtual environment."
    }
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Could not update pip."
}

if ($TorchIndexUrl) {
    & $VenvPython -m pip install torch torchvision --index-url $TorchIndexUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install PyTorch from $TorchIndexUrl"
    }
}

Push-Location $AppRoot
try {
    & $VenvPython -m pip install --no-build-isolation -e .
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install the project package."
    }
}
finally {
    Pop-Location
}

Write-Host "Environment ready: $VenvPython"
