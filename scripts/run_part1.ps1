param(
    [string]$Python = "",
    [string]$AssetRoot = ""
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $Candidates = @(
        (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
        (Join-Path $ProjectRoot "external\venv\Scripts\python.exe")
    )
    $Python = $Candidates | Where-Object {
        Test-Path -LiteralPath $_
    } | Select-Object -First 1
}
if (-not $Python -or -not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found. Run scripts\setup_env.ps1 first."
}

if (-not $AssetRoot) {
    $AssetRoot = Join-Path $ProjectRoot "external"
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"

& $Python -m aiaa3201_depth.part1_stereo `
    --algorithm both `
    --download-root $AssetRoot
if ($LASTEXITCODE -ne 0) {
    throw "Middlebury stereo run failed."
}

& $Python -m aiaa3201_depth.part1_frame_depth `
    --download-root $AssetRoot `
    --frame-limit 100 `
    --input-size 518 `
    --precision fp32
if ($LASTEXITCODE -ne 0) {
    throw "Frame-wise depth run failed."
}

Write-Host "Part 1 completed."
Write-Host "Outputs: $(Join-Path $ProjectRoot 'outputs\part1')"
