[CmdletBinding()]
param(
    [switch]$SkipLlama,
    [switch]$SkipColibriBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root "c\mio_env"
$VenvPython = Join-Path $Venv "Scripts\python.exe"

function New-AiVirtualEnvironment {
    $Py = Get-Command py -ErrorAction SilentlyContinue
    if ($Py) {
        foreach ($Selector in @("-3.11", "-3.10", "-3.12")) {
            & $Py.Source $Selector -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) {
                & $Py.Source $Selector -m venv $Venv
                if ($LASTEXITCODE -ne 0) { throw "failed to create Python environment" }
                return
            }
        }
        throw "Python 3.10, 3.11, or 3.12 is required for the DirectML media adapter"
    }
    $Python = Get-Command python -ErrorAction Stop
    & $Python.Source -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,13)"
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.10, 3.11, or 3.12 is required for the DirectML media adapter"
    }
    & $Python.Source -m venv $Venv
}

Write-Host "[1/4] Creating the isolated native-Windows AI environment"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    New-AiVirtualEnvironment
}

Write-Host "[2/4] Installing DirectML graph, training, and media adapters (no CUDA package)"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $Root "requirements\ai-runtime-windows.txt")

if (-not $SkipLlama) {
    Write-Host "[3/4] Installing the current upstream llama.cpp Windows package"
    $Winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($Winget) {
        & $Winget.Source install --id ggml.llamacpp --exact --source winget `
            --accept-package-agreements --accept-source-agreements
    } else {
        Write-Warning "winget is unavailable; install llama.cpp separately or use Colibri/ONNX."
    }
} else {
    Write-Host "[3/4] llama.cpp installation skipped"
}

if (-not $SkipColibriBuild) {
    Write-Host "[4/4] Building the best detected native Colibri backend"
    & $VenvPython (Join-Path $Root "scripts\build-colibri-auto.py")
} else {
    Write-Host "[4/4] Colibri build skipped"
}

Write-Host ""
Write-Host "Installed adapters:"
& $VenvPython (Join-Path $Root "scripts\auto-route.py") adapters
Write-Host ""
Write-Host "Run a model with:"
Write-Host ".\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run <MODEL>"
