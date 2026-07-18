param(
    [ValidateSet('auto', 'cpu', 'vulkan', 'openvino', 'metal')]
    [string]$Backend = $(if ($env:COLIBRI_BACKEND) { $env:COLIBRI_BACKEND } else { 'auto' }),
    [ValidateSet('efficient', 'adaptive', 'full')]
    [string]$Utilization = $(if ($env:COLI_UTILIZATION) { $env:COLI_UTILIZATION } else { 'adaptive' })
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $env:COLI_MODEL) {
    throw 'Set COLI_MODEL to a converted Colibri model directory.'
}

$env:COLI_CUDA = '0'
Remove-Item Env:COLI_GPU, Env:COLI_GPUS, Env:CUDA_DENSE, Env:CUDA_EXPERT_GB -ErrorAction SilentlyContinue

$arguments = @(
    (Join-Path $root 'c\coli'), 'serve',
    '--model', $env:COLI_MODEL,
    '--host', $(if ($env:COLIBRI_HOST) { $env:COLIBRI_HOST } else { '127.0.0.1' }),
    '--port', $(if ($env:COLIBRI_PORT) { $env:COLIBRI_PORT } else { '8000' }),
    '--model-id', $(if ($env:COLIBRI_MODEL_ID) { $env:COLIBRI_MODEL_ID } else { 'colibri-local' }),
    '--api-key', $(if ($env:COLI_API_KEY) { $env:COLI_API_KEY } else { 'local-secret' }),
    '--backend', $Backend,
    '--utilization', $Utilization,
    '--auto-tier'
)
if ($env:COLIBRI_RAM_GB) { $arguments += @('--ram', $env:COLIBRI_RAM_GB) }

& python @arguments
exit $LASTEXITCODE
