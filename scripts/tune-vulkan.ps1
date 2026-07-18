<#
.SYNOPSIS
Correctness-gated Vulkan workgroup tuner for Instinct's native backend.

.DESCRIPTION
Builds the native Vulkan benchmark and compiles backend_vulkan_fast.comp for
each requested workgroup size. By default it tunes the packed-INT8/subgroup
kernel; -Kernel portable tunes the shared-memory fallback. Every shader is
tested repeatedly against the CPU reference for the two OLMoE expert matrix
shapes at decode (S=1) and prefill (S=16). A candidate is rejected if
compilation, execution, parsing, or any correctness-gated run fails.

The primary winner minimizes the weighted decode latency for two 2048->1024
matmuls and one 1024->2048 matmul. A separate S=16 winner is also reported.
The script does not overwrite the shipped runtime profile. Use -KeepArtifacts
or -OutputDirectory, then point COLI_VULKAN_SHADER at the reported winner.

.EXAMPLE
pwsh -File scripts/tune-vulkan.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts/tune-vulkan.ps1 -Repeats 5 -KeepArtifacts

.EXAMPLE
pwsh -File scripts/tune-vulkan.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [int[]] $WorkgroupSizes = @(32, 64, 128, 256, 512),

    [ValidateRange(1, 20)]
    [int] $Repeats = 3,

    [ValidateRange(1, 100000)]
    [int] $DecodeIterations = 200,

    [ValidateRange(1, 100000)]
    [int] $PrefillIterations = 60,

    [ValidateSet(0, 1, 2, 3)]
    [int] $Format = 1,

    [ValidateSet('portable', 'subgroup-int8')]
    [string] $Kernel = 'subgroup-int8',

    [string] $OutputDirectory,

    [switch] $KeepArtifacts,

    [switch] $DryRun
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

function Find-FirstFile {
    param([string[]] $Candidates)
    foreach ($candidate in $Candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate)) { continue }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

function Find-CommandPath {
    param([string] $Name)
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -ne $command) { return $command.Source }
    return $null
}

function Get-Median {
    param([double[]] $Values)
    if ($Values.Count -eq 0) { throw 'Cannot calculate the median of an empty list.' }
    $ordered = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($ordered.Count / 2)
    if (($ordered.Count % 2) -eq 1) { return [double]$ordered[$middle] }
    return ([double]$ordered[$middle - 1] + [double]$ordered[$middle]) / 2.0
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string] $FilePath,
        [Parameter(Mandatory = $true)][string[]] $Arguments
    )
    # Windows PowerShell represents native stderr as ErrorRecord objects. Keep
    # both streams as strings because the Vulkan backend reports its device on
    # stderr even on successful runs.
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $lines = @(& $FilePath @Arguments 2>&1 | ForEach-Object { $_.ToString() })
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldPreference
    }
    return [pscustomobject]@{ ExitCode = $exitCode; Lines = $lines }
}

function Read-BenchmarkResult {
    param([string[]] $Lines)
    $line = $Lines | Where-Object { $_ -match '^VULKAN_BENCH\s' } | Select-Object -Last 1
    if ($null -eq $line) { return $null }

    $values = @{}
    foreach ($match in [regex]::Matches($line, '(?<key>[A-Za-z_]+)=(?:"(?<quoted>[^"]*)"|(?<plain>\S+))')) {
        $value = $match.Groups['plain'].Value
        if ($match.Groups['quoted'].Success) { $value = $match.Groups['quoted'].Value }
        $values[$match.Groups['key'].Value] = $value
    }
    foreach ($required in @('device', 'calls_per_s', 'gflops', 'max_abs', 'max_rel')) {
        if (-not $values.ContainsKey($required)) { return $null }
    }
    return [pscustomobject]@{
        Device       = [string]$values['device']
        CallsPerSec  = [double]::Parse($values['calls_per_s'], [Globalization.CultureInfo]::InvariantCulture)
        Gflops       = [double]::Parse($values['gflops'], [Globalization.CultureInfo]::InvariantCulture)
        MaxAbs       = [double]::Parse($values['max_abs'], [Globalization.CultureInfo]::InvariantCulture)
        MaxRel       = [double]::Parse($values['max_rel'], [Globalization.CultureInfo]::InvariantCulture)
        Raw          = $line
    }
}

function Measure-Shape {
    param(
        [string] $Benchmark,
        [string] $Shader,
        [int] $Samples,
        [int] $InputSize,
        [int] $OutputSize,
        [int] $Iterations,
        [int] $RepeatCount,
        [int] $WeightFormat
    )
    $calls = New-Object 'System.Collections.Generic.List[double]'
    $gflops = New-Object 'System.Collections.Generic.List[double]'
    $maximumAbsoluteError = 0.0
    $maximumRelativeError = 0.0
    $device = ''
    $env:COLI_VULKAN_SHADER = $Shader

    for ($repeat = 1; $repeat -le $RepeatCount; $repeat++) {
        $run = Invoke-Native -FilePath $Benchmark -Arguments @(
            [string]$WeightFormat, [string]$Samples, [string]$InputSize,
            [string]$OutputSize, [string]$Iterations
        )
        if ($run.ExitCode -ne 0) {
            return [pscustomobject]@{
                Accepted = $false
                Reason = "benchmark exited $($run.ExitCode): $($run.Lines -join ' | ')"
            }
        }
        try {
            $parsed = Read-BenchmarkResult -Lines $run.Lines
        } catch {
            return [pscustomobject]@{ Accepted = $false; Reason = "could not parse benchmark numbers: $($_.Exception.Message)" }
        }
        if ($null -eq $parsed) {
            return [pscustomobject]@{ Accepted = $false; Reason = "benchmark result line missing: $($run.Lines -join ' | ')" }
        }
        if ([double]::IsNaN($parsed.MaxAbs) -or [double]::IsInfinity($parsed.MaxAbs) -or
            [double]::IsNaN($parsed.MaxRel) -or [double]::IsInfinity($parsed.MaxRel) -or
            $parsed.MaxAbs -lt 0.0 -or $parsed.MaxRel -lt 0.0 -or
            ($parsed.MaxAbs -gt 0.02 -and $parsed.MaxRel -gt 0.002)) {
            return [pscustomobject]@{
                Accepted = $false
                Reason = "correctness gate failed: max_abs=$($parsed.MaxAbs), max_rel=$($parsed.MaxRel)"
            }
        }
        if (-not [double]::IsNaN($parsed.CallsPerSec) -and
            -not [double]::IsInfinity($parsed.CallsPerSec) -and
            $parsed.CallsPerSec -gt 0.0 -and
            -not [double]::IsNaN($parsed.Gflops) -and
            -not [double]::IsInfinity($parsed.Gflops) -and
            $parsed.Gflops -gt 0.0) {
            $calls.Add($parsed.CallsPerSec)
            $gflops.Add($parsed.Gflops)
        } else {
            return [pscustomobject]@{ Accepted = $false; Reason = "benchmark returned invalid throughput: $($parsed.Raw)" }
        }
        $maximumAbsoluteError = [Math]::Max($maximumAbsoluteError, $parsed.MaxAbs)
        $maximumRelativeError = [Math]::Max($maximumRelativeError, $parsed.MaxRel)
        $device = $parsed.Device
    }

    return [pscustomobject]@{
        Accepted   = $true
        Device     = $device
        CallsPerSec = Get-Median -Values $calls.ToArray()
        Gflops     = Get-Median -Values $gflops.ToArray()
        MaxAbs     = $maximumAbsoluteError
        MaxRel     = $maximumRelativeError
    }
}

$scriptPath = $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$shaderSource = Join-Path $repoRoot 'c\backend_vulkan_fast.comp'
$backendSource = Join-Path $repoRoot 'c\backend_vulkan.c'
$benchmarkSource = Join-Path $repoRoot 'c\tools\bench_vulkan_backend.c'

foreach ($requiredSource in @($shaderSource, $backendSource, $benchmarkSource)) {
    if (-not (Test-Path -LiteralPath $requiredSource -PathType Leaf)) {
        throw "Required source file not found: $requiredSource"
    }
}
foreach ($size in $WorkgroupSizes) {
    if ($size -lt 1 -or $size -gt 1024 -or (($size -band ($size - 1)) -ne 0)) {
        throw "Workgroup size must be a power of two between 1 and 1024: $size"
    }
}

$sdkRoots = New-Object 'System.Collections.Generic.List[string]'
if (-not [string]::IsNullOrWhiteSpace($env:VULKAN_SDK)) { $sdkRoots.Add($env:VULKAN_SDK) }
if (Test-Path -LiteralPath 'C:\VulkanSDK' -PathType Container) {
    Get-ChildItem -LiteralPath 'C:\VulkanSDK' -Directory |
        Sort-Object Name -Descending |
        ForEach-Object { $sdkRoots.Add($_.FullName) }
}

$shaderCompilerCandidates = New-Object 'System.Collections.Generic.List[string]'
foreach ($root in $sdkRoots) {
    $shaderCompilerCandidates.Add((Join-Path $root 'Bin\glslangValidator.exe'))
}
$shaderCompilerCandidates.Add((Find-CommandPath -Name 'glslangValidator.exe'))
$shaderCompiler = Find-FirstFile -Candidates $shaderCompilerCandidates.ToArray()
if ($null -eq $shaderCompiler) {
    throw 'glslangValidator.exe was not found. Install the Vulkan SDK or set VULKAN_SDK.'
}
$sdkRoot = Split-Path -Parent (Split-Path -Parent $shaderCompiler)
$vulkanInclude = Join-Path $sdkRoot 'Include'
if (-not (Test-Path -LiteralPath (Join-Path $vulkanInclude 'vulkan\vulkan.h') -PathType Leaf)) {
    throw "Vulkan headers were not found below $vulkanInclude"
}

$gccCandidates = @(
    (Find-CommandPath -Name 'gcc.exe'),
    'C:\msys64\ucrt64\bin\gcc.exe',
    'C:\msys64\mingw64\bin\gcc.exe',
    'C:\msys2\ucrt64\bin\gcc.exe',
    'C:\msys2\mingw64\bin\gcc.exe'
)
$gcc = $null
$gccBin = $null
$gccLibrary = $null
foreach ($candidate in $gccCandidates) {
    $candidatePath = Find-FirstFile -Candidates @($candidate)
    if ($null -eq $candidatePath) { continue }
    $candidateBin = Split-Path -Parent $candidatePath
    $candidateLibrary = Join-Path (Split-Path -Parent $candidateBin) 'lib'
    if (Test-Path -LiteralPath (Join-Path $candidateLibrary 'libvulkan-1.dll.a') -PathType Leaf) {
        $gcc = $candidatePath
        $gccBin = $candidateBin
        $gccLibrary = $candidateLibrary
        break
    }
}
if ($null -eq $gcc) {
    throw 'A native MinGW GCC with libvulkan-1.dll.a was not found. Install MSYS2 UCRT64.'
}

$explicitOutput = -not [string]::IsNullOrWhiteSpace($OutputDirectory)
if (-not $explicitOutput) {
    $OutputDirectory = Join-Path ([IO.Path]::GetTempPath()) ("instinct-vulkan-tune-{0}" -f $PID)
}
$artifactDirectory = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $artifactDirectory -Force | Out-Null
$benchmarkExecutable = Join-Path $artifactDirectory 'bench-vulkan.exe'

$savedPath = $env:PATH
$savedShader = $env:COLI_VULKAN_SHADER
$savedAllowSoftware = $env:COLI_VULKAN_ALLOW_SOFTWARE
$createdFiles = New-Object 'System.Collections.Generic.List[string]'
try {
    $env:PATH = "$gccBin;$(Split-Path -Parent $shaderCompiler);$savedPath"
    $env:COLI_VULKAN_ALLOW_SOFTWARE = '0'
    Write-Host "Repository:      $repoRoot"
    Write-Host "Shader compiler: $shaderCompiler"
    Write-Host "C compiler:      $gcc"
    Write-Host "Artifacts:       $artifactDirectory"

    $compileArguments = @(
        '-O3', '-std=c11', '-march=native', '-pthread',
        $benchmarkSource, $backendSource,
        "-I$vulkanInclude", "-L$gccLibrary",
        '-lvulkan-1', '-lm', '-o', $benchmarkExecutable
    )
    if ($DryRun) {
        Write-Host "DRY RUN: $gcc $($compileArguments -join ' ')"
        foreach ($size in $WorkgroupSizes) {
            $spv = Join-Path $artifactDirectory ("backend-vulkan-{0}-wg{1}.spv" -f $Kernel, $size)
            $defines = "-DCOLI_VULKAN_LOCAL_SIZE=$size"
            if ($Kernel -eq 'subgroup-int8') {
                $defines += ' -DCOLI_VULKAN_VECTOR_INT8=1 -DCOLI_VULKAN_USE_SUBGROUPS=1'
            }
            Write-Host "DRY RUN: $shaderCompiler -V --target-env vulkan1.1 $defines -o $spv $shaderSource"
        }
        Write-Host 'DRY RUN: benchmark each candidate for S=1 and S=16 at 2048->1024 and 1024->2048.'
        return
    }

    Write-Host 'Building native benchmark...'
    $compile = Invoke-Native -FilePath $gcc -Arguments $compileArguments
    if ($compile.ExitCode -ne 0) {
        throw "Native benchmark compilation failed ($($compile.ExitCode)):`n$($compile.Lines -join [Environment]::NewLine)"
    }
    $createdFiles.Add($benchmarkExecutable)

    $accepted = New-Object 'System.Collections.Generic.List[object]'
    $rejected = New-Object 'System.Collections.Generic.List[object]'
    foreach ($size in $WorkgroupSizes) {
        Write-Host "Testing $Kernel workgroup $size..."
        $spv = Join-Path $artifactDirectory ("backend-vulkan-{0}-wg{1}.spv" -f $Kernel, $size)
        $shaderArguments = @(
            '-V', '--target-env', 'vulkan1.1',
            "-DCOLI_VULKAN_LOCAL_SIZE=$size"
        )
        if ($Kernel -eq 'subgroup-int8') {
            $shaderArguments += @('-DCOLI_VULKAN_VECTOR_INT8=1', '-DCOLI_VULKAN_USE_SUBGROUPS=1')
        }
        $shaderArguments += @('-o', $spv, $shaderSource)
        $shaderBuild = Invoke-Native -FilePath $shaderCompiler -Arguments $shaderArguments
        if ($shaderBuild.ExitCode -ne 0) {
            $rejected.Add([pscustomobject]@{ Workgroup = $size; Reason = "shader compilation failed: $($shaderBuild.Lines -join ' | ')" })
            continue
        }
        $createdFiles.Add($spv)

        $measurements = @{}
        $failed = $false
        # The selected pipeline also serves non-INT8 tensors. Gate every
        # candidate on all four formats and an odd width before timing the
        # aligned OLMoE shapes, so vector-tail or format regressions cannot win.
        foreach ($validationFormat in 0, 1, 2, 3) {
            $validation = Measure-Shape -Benchmark $benchmarkExecutable -Shader $spv `
                -Samples 3 -InputSize 17 -OutputSize 11 -Iterations 1 `
                -RepeatCount 1 -WeightFormat $validationFormat
            if (-not $validation.Accepted) {
                $rejected.Add([pscustomobject]@{
                    Workgroup = $size
                    Reason = "format $validationFormat odd-width gate rejected: $($validation.Reason)"
                })
                $failed = $true
                break
            }
        }
        if ($failed) { continue }
        foreach ($shape in @(
            @{ Name = 'DecodeGate'; Samples = 1;  Input = 2048; Output = 1024; Iterations = $DecodeIterations },
            @{ Name = 'DecodeDown'; Samples = 1;  Input = 1024; Output = 2048; Iterations = $DecodeIterations },
            @{ Name = 'PrefillGate'; Samples = 16; Input = 2048; Output = 1024; Iterations = $PrefillIterations },
            @{ Name = 'PrefillDown'; Samples = 16; Input = 1024; Output = 2048; Iterations = $PrefillIterations }
        )) {
            $measurement = Measure-Shape -Benchmark $benchmarkExecutable -Shader $spv `
                -Samples $shape.Samples -InputSize $shape.Input -OutputSize $shape.Output `
                -Iterations $shape.Iterations -RepeatCount $Repeats -WeightFormat $Format
            if (-not $measurement.Accepted) {
                $rejected.Add([pscustomobject]@{
                    Workgroup = $size
                    Reason = "$($shape.Name) rejected: $($measurement.Reason)"
                })
                $failed = $true
                break
            }
            $measurements[$shape.Name] = $measurement
        }
        if ($failed) { continue }

        # Both OLMoE projections contain the same number of operations for a
        # given S. Compute an effective throughput from the weighted latency,
        # rather than averaging GFLOP/s (which would overvalue fast calls).
        $decodeLatency = 2.0 / $measurements.DecodeGate.CallsPerSec + 1.0 / $measurements.DecodeDown.CallsPerSec
        $prefillLatency = 2.0 / $measurements.PrefillGate.CallsPerSec + 1.0 / $measurements.PrefillDown.CallsPerSec
        $operationsPerDecodeCall = 2.0 * 1.0 * 2048.0 * 1024.0
        $operationsPerPrefillCall = 2.0 * 16.0 * 2048.0 * 1024.0
        $accepted.Add([pscustomobject]@{
            Kernel           = $Kernel
            Workgroup        = $size
            Device           = $measurements.DecodeGate.Device
            DecodeMixGflops  = 3.0 * $operationsPerDecodeCall / $decodeLatency / 1e9
            DecodeMixPerSec  = 1.0 / $decodeLatency
            PrefillMixGflops = 3.0 * $operationsPerPrefillCall / $prefillLatency / 1e9
            PrefillMixPerSec = 1.0 / $prefillLatency
            GateS1Gflops     = $measurements.DecodeGate.Gflops
            DownS1Gflops     = $measurements.DecodeDown.Gflops
            GateS16Gflops    = $measurements.PrefillGate.Gflops
            DownS16Gflops    = $measurements.PrefillDown.Gflops
            MaxAbs           = (@($measurements.Values | ForEach-Object { $_.MaxAbs }) | Measure-Object -Maximum).Maximum
            MaxRel           = (@($measurements.Values | ForEach-Object { $_.MaxRel }) | Measure-Object -Maximum).Maximum
            Shader           = $spv
        })
    }

    if ($rejected.Count -gt 0) {
        Write-Host "`nRejected candidates (never eligible for selection):"
        $rejected | Format-Table -AutoSize | Out-Host
    }
    if ($accepted.Count -eq 0) {
        throw 'No workgroup passed every correctness-gated benchmark.'
    }

    Write-Host "`nCorrect candidates (median of $Repeats runs per shape):"
    $accepted |
        Sort-Object DecodeMixGflops -Descending |
        Select-Object Kernel, Workgroup, Device,
            @{Name='S1 mix GF/s'; Expression={ '{0:N3}' -f $_.DecodeMixGflops }},
            @{Name='S1 mixes/s'; Expression={ '{0:N3}' -f $_.DecodeMixPerSec }},
            @{Name='S16 mix GF/s'; Expression={ '{0:N3}' -f $_.PrefillMixGflops }},
            @{Name='gate S1'; Expression={ '{0:N3}' -f $_.GateS1Gflops }},
            @{Name='down S1'; Expression={ '{0:N3}' -f $_.DownS1Gflops }},
            @{Name='gate S16'; Expression={ '{0:N3}' -f $_.GateS16Gflops }},
            @{Name='down S16'; Expression={ '{0:N3}' -f $_.DownS16Gflops }},
            @{Name='max abs'; Expression={ '{0:G5}' -f $_.MaxAbs }},
            @{Name='max rel'; Expression={ '{0:G5}' -f $_.MaxRel }} |
        Format-Table -AutoSize | Out-Host

    $decodeWinner = $accepted | Sort-Object DecodeMixGflops -Descending | Select-Object -First 1
    $prefillWinner = $accepted | Sort-Object PrefillMixGflops -Descending | Select-Object -First 1
    $decodeShader = $decodeWinner.Shader
    $prefillShader = $prefillWinner.Shader
    if (-not $KeepArtifacts -and -not $explicitOutput) {
        $decodeShader = 'temporary artifact (use -KeepArtifacts or -OutputDirectory to retain it)'
        $prefillShader = $decodeShader
    }
    Write-Host ("`nDECODE WINNER: kernel={0}, WG={1}, weighted S1={2:N3} GFLOP/s, shader={3}" -f `
        $decodeWinner.Kernel, $decodeWinner.Workgroup, $decodeWinner.DecodeMixGflops, $decodeShader)
    Write-Host ("PREFILL WINNER: kernel={0}, WG={1}, weighted S16={2:N3} GFLOP/s, shader={3}" -f `
        $prefillWinner.Kernel, $prefillWinner.Workgroup, $prefillWinner.PrefillMixGflops, $prefillShader)
    $reproduce = "-DCOLI_VULKAN_LOCAL_SIZE=$($decodeWinner.Workgroup)"
    if ($decodeWinner.Kernel -eq 'subgroup-int8') {
        $reproduce += ' -DCOLI_VULKAN_VECTOR_INT8=1 -DCOLI_VULKAN_USE_SUBGROUPS=1'
    }
    Write-Host "Reproduce decode winner: $reproduce"
    if ($KeepArtifacts -or $explicitOutput) {
        Write-Host ("Use this custom shader: `$env:COLI_VULKAN_SHADER='{0}'" -f $decodeWinner.Shader)
    } else {
        Write-Host 'Rerun with -KeepArtifacts or -OutputDirectory before using the custom winner.'
    }
} finally {
    $env:PATH = $savedPath
    $env:COLI_VULKAN_SHADER = $savedShader
    $env:COLI_VULKAN_ALLOW_SOFTWARE = $savedAllowSoftware
    if (-not $KeepArtifacts -and -not $explicitOutput -and (Test-Path -LiteralPath $artifactDirectory -PathType Container)) {
        # Only remove files this invocation recorded, then remove the directory
        # if empty. Never recursively delete a caller-provided path.
        foreach ($createdFile in $createdFiles) {
            if (Test-Path -LiteralPath $createdFile -PathType Leaf) {
                Remove-Item -LiteralPath $createdFile -Force -ErrorAction SilentlyContinue
            }
        }
        Remove-Item -LiteralPath $artifactDirectory -Force -ErrorAction SilentlyContinue
    }
}
