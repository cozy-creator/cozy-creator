<#
.SYNOPSIS
Build a per-SM C-ABI sidecar DLL (`strassen_kernels_sm<arch>.dll`) on Windows x86_64
using NVIDIA `nvcc` and MSVC with zero Python, PyTorch, or Triton dependencies.

.DESCRIPTION
Compiles `strassen_elementwise.cu`, `strassen_cudnn.cu`, and `strassen_conv_vae.cu`
(plus optional `cozy-runtime/kernels/csrc/` `int8`/`rms_rope` wrappers and
`strassen_cozy_shim.cu` when `-CozyRuntimeDir` is supplied) into a single native
Windows DLL exporting all `STRASSEN_EXPORT` C-ABI symbols.

Precision policy:
- `strassen_elementwise.cu`, `strassen_cudnn.cu`, and `strassen_conv_vae.cu` are
  compiled WITHOUT `--use_fast_math` so RMSNorm, AdaLN LayerNorm, Flash SDPA online
  softmax, 4D RoPE, SwiGLU, and rectified-flow Euler remain exact IEEE-754.

.EXAMPLE
.\crates\strassen\scripts\build_sidecar.ps1 -Arch sm89

.EXAMPLE
.\crates\strassen\scripts\build_sidecar.ps1 -Arch sm120 -Out C:\cozy\strassen_kernels_sm120.dll
#>

[CmdletBinding()]
param(
    [string]$Arch = $(if ($env:STRASSEN_SM_ARCH) { $env:STRASSEN_SM_ARCH } else { "89" }),
    [string]$Out = "",
    [string]$CozyRuntimeDir = $(if ($env:COZY_RUNTIME_DIR) { $env:COZY_RUNTIME_DIR } else { "" }),
    [string]$CutlassDir = $(if ($env:CUTLASS_DIR) { $env:CUTLASS_DIR } else { "" }),
    [string]$Nvcc = $(if ($env:NVCC) { $env:NVCC } else { "nvcc" })
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CsrcDir = (Resolve-Path (Join-Path $ScriptDir "..\csrc")).Path

$NormArch = $Arch.Trim().ToLowerInvariant() -replace "^sm_?", ""
$SupportedArches = @("80", "86", "89", "90", "100", "103", "120", "121")
if ($SupportedArches -notcontains $NormArch) {
    throw "Unsupported SM architecture '$Arch' (expected one of: $($SupportedArches -join ', '))"
}

if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = Join-Path (Join-Path $ScriptDir "..\target") "strassen_kernels_sm$NormArch.dll"
}

$NvccCmd = Get-Command $Nvcc -ErrorAction SilentlyContinue
if (-not $NvccCmd) {
    throw "'$Nvcc' not found in PATH; install CUDA Toolkit for Windows and run inside a Visual Studio x64 Developer Prompt, or pass -Nvcc <path>"
}

$OutDir = Split-Path -Parent $Out
if (-not [string]::IsNullOrWhiteSpace($OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

function Invoke-Nvcc {
    param([string[]]$Arguments)
    & $Nvcc @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc failed with exit code $LASTEXITCODE (args: $($Arguments -join ' '))"
    }
}

$BuildTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("strassen-kernels-sm$NormArch-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null

try {
    $CommonFlags = @(
        "-arch=sm_$NormArch",
        "-std=c++17",
        "-O3",
        "-Xcompiler", "/MD",
        "-Xcompiler", "/EHsc"
    )

    $Objs = New-Object System.Collections.Generic.List[string]

    Write-Host "[strassen-kernels] compiling strassen_elementwise.cu for sm_$NormArch (exact IEEE fp32 reductions)..."
    $ObjElementwise = Join-Path $BuildTmp "strassen_elementwise.obj"
    Invoke-Nvcc ($CommonFlags + @("-c", (Join-Path $CsrcDir "strassen_elementwise.cu"), "-o", $ObjElementwise))
    $Objs.Add($ObjElementwise)

    $CudnnSrc = Join-Path $CsrcDir "strassen_cudnn.cu"
    if (Test-Path -LiteralPath $CudnnSrc) {
        Write-Host "[strassen-kernels] compiling strassen_cudnn.cu (runtime LoadLibraryA cudnn64_9.dll SDPA + Conv2d)..."
        $ObjCudnn = Join-Path $BuildTmp "strassen_cudnn.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $CudnnSrc, "-o", $ObjCudnn))
        $Objs.Add($ObjCudnn)
    }

    Write-Host "[strassen-kernels] compiling strassen_conv_vae.cu for sm_$NormArch (Conv2d/GroupNorm/GEGLU/VAE)..."
    $ObjConvVae = Join-Path $BuildTmp "strassen_conv_vae.obj"
    Invoke-Nvcc ($CommonFlags + @("-c", (Join-Path $CsrcDir "strassen_conv_vae.cu"), "-o", $ObjConvVae))
    $Objs.Add($ObjConvVae)

    $EnableCozyKernels = if ($env:STRASSEN_INCLUDE_COZY_KERNELS) { $env:STRASSEN_INCLUDE_COZY_KERNELS } else { "auto" }
    if (-not [string]::IsNullOrWhiteSpace($CozyRuntimeDir) -and $EnableCozyKernels -ne "0") {
        $CozyCsrc = Join-Path $CozyRuntimeDir "kernels\csrc"
        if (-not (Test-Path -LiteralPath $CozyCsrc -PathType Container)) {
            throw "CozyRuntimeDir '$CozyRuntimeDir' does not contain kernels\csrc"
        }

        if ([string]::IsNullOrWhiteSpace($CutlassDir)) {
            $CutlassCandidates = @()
            $BuildRoot = Join-Path $CozyRuntimeDir "kernels\build"
            if (Test-Path -LiteralPath $BuildRoot -PathType Container) {
                $CutlassCandidates += Get-ChildItem -Path $BuildRoot -Directory -Filter "cutlass-*" | ForEach-Object { $_.FullName }
            }
            $CutlassCandidates += Join-Path $CozyRuntimeDir "third_party\cutlass"
            foreach ($Candidate in $CutlassCandidates) {
                if (Test-Path -LiteralPath (Join-Path $Candidate "include\cutlass\cutlass.h") -PathType Leaf) {
                    $CutlassDir = $Candidate
                    break
                }
            }
        }

        Write-Host "[strassen-kernels] compiling optional cozy-runtime rms_rope + rotate C-ABI wrappers from $CozyCsrc..."
        $ObjRmsRope = Join-Path $BuildTmp "rms_rope.obj"
        Invoke-Nvcc ($CommonFlags + @(
            "--expt-extended-lambda",
            "-I$CozyCsrc",
            "-c", (Join-Path $CozyCsrc "norm\rms_rope.cu"),
            "-o", $ObjRmsRope
        ))
        $Objs.Add($ObjRmsRope)

        $ObjRotate = Join-Path $BuildTmp "rotate.obj"
        Invoke-Nvcc ($CommonFlags + @(
            "--expt-relaxed-constexpr",
            "-I$CozyCsrc",
            "-I$(Join-Path $CozyCsrc 'gemm')",
            "-c", (Join-Path $CozyCsrc "gemm\rotate.cu"),
            "-o", $ObjRotate
        ))
        $Objs.Add($ObjRotate)

        if (-not [string]::IsNullOrWhiteSpace($CutlassDir) -and (Test-Path -LiteralPath (Join-Path $CutlassDir "include\cutlass\cutlass.h") -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime int8.convrot mma.sync GEMM (CUTLASS=$CutlassDir)..."
            $ObjGemmSm80 = Join-Path $BuildTmp "gemm_sm80.obj"
            Invoke-Nvcc ($CommonFlags + @(
                "--expt-relaxed-constexpr",
                "-DCOZY_MMA_SYNC",
                "-I$CozyCsrc",
                "-I$(Join-Path $CozyCsrc 'gemm')",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')",
                "-c", (Join-Path $CozyCsrc "gemm\gemm_sm80.cu"),
                "-o", $ObjGemmSm80
            ))
            $Objs.Add($ObjGemmSm80)

            $ObjShim = Join-Path $BuildTmp "strassen_cozy_shim.obj"
            Invoke-Nvcc ($CommonFlags + @(
                "-I$CozyCsrc",
                "-c", (Join-Path $CsrcDir "strassen_cozy_shim.cu"),
                "-o", $ObjShim
            ))
            $Objs.Add($ObjShim)
        } else {
            Write-Warning "[strassen-kernels] CUTLASS_DIR not found; skipping gemm_sm80.cu + strassen_cozy_shim.cu (pass -CutlassDir <DIR> to enable int8.convrot GEMM)"
        }
    }

    Write-Host "[strassen-kernels] linking $Out..."
    $LinkArgs = @(
        "-arch=sm_$NormArch",
        "--shared",
        "-Xcompiler", "/MD"
    ) + $Objs.ToArray() + @(
        "-o", $Out
    )
    Invoke-Nvcc $LinkArgs

    $Item = Get-Item -LiteralPath $Out
    Write-Host ("[strassen-kernels] built sidecar successfully: {0} ({1:N2} MiB)" -f $Item.FullName, ($Item.Length / 1MB))
}
finally {
    if (Test-Path -LiteralPath $BuildTmp) {
        Remove-Item -LiteralPath $BuildTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
