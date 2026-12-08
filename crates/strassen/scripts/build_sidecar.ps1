<#
.SYNOPSIS
Build a per-SM C-ABI sidecar DLL (`strassen_kernels_sm<arch>.dll`) on Windows x86_64
using NVIDIA `nvcc` and MSVC with zero Python, PyTorch, or Triton dependencies.

.DESCRIPTION
Compiles `strassen_elementwise.cu`, `strassen_cudnn.cu`, `strassen_conv_vae.cu`,
`strassen_vae_3d.cu`, and `strassen_audio_f32.cu`
(plus optional `cozy-runtime/kernels/csrc/` `rms_rope`, `rotate`, `conv8`, `svdq`, `gemm_sm80`,
and `strassen_cozy_shim.cu` when `-CozyRuntimeDir` / `COZY_RUNTIME_DIR` / `COZY_RUNTIME_KERNELS`
is supplied) into a single native Windows DLL exporting all `STRASSEN_EXPORT` C-ABI symbols.

Note: CUTLASS TMA GEMMs (`gemm_tma.cu` and `gemm_fp8.cu`) pass 128-byte-aligned TMA parameter
structs by value, which MSVC rejects (C2719), so those two units are Linux-only and their
`STRASSEN_HAVE_TMA_GEMM` / `STRASSEN_HAVE_FP8_GEMM` guards remain unset on Windows builds.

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
    [string]$CozyRuntimeDir = $(if ($env:COZY_RUNTIME_DIR) { $env:COZY_RUNTIME_DIR } elseif ($env:COZY_RUNTIME_KERNELS) { $env:COZY_RUNTIME_KERNELS } else { "" }),
    [string]$CutlassDir = $(if ($env:CUTLASS_DIR) { $env:CUTLASS_DIR } elseif ($env:CUTLASS) { $env:CUTLASS } else { "" }),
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

function Resolve-CozyCsrc {
    param([string]$BasePath)
    if (Test-Path -LiteralPath (Join-Path $BasePath "gemm") -PathType Container) {
        return $BasePath
    }
    $SubCsrc = Join-Path $BasePath "csrc"
    if (Test-Path -LiteralPath (Join-Path $SubCsrc "gemm") -PathType Container) {
        return $SubCsrc
    }
    $SubKernelsCsrc = Join-Path $BasePath "kernels\csrc"
    if (Test-Path -LiteralPath (Join-Path $SubKernelsCsrc "gemm") -PathType Container) {
        return $SubKernelsCsrc
    }
    return ""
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
    $CommonAFlags = @(
        "-gencode=arch=compute_${NormArch}a,code=sm_${NormArch}a",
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

    Write-Host "[strassen-kernels] compiling strassen_vae_3d.cu for sm_$NormArch (4-for-1 H3 3D Video/2D ViT VAE, exact IEEE fp32)..."
    $ObjVae3d = Join-Path $BuildTmp "strassen_vae_3d.obj"
    Invoke-Nvcc ($CommonFlags + @("-c", (Join-Path $CsrcDir "strassen_vae_3d.cu"), "-o", $ObjVae3d))
    $Objs.Add($ObjVae3d)

    Write-Host "[strassen-kernels] compiling strassen_audio_f32.cu for sm_$NormArch (strict-FP32 Audio VAE/Vocoder, exact IEEE fp32)..."
    $ObjAudioF32 = Join-Path $BuildTmp "strassen_audio_f32.obj"
    Invoke-Nvcc ($CommonFlags + @("-c", (Join-Path $CsrcDir "strassen_audio_f32.cu"), "-o", $ObjAudioF32))
    $Objs.Add($ObjAudioF32)

    $EnableCozyKernels = if ($env:STRASSEN_INCLUDE_COZY_KERNELS) { $env:STRASSEN_INCLUDE_COZY_KERNELS } else { "auto" }
    if (-not [string]::IsNullOrWhiteSpace($CozyRuntimeDir) -and $EnableCozyKernels -ne "0") {
        $CozyCsrc = Resolve-CozyCsrc -BasePath $CozyRuntimeDir
        if ([string]::IsNullOrWhiteSpace($CozyCsrc)) {
            throw "CozyRuntimeDir '$CozyRuntimeDir' does not contain kernels\csrc or gemm\ sources"
        }
        $CozyCsrc = (Resolve-Path -LiteralPath $CozyCsrc).Path
        $CozyKernelsRoot = Split-Path -Parent $CozyCsrc
        $CozyRepoRoot = Split-Path -Parent $CozyKernelsRoot

        if ([string]::IsNullOrWhiteSpace($CutlassDir)) {
            $CutlassCandidates = @()
            $BuildRoot = Join-Path $CozyKernelsRoot "build"
            if (Test-Path -LiteralPath $BuildRoot -PathType Container) {
                $CutlassCandidates += Get-ChildItem -Path $BuildRoot -Directory -Filter "cutlass-*" | ForEach-Object { $_.FullName }
            }
            $CutlassCandidates += Join-Path $CozyRepoRoot "third_party\cutlass"
            foreach ($Candidate in $CutlassCandidates) {
                if (Test-Path -LiteralPath (Join-Path $Candidate "include\cutlass\cutlass.h") -PathType Leaf) {
                    $CutlassDir = $Candidate
                    break
                }
            }
        }

        $ShimFlags = New-Object System.Collections.Generic.List[string]

        $RmsRopeSrc = Join-Path $CozyCsrc "norm\rms_rope.cu"
        if (Test-Path -LiteralPath $RmsRopeSrc -PathType Leaf) {
            Write-Host "[strassen-kernels] compiling cozy-runtime norm\rms_rope.cu for sm_$NormArch..."
            $ObjRmsRope = Join-Path $BuildTmp "rms_rope.obj"
            Invoke-Nvcc ($CommonFlags + @(
                "--expt-extended-lambda",
                "--use_fast_math",
                "-I$CozyCsrc",
                "-c", $RmsRopeSrc,
                "-o", $ObjRmsRope
            ))
            $Objs.Add($ObjRmsRope)
            $ShimFlags.Add("-DSTRASSEN_HAVE_RMS_ROPE")
        }

        Write-Host "[strassen-kernels] compiling cozy-runtime gemm\rotate.cu (Prologue + FP8/INT8 quant + GEMV) for sm_$NormArch..."
        $ObjRotate = Join-Path $BuildTmp "rotate.obj"
        Invoke-Nvcc ($CommonFlags + @(
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/Zc:__cplusplus",
            "-I$CozyCsrc",
            "-I$(Join-Path $CozyCsrc 'gemm')",
            "-c", (Join-Path $CozyCsrc "gemm\rotate.cu"),
            "-o", $ObjRotate
        ))
        $Objs.Add($ObjRotate)

        # conv8.cu targets int8 mma.sync across sm_80..sm_121, excluding sm_103 (B300 lacks int8 MMA).
        $Conv8Src = Join-Path $CozyCsrc "conv\conv8.cu"
        if ($NormArch -ne "103" -and (Test-Path -LiteralPath $Conv8Src -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime conv\conv8.cu (NDHWC INT8 Conv3d) for sm_$NormArch..."
            $ObjConv8 = Join-Path $BuildTmp "conv8.obj"
            Invoke-Nvcc ($CommonFlags + @(
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-I$CozyCsrc",
                "-I$(Join-Path $CozyCsrc 'conv')",
                "-c", $Conv8Src,
                "-o", $ObjConv8
            ))
            $Objs.Add($ObjConv8)
            $ShimFlags.Add("-DSTRASSEN_HAVE_CONV8")
        }

        # svdq.cu targets Blackwell consumer/prosumer block-scaled FP4 MMA (`sm_120a`/`sm_121a`).
        $SvdqSrc = Join-Path $CozyCsrc "gemm\svdq.cu"
        if (($NormArch -eq "120" -or $NormArch -eq "121") -and (Test-Path -LiteralPath $SvdqSrc -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime gemm\svdq.cu (NVFP4 SVDQuant) for sm_${NormArch}a..."
            $ObjSvdq = Join-Path $BuildTmp "svdq.obj"
            Invoke-Nvcc ($CommonAFlags + @(
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-I$CozyCsrc",
                "-I$(Join-Path $CozyCsrc 'gemm')",
                "-c", $SvdqSrc,
                "-o", $ObjSvdq
            ))
            $Objs.Add($ObjSvdq)
            $ShimFlags.Add("-DSTRASSEN_HAVE_SVDQ")
        }

        # w4a8.cu targets group-16 W4A8 ConvRot-256 mma.sync across sm_80..sm_121 (excluding sm_103).
        $W4a8Src = Join-Path $CozyCsrc "gemm\w4a8.cu"
        if ($NormArch -ne "103" -and (Test-Path -LiteralPath $W4a8Src -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime gemm\w4a8.cu (W4A8 ConvRot) for sm_$NormArch..."
            $ObjW4a8 = Join-Path $BuildTmp "w4a8.obj"
            Invoke-Nvcc ($CommonFlags + @(
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-I$CozyCsrc",
                "-I$(Join-Path $CozyCsrc 'gemm')",
                "-c", $W4a8Src,
                "-o", $ObjW4a8
            ))
            $Objs.Add($ObjW4a8)
            $ShimFlags.Add("-DSTRASSEN_HAVE_W4A8")
        }

        if (-not [string]::IsNullOrWhiteSpace($CutlassDir) -and (Test-Path -LiteralPath (Join-Path $CutlassDir "include\cutlass\cutlass.h") -PathType Leaf)) {
            $GemmSm80Src = Join-Path $CozyCsrc "gemm\gemm_sm80.cu"
            if ($NormArch -ne "103" -and (Test-Path -LiteralPath $GemmSm80Src -PathType Leaf)) {
                Write-Host "[strassen-kernels] compiling cozy-runtime gemm\gemm_sm80.cu (int8.convrot mma.sync, CUTLASS=$CutlassDir)..."
                $ObjGemmSm80 = Join-Path $BuildTmp "gemm_sm80.obj"
                # CUDA 13.2 CCCL (`cuda/std/__cccl/preprocessor.h`) requires MSVC's standard
                # conforming preprocessor (`/Zc:preprocessor`) for CUTLASS translation units.
                Invoke-Nvcc ($CommonFlags + @(
                    "--expt-relaxed-constexpr",
                    "-Xcompiler", "/Zc:__cplusplus",
                    "-Xcompiler", "/Zc:preprocessor",
                    "-DCOZY_MMA_SYNC",
                    "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                    "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                    "-I$CozyCsrc",
                    "-I$(Join-Path $CozyCsrc 'gemm')",
                    "-I$(Join-Path $CutlassDir 'include')",
                    "-I$(Join-Path $CutlassDir 'tools\util\include')",
                    "-c", $GemmSm80Src,
                    "-o", $ObjGemmSm80
                ))
                $Objs.Add($ObjGemmSm80)
            } else {
                $ShimFlags.Add("-DSTRASSEN_NO_MMA_SYNC_GEMM")
            }

            if (@("90", "100", "103", "120", "121") -contains $NormArch) {
                Write-Host "[strassen-kernels] note: skipping Linux-only CUTLASS TMA GEMMs (gemm_tma.cu / gemm_fp8.cu) on Windows MSVC (C2719)"
            }
        } else {
            Write-Warning "[strassen-kernels] CUTLASS_DIR not found; skipping gemm_sm80.cu (pass -CutlassDir <DIR> to enable int8.convrot GEMM)"
            $ShimFlags.Add("-DSTRASSEN_NO_MMA_SYNC_GEMM")
        }

        Write-Host "[strassen-kernels] compiling strassen_cozy_shim.cu ($($ShimFlags -join ' '))..."
        $ObjShim = Join-Path $BuildTmp "strassen_cozy_shim.obj"
        Invoke-Nvcc ($CommonFlags + $ShimFlags.ToArray() + @(
            "-I$CozyCsrc",
            "-c", (Join-Path $CsrcDir "strassen_cozy_shim.cu"),
            "-o", $ObjShim
        ))
        $Objs.Add($ObjShim)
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
