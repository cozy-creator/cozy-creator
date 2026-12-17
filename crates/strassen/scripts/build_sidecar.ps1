<#
.SYNOPSIS
Build a per-SM C-ABI sidecar DLL (`strassen_kernels_sm<arch>.dll`) on Windows x86_64
using NVIDIA `nvcc` and MSVC with zero Python, PyTorch, or Triton dependencies.

.DESCRIPTION
Compiles `strassen_elementwise.cu`, `strassen_cudnn.cu`, `strassen_conv_vae.cu`,
`strassen_vae_3d.cu`, `strassen_audio_f32.cu`, `strassen_nvfp4.cu`, and `strassen_moe.cu`
(plus optional `cozy-runtime/kernels/csrc/` `rms_rope`, `rotate`, `conv8`, `svdq`, `gemm_sm80`,
MSVC-safe `strassen_win_gemm_fp8.cu` for `sm_120`+, and `strassen_cozy_shim.cu` when
`-CozyRuntimeDir` / `COZY_RUNTIME_DIR` / `COZY_RUNTIME_KERNELS` is supplied) into a single
native Windows DLL exporting all `STRASSEN_EXPORT` C-ABI symbols.

Note: `strassen_win_gemm_fp8.cu` wraps CUTLASS TMA `Kernel::Params` in an 8-byte-aligned carrier
to eliminate MSVC C2719 on Windows `sm_120`+ (`STRASSEN_HAVE_FP8_GEMM`), while `gemm_tma.cu`
(Hopper/B200 INT8 TMA) remains Linux-only (`STRASSEN_HAVE_TMA_GEMM` unset on Windows).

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
    [string]$ComfyKitchenDir = $(if ($env:COMFY_KITCHEN_DIR) { $env:COMFY_KITCHEN_DIR } else { "" }),
    [string]$Sage3Dir = $(if ($env:SAGE3_DIR) { $env:SAGE3_DIR } else { "" }),
    [string]$Sage3GenDir = $(if ($env:SAGE3_GEN_DIR) { $env:SAGE3_GEN_DIR } else { "" }),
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

    $Nvfp4Src = Join-Path $CsrcDir "strassen_nvfp4.cu"
    if (Test-Path -LiteralPath $Nvfp4Src -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling strassen_nvfp4.cu for sm_$NormArch (plain block-scaled NVFP4 GEMM/GEMV)..."
        $ObjNvfp4 = Join-Path $BuildTmp "strassen_nvfp4.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $Nvfp4Src, "-o", $ObjNvfp4))
        $Objs.Add($ObjNvfp4)
    }

    $MoeSrc = Join-Path $CsrcDir "strassen_moe.cu"
    if (Test-Path -LiteralPath $MoeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling strassen_moe.cu for sm_$NormArch (GPU-native MoE Top-K, stable permute & Grouped GEMM)..."
        $ObjMoe = Join-Path $BuildTmp "strassen_moe.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $MoeSrc, "-o", $ObjMoe))
        $Objs.Add($ObjMoe)
    }

    $AttnDir = Join-Path $CsrcDir "attn"
    if (Test-Path -LiteralPath $AttnDir -PathType Container) {
        Write-Host "[strassen-kernels] compiling attn\{quant_prep,sol_route,sol_approx_merge_tc,attn_int8_sm80,attn_wgmma_sm90,attn_tcgen05_sm100}.cu for sm_$NormArch (Class-A/B/C quantized & Sol block-sparse attention, exact IEEE fp32)..."
        foreach ($AttnUnit in @("quant_prep", "sol_route", "sol_approx_merge_tc", "attn_int8_sm80")) {
            $AttnSrc = Join-Path $AttnDir "$AttnUnit.cu"
            $ObjAttn = Join-Path $BuildTmp "attn_$AttnUnit.obj"
            Invoke-Nvcc ($CommonFlags + @("-I$AttnDir", "-c", $AttnSrc, "-o", $ObjAttn))
            $Objs.Add($ObjAttn)
        }

        $ObjAttnSm90 = Join-Path $BuildTmp "attn_wgmma_sm90.obj"
        $Sm90Flags = if ($NormArch -eq "90") { $CommonAFlags } else { $CommonFlags }
        Invoke-Nvcc ($Sm90Flags + @("-I$AttnDir", "-c", (Join-Path $AttnDir "attn_wgmma_sm90.cu"), "-o", $ObjAttnSm90))
        $Objs.Add($ObjAttnSm90)

        $ObjAttnSm100 = Join-Path $BuildTmp "attn_tcgen05_sm100.obj"
        $Sm100Flags = if (@("100", "103") -contains $NormArch) { $CommonAFlags } else { $CommonFlags }
        Invoke-Nvcc ($Sm100Flags + @("-I$AttnDir", "-c", (Join-Path $AttnDir "attn_tcgen05_sm100.cu"), "-o", $ObjAttnSm100))
        $Objs.Add($ObjAttnSm100)
    }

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

        # attn4 targets Ampere/Ada INT4 QK^T attention (`sm_80`/`sm_86`/`sm_89`).
        # Requires explicit `-ComfyKitchenDir` / `COMFY_KITCHEN_DIR` providing `qk_int_sv_i8_cuda.cuh` and `quant_v_int8.cu`.
        $Attn4QuantSrc = Join-Path $CozyCsrc "attn4\quant.cu"
        $Attn4FwdSrc = Join-Path $CozyCsrc "attn4\fwd.cu"
        $KitchenCudaDir = if (-not [string]::IsNullOrWhiteSpace($ComfyKitchenDir)) { Join-Path $ComfyKitchenDir "comfy_kitchen\backends\cuda" } else { "" }
        $KitchenSageDir = if (-not [string]::IsNullOrWhiteSpace($KitchenCudaDir)) { Join-Path $KitchenCudaDir "sage_attention" } else { "" }
        $KitchenQuantVSrc = if (-not [string]::IsNullOrWhiteSpace($KitchenSageDir)) { Join-Path $KitchenSageDir "quant_v_int8.cu" } else { "" }
        $KitchenHeader = if (-not [string]::IsNullOrWhiteSpace($KitchenSageDir)) { Join-Path $KitchenSageDir "qk_int_sv_i8_cuda.cuh" } else { "" }
        if (@("80", "86", "89") -contains $NormArch -and -not [string]::IsNullOrWhiteSpace($ComfyKitchenDir) -and (Test-Path -LiteralPath $KitchenHeader -PathType Leaf) -and (Test-Path -LiteralPath $KitchenQuantVSrc -PathType Leaf) -and (Test-Path -LiteralPath $Attn4QuantSrc -PathType Leaf) -and (Test-Path -LiteralPath $Attn4FwdSrc -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime attn4\{quant,fwd}.cu + quant_v_int8.cu (INT4 QK^T attention) for sm_$NormArch..."
            $ObjAttn4Quant = Join-Path $BuildTmp "attn4_quant.obj"
            $ObjAttn4Fwd = Join-Path $BuildTmp "attn4_fwd.obj"
            $ObjAttn4QuantV = Join-Path $BuildTmp "attn4_quant_v_int8.obj"
            $Attn4Flags = @(
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xcompiler", "/Zc:__cplusplus",
                "-Xcompiler", "/Zc:preprocessor",
                "-I$CozyCsrc",
                "-I$(Join-Path $CozyCsrc 'attn4')",
                "-I$KitchenSageDir",
                "-I$KitchenCudaDir"
            )
            Invoke-Nvcc ($CommonFlags + $Attn4Flags + @("-c", $Attn4QuantSrc, "-o", $ObjAttn4Quant))
            Invoke-Nvcc ($CommonFlags + $Attn4Flags + @("-c", $Attn4FwdSrc, "-o", $ObjAttn4Fwd))
            Invoke-Nvcc ($CommonFlags + $Attn4Flags + @("-c", $KitchenQuantVSrc, "-o", $ObjAttn4QuantV))
            $Objs.Add($ObjAttn4Quant)
            $Objs.Add($ObjAttn4Fwd)
            $Objs.Add($ObjAttn4QuantV)
            $ShimFlags.Add("-DSTRASSEN_HAVE_ATTN4")
        }

        # sage3 targets Blackwell consumer/prosumer NVFP4 attention (`sm_120a`/`sm_121a`, per_block_mean forced false).
        # Requires explicit `SAGE3_DIR`, `CUTLASS_DIR`, and `SAGE3_GEN_DIR\quant_kernels.cuh` + C++20.
        $Sage3QuantSrc = Join-Path $CozyCsrc "sage3\quant.cu"
        $Sage3FwdSrc = Join-Path $CozyCsrc "sage3\fwd.cu"
        $Sage3GenHeader = if (-not [string]::IsNullOrWhiteSpace($Sage3GenDir)) { Join-Path $Sage3GenDir "quant_kernels.cuh" } else { "" }
        if (@("120", "121") -contains $NormArch -and -not [string]::IsNullOrWhiteSpace($Sage3Dir) -and (Test-Path -LiteralPath (Join-Path $Sage3Dir "blackwell") -PathType Container) -and -not [string]::IsNullOrWhiteSpace($CutlassDir) -and (Test-Path -LiteralPath (Join-Path $CutlassDir "include\cutlass\cutlass.h") -PathType Leaf) -and -not [string]::IsNullOrWhiteSpace($Sage3GenDir) -and (Test-Path -LiteralPath $Sage3GenHeader -PathType Leaf) -and (Test-Path -LiteralPath $Sage3QuantSrc -PathType Leaf) -and (Test-Path -LiteralPath $Sage3FwdSrc -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime sage3\{quant,fwd}.cu (Blackwell FP4 attention, C++20) for sm_${NormArch}a..."
            $ObjSage3Quant = Join-Path $BuildTmp "sage3_quant.obj"
            $ObjSage3Fwd = Join-Path $BuildTmp "sage3_fwd.obj"
            $Sage3Flags = @(
                "-gencode=arch=compute_${NormArch}a,code=sm_${NormArch}a",
                "-std=c++20",
                "-O3",
                "-Xcompiler", "/MD",
                "-Xcompiler", "/EHsc",
                "-Xcompiler", "/Zc:__cplusplus",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-D__CUDA_NO_HALF2_OPERATORS__",
                "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
                "-DNDEBUG",
                "-DQBLKSIZE=128",
                "-DKBLKSIZE=128",
                "-DCTA256",
                "-DDQINRMEM",
                "-DEXECMODE=0",
                "-D_USE_MATH_DEFINES",
                "-I$(Join-Path $CozyCsrc 'sage3\shim')",
                "-I$(Join-Path $CozyCsrc 'sage3')",
                "-I$CozyCsrc",
                "-I$(Join-Path $Sage3Dir 'blackwell')",
                "-I$(Join-Path $Sage3Dir 'quantization')",
                "-I$Sage3Dir",
                "-I$Sage3GenDir",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')"
            )
            Invoke-Nvcc ($Sage3Flags + @("-c", $Sage3QuantSrc, "-o", $ObjSage3Quant))
            Invoke-Nvcc ($Sage3Flags + @("-c", $Sage3FwdSrc, "-o", $ObjSage3Fwd))
            $Objs.Add($ObjSage3Quant)
            $Objs.Add($ObjSage3Fwd)
            $ShimFlags.Add("-DSTRASSEN_HAVE_SAGE3")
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

            $CozyFamilyDefine = switch ($NormArch) {
                "90"  { "COZY_WGMMA" }
                "100" { "COZY_TCGEN05" }
                "103" { "COZY_TCGEN05" }
                "120" { "COZY_MMA_SYNC" }
                "121" { "COZY_MMA_SYNC" }
                default { "" }
            }

            $WinFp8Src = Join-Path $CsrcDir "strassen_win_gemm_fp8.cu"
            if (-not [string]::IsNullOrWhiteSpace($CozyFamilyDefine) -and (Test-Path -LiteralPath $WinFp8Src -PathType Leaf)) {
                Write-Host "[strassen-kernels] compiling strassen_win_gemm_fp8.cu ($CozyFamilyDefine, MSVC C2719-safe TMA FP8 GEMM) for sm_${NormArch}a..."
                $ObjWinFp8 = Join-Path $BuildTmp "strassen_win_gemm_fp8.obj"
                Invoke-Nvcc ($CommonAFlags + @(
                    "--expt-relaxed-constexpr",
                    "-Xcompiler", "/Zc:__cplusplus",
                    "-Xcompiler", "/Zc:preprocessor",
                    "-D$CozyFamilyDefine",
                    "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                    "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                    "-I$CozyCsrc",
                    "-I$(Join-Path $CozyCsrc 'gemm')",
                    "-I$(Join-Path $CutlassDir 'include')",
                    "-I$(Join-Path $CutlassDir 'tools\util\include')",
                    "-c", $WinFp8Src,
                    "-o", $ObjWinFp8
                ))
                $Objs.Add($ObjWinFp8)
                $ShimFlags.Add("-DSTRASSEN_HAVE_FP8_GEMM")
                $ShimFlags.Add("-D$CozyFamilyDefine")
            }

            if (@("90", "100") -contains $NormArch) {
                Write-Host "[strassen-kernels] note: skipping Linux-only INT8 TMA GEMM (gemm_tma.cu) on Windows"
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

    $DumpbinCmd = Get-Command "dumpbin" -ErrorAction SilentlyContinue
    if ((Test-Path -LiteralPath $AttnDir -PathType Container) -and $DumpbinCmd) {
        $ExportLines = (& dumpbin /NOLOGO /EXPORTS $Out) -join "`n"
        foreach ($Sym in @(
            "strassen_attn_workspace_bytes",
            "strassen_attn_fwd",
            "strassen_attn_sol_workspace_bytes",
            "strassen_attn_int8_dense_bf16",
            "strassen_attn_sol_bf16",
            "strassen_sol_merge_prefix_keys_bf16",
            "strassen_sol_approx_merge_bf16",
            "strassen_attn_fp8_hadamard_quant_bf16"
        )) {
            if ($ExportLines -notmatch "\b$([regex]::Escape($Sym))\b") {
                throw "$Out is missing expected attention C-ABI export '$Sym'"
            }
        }
    }

    $Item = Get-Item -LiteralPath $Out
    Write-Host ("[strassen-kernels] built sidecar successfully: {0} ({1:N2} MiB)" -f $Item.FullName, ($Item.Length / 1MB))
}
finally {
    if (Test-Path -LiteralPath $BuildTmp) {
        Remove-Item -LiteralPath $BuildTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
