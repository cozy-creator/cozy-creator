<#
.SYNOPSIS
Build a per-SM C-ABI sidecar DLL (`strassen_kernels_sm<arch>.dll`) on Windows x86_64
using NVIDIA `nvcc` and MSVC with zero Python, PyTorch, or Triton dependencies.

.DESCRIPTION
Compiles `strassen_elementwise.cu`, `strassen_cudnn.cu`, `strassen_conv_vae.cu`,
`strassen_vae_3d.cu`, `strassen_audio_f32.cu`, `strassen_nvfp4.cu`, and `strassen_moe.cu`
(plus optional `cozy-runtime/kernels/csrc/` `rotate`, `conv8`, `svdq`, `gemm_sm80`,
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
    [string]$Arch = "89",
    [string]$Out = "",
    [string]$CozyRuntimeDir = "",
    [string]$CutlassDir = "",
    [string]$ComfyKitchenDir = "",
    [string]$Nvcc = "nvcc"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CsrcDir = (Resolve-Path (Join-Path $ScriptDir "..\csrc")).Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..\..")).Path

if ([string]::IsNullOrWhiteSpace($CozyRuntimeDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:COZY_RUNTIME_DIR)) {
        $CozyRuntimeDir = $env:COZY_RUNTIME_DIR
    } elseif (-not [string]::IsNullOrWhiteSpace($env:COZY_RUNTIME_KERNELS)) {
        $CozyRuntimeDir = $env:COZY_RUNTIME_KERNELS
    }
}
if ([string]::IsNullOrWhiteSpace($CutlassDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:CUTLASS_DIR)) {
        $CutlassDir = $env:CUTLASS_DIR
    } elseif (-not [string]::IsNullOrWhiteSpace($env:CUTLASS)) {
        $CutlassDir = $env:CUTLASS
    }
}
if ([string]::IsNullOrWhiteSpace($ComfyKitchenDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:COMFY_KITCHEN_DIR)) {
        $ComfyKitchenDir = $env:COMFY_KITCHEN_DIR
    } else {
        $DefaultKitchen = Join-Path $RepoRoot "third_party\comfy-kitchen"
        if (Test-Path -LiteralPath (Join-Path $DefaultKitchen "comfy_kitchen\backends\cuda\ops\na3d.cu") -PathType Leaf) {
            $ComfyKitchenDir = $DefaultKitchen
        }
    }
}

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
    $CommonCxx20Flags = @(
        "-arch=sm_$NormArch",
        "-std=c++20",
        "-O3",
        "-Xcompiler", "/MD",
        "-Xcompiler", "/EHsc",
        "-Xcompiler", "/Zc:__cplusplus"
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
        $ObjNvfp4 = Join-Path $BuildTmp "strassen_nvfp4.obj"
        if (@("100", "103", "120", "121") -contains $NormArch) {
            Write-Host "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${NormArch}a (hardware Blackwell block-scaled NVFP4 GEMM/GEMV)..."
            Invoke-Nvcc ($CommonAFlags + @("-c", $Nvfp4Src, "-o", $ObjNvfp4))
        } else {
            Write-Host "[strassen-kernels] compiling strassen_nvfp4.cu for sm_$NormArch (plain block-scaled NVFP4 GEMM/GEMV fallback)..."
            Invoke-Nvcc ($CommonFlags + @("-c", $Nvfp4Src, "-o", $ObjNvfp4))
        }
        $Objs.Add($ObjNvfp4)
    }

    $MoeSrc = Join-Path $CsrcDir "strassen_moe.cu"
    if (Test-Path -LiteralPath $MoeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling strassen_moe.cu for sm_$NormArch (GPU-native MoE Top-K, stable permute & Grouped GEMM)..."
        $ObjMoe = Join-Path $BuildTmp "strassen_moe.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $MoeSrc, "-o", $ObjMoe))
        $Objs.Add($ObjMoe)
    }

    $FusedBlocksSrc = Join-Path $CsrcDir "strassen_fused_blocks.cu"
    if (Test-Path -LiteralPath $FusedBlocksSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling strassen_fused_blocks.cu for sm_$NormArch (CUDA C++20 cr-369/cr-370 fused QKV+RoPE & Residual+RMSNorm+AdaLN, exact IEEE fp32)..."
        $ObjFusedBlocks = Join-Path $BuildTmp "strassen_fused_blocks.obj"
        Invoke-Nvcc ($CommonCxx20Flags + @("-c", $FusedBlocksSrc, "-o", $ObjFusedBlocks))
        $Objs.Add($ObjFusedBlocks)
    }

    $LoraBakeSrc = Join-Path $CsrcDir "strassen_lora_bake.cu"
    if (Test-Path -LiteralPath $LoraBakeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling strassen_lora_bake.cu for sm_$NormArch (CUDA C++20 Quantized-Lane LoRA/LoKr Baking, exact IEEE fp32)..."
        $ObjLoraBake = Join-Path $BuildTmp "strassen_lora_bake.obj"
        Invoke-Nvcc ($CommonCxx20Flags + @("-c", $LoraBakeSrc, "-o", $ObjLoraBake))
        $Objs.Add($ObjLoraBake)
    }

    $CozyCsrc = ""
    $CozyKernelsRoot = ""
    $CozyRepoRoot = ""
    if (-not [string]::IsNullOrWhiteSpace($CozyRuntimeDir)) {
        $CozyCsrc = Resolve-CozyCsrc -BasePath $CozyRuntimeDir
        if ([string]::IsNullOrWhiteSpace($CozyCsrc)) {
            throw "CozyRuntimeDir '$CozyRuntimeDir' does not contain kernels\csrc or gemm\ sources"
        }
        $CozyCsrc = (Resolve-Path -LiteralPath $CozyCsrc).Path
        $CozyKernelsRoot = Split-Path -Parent $CozyCsrc
        $CozyRepoRoot = Split-Path -Parent $CozyKernelsRoot
    }

    if ([string]::IsNullOrWhiteSpace($CutlassDir)) {
        $CutlassCandidates = @((Join-Path $RepoRoot "third_party\cutlass"))
        if (-not [string]::IsNullOrWhiteSpace($CozyKernelsRoot)) {
            $BuildRoot = Join-Path $CozyKernelsRoot "build"
            if (Test-Path -LiteralPath $BuildRoot -PathType Container) {
                $CutlassCandidates += Get-ChildItem -Path $BuildRoot -Directory -Filter "cutlass-*" | ForEach-Object { $_.FullName }
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($CozyRepoRoot)) {
            $CutlassCandidates += Join-Path $CozyRepoRoot "third_party\cutlass"
        }
        foreach ($Candidate in $CutlassCandidates) {
            if (Test-Path -LiteralPath (Join-Path $Candidate "include\cutlass\cutlass.h") -PathType Leaf) {
                $CutlassDir = $Candidate
                break
            }
        }
    }
    $HaveCutlass = (-not [string]::IsNullOrWhiteSpace($CutlassDir)) -and (Test-Path -LiteralPath (Join-Path $CutlassDir "include\cutlass\cutlass.h") -PathType Leaf)
    $HaveStrassenCutlassEvtSm120 = $false
    $CutlassEvtSm120Src = Join-Path $CsrcDir "strassen_cutlass_evt_sm120.cu"
    if (($NormArch -eq "120" -or $NormArch -eq "121") -and $HaveCutlass -and (Test-Path -LiteralPath $CutlassEvtSm120Src -PathType Leaf)) {
        Write-Host "[strassen-kernels] compiling strassen_cutlass_evt_sm120.cu (CUTLASS 4.x sm_${NormArch}a FP8 GEMM + Fused Residual/Gate EVT, CUTLASS=$CutlassDir)..."
        $ObjCutlassEvt = Join-Path $BuildTmp "strassen_cutlass_evt_sm120.obj"
        Invoke-Nvcc ($CommonAFlags + @(
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/Zc:__cplusplus",
            "-Xcompiler", "/Zc:preprocessor",
            "-DCUTLASS_ENABLE_GDC_FOR_SM90",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100",
            "-I$(Join-Path $CutlassDir 'include')",
            "-I$(Join-Path $CutlassDir 'tools\util\include')",
            "-c", $CutlassEvtSm120Src,
            "-o", $ObjCutlassEvt
        ))
        $Objs.Add($ObjCutlassEvt)
        $HaveStrassenCutlassEvtSm120 = $true
    }

    $Nvfp4Sm100Src = Join-Path $CsrcDir "strassen_nvfp4_sm100.cu"
    if (Test-Path -LiteralPath $Nvfp4Sm100Src -PathType Leaf) {
        $ObjNvfp4Sm100 = Join-Path $BuildTmp "strassen_nvfp4_sm100.obj"
        if ((@("100", "103") -contains $NormArch) -and $HaveCutlass) {
            Write-Host "[strassen-kernels] compiling strassen_nvfp4_sm100.cu for sm_${NormArch}a (CUTLASS v4.9.0 tcgen05 NVFP4 GEMM, CUTLASS=$CutlassDir)..."
            Invoke-Nvcc ($CommonAFlags + @(
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-Xcompiler", "/Zc:preprocessor",
                "-DSTRASSEN_NVFP4_SM100_ENABLE",
                "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')",
                "-c", $Nvfp4Sm100Src,
                "-o", $ObjNvfp4Sm100
            ))
        } else {
            Write-Host "[strassen-kernels] compiling strassen_nvfp4_sm100.cu for sm_$NormArch (cudaErrorNotSupported stub)..."
            Invoke-Nvcc ($CommonFlags + @(
                "-DSTRASSEN_NVFP4_SM100_STUB",
                "-c", $Nvfp4Sm100Src,
                "-o", $ObjNvfp4Sm100
            ))
        }
        $Objs.Add($ObjNvfp4Sm100)
    }

    $KitchenCudaDir = if (-not [string]::IsNullOrWhiteSpace($ComfyKitchenDir)) { Join-Path $ComfyKitchenDir "comfy_kitchen\backends\cuda" } else { "" }
    $HaveComfyKitchenNa3d = $false
    $HaveComfyKitchenSageSol = $false
    $HaveComfyKitchenAdaln = $false
    $HaveComfyKitchenGroupNormPad3d = $false
    $HaveComfyKitchenCutlassConv3d = $false
    $HaveComfyKitchenCutlassInt8 = $false
    $HaveQuantVInt8 = $false
    if (-not [string]::IsNullOrWhiteSpace($KitchenCudaDir) -and (Test-Path -LiteralPath $KitchenCudaDir -PathType Container)) {
        if (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "ops\na3d.cu") -PathType Leaf) {
            $HaveComfyKitchenNa3d = $true
        }
        if ($NormArch -ne "103" `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "sage_attention\sol_attn.cu") -PathType Leaf) `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "sage_attention\sol_attn_exact.cu") -PathType Leaf) `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "sage_attention\sage_attn_launcher.cu") -PathType Leaf) `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "sage_attention\quant_qk_int8.cu") -PathType Leaf) `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "sage_attention\quant_v_int8.cu") -PathType Leaf)) {
            $HaveComfyKitchenSageSol = $true
        }
        if (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "ops\adaln.cu") -PathType Leaf) {
            $HaveComfyKitchenAdaln = $true
        }
        if ((Test-Path -LiteralPath (Join-Path $KitchenCudaDir "ops\group_norm_pad3d.cu") -PathType Leaf) `
            -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "group_norm_config.h") -PathType Leaf)) {
            $HaveComfyKitchenGroupNormPad3d = $true
        }
        if ($HaveCutlass -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "ops\cutlass_conv3d_fp16.cu") -PathType Leaf)) {
            $HaveComfyKitchenCutlassConv3d = $true
        }
        if ($NormArch -ne "103" -and $HaveCutlass -and (Test-Path -LiteralPath (Join-Path $KitchenCudaDir "ops\cutlass_gemm_int8.cu") -PathType Leaf)) {
            $HaveComfyKitchenCutlassInt8 = $true
        }
    }

    $AttnDir = Join-Path $CsrcDir "attn"
    if (Test-Path -LiteralPath $AttnDir -PathType Container) {
        Write-Host "[strassen-kernels] compiling attn\{quant_prep,sol_route,sol_approx_merge_tc,attn_int8_sm80,attn_wgmma_sm90,attn_tcgen05_sm100}.cu for sm_$NormArch (Class-A/B/C quantized & Sol block-sparse attention, exact IEEE fp32)..."
        foreach ($AttnUnit in @("quant_prep", "sol_route", "sol_approx_merge_tc", "attn_int8_sm80")) {
            $AttnSrc = Join-Path $AttnDir "$AttnUnit.cu"
            $ObjAttn = Join-Path $BuildTmp "attn_$AttnUnit.obj"
            $AttnUnitExtra = @()
            if ($AttnUnit -eq "attn_int8_sm80" -and $HaveComfyKitchenSageSol) {
                $AttnUnitExtra = @("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
            }
            Invoke-Nvcc ($CommonFlags + $AttnUnitExtra + @("-I$AttnDir", "-c", $AttnSrc, "-o", $ObjAttn))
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

        $Fp16SdpaSrc = Join-Path $AttnDir "flash_sdpa_fp16acc.cu"
        if (Test-Path -LiteralPath $Fp16SdpaSrc -PathType Leaf) {
            Write-Host "[strassen-kernels] compiling attn\flash_sdpa_fp16acc.cu for sm_$NormArch (CUDA C++20 consumer GeForce FP16-accum Flash SDPA, exact IEEE fp32)..."
            $ObjFp16Sdpa = Join-Path $BuildTmp "attn_flash_sdpa_fp16acc.obj"
            Invoke-Nvcc ($CommonCxx20Flags + @("-I$AttnDir", "-c", $Fp16SdpaSrc, "-o", $ObjFp16Sdpa))
            $Objs.Add($ObjFp16Sdpa)
        }
    }

    # Compile pure-CUDA upstream `Comfy-Org/comfy-kitchen` kernels (zero Python, zero PyTorch):
    # - `ops\na3d.cu` (fused 3D neighborhood & RelayVSR window/local GQA attention, all SMs)
    # - `sage_attention\{sol_attn*,quant_qk_int8,quant_v_int8,sage_attn_launcher}.cu` (INT8 dense & Sol, non-sm103)
    # - `ops\adaln.cu` (fused LayerNorm/RMSNorm AdaLN, all SMs)
    # - `ops\group_norm_pad3d.cu` (fused 3D GroupNorm + SiLU + causal pad3d, all SMs)
    # - `ops\cutlass_conv3d_fp16.cu` (CUTLASS FP16 NDHWC Conv3d + bias/residual, all SMs when CUTLASS available)
    # - `ops\cutlass_gemm_int8.cu` (CUTLASS SM80+ INT8 EVT GEMM #351, non-sm103 when CUTLASS available)
    if ($HaveComfyKitchenNa3d -or $HaveComfyKitchenSageSol -or $HaveComfyKitchenAdaln -or $HaveComfyKitchenGroupNormPad3d -or $HaveComfyKitchenCutlassConv3d -or $HaveComfyKitchenCutlassInt8) {
        $KitchenSageDir = Join-Path $KitchenCudaDir "sage_attention"
        $KitchenOpsDir = Join-Path $KitchenCudaDir "ops"
        $KitchenNvccFlags = @(
            "-DNDEBUG",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "-Xcompiler", "/Zc:__cplusplus",
            "-Xcompiler", "/Zc:preprocessor",
            "--diag-suppress=177",
            "-I$KitchenCudaDir",
            "-I$KitchenOpsDir",
            "-I$KitchenSageDir"
        )
        $KitchenShimFlags = New-Object System.Collections.Generic.List[string]

        if ($HaveComfyKitchenNa3d) {
            Write-Host "[strassen-kernels] compiling comfy-kitchen ops\na3d.cu (RelayVSR window_attention + na3d) for sm_$NormArch..."
            $ObjNa3d = Join-Path $BuildTmp "comfy_kitchen_na3d.obj"
            Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "na3d.cu"), "-o", $ObjNa3d))
            $Objs.Add($ObjNa3d)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_NA3D")
        }

        if ($HaveComfyKitchenSageSol) {
            Write-Host "[strassen-kernels] compiling comfy-kitchen sage_attention\{sol_attn*,quant_qk_int8,quant_v_int8,sage_attn_launcher}.cu for sm_$NormArch..."
            foreach ($CkUnit in @(
                "sol_attn",
                "sol_attn_preprocess",
                "sol_attn_producer",
                "sol_attn_vtranspose",
                "sol_attn_route",
                "sol_attn_exact",
                "sol_attn_token",
                "quant_qk_int8",
                "quant_v_int8",
                "sage_attn_launcher"
            )) {
                $ObjCk = Join-Path $BuildTmp "comfy_kitchen_$CkUnit.obj"
                Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenSageDir "$CkUnit.cu"), "-o", $ObjCk))
                $Objs.Add($ObjCk)
            }
            $HaveQuantVInt8 = $true
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
        }

        if ($HaveComfyKitchenAdaln) {
            Write-Host "[strassen-kernels] compiling comfy-kitchen ops\adaln.cu (fused LayerNorm/RMSNorm AdaLN) for sm_$NormArch..."
            $ObjAdaln = Join-Path $BuildTmp "comfy_kitchen_adaln.obj"
            Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "adaln.cu"), "-o", $ObjAdaln))
            $Objs.Add($ObjAdaln)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_ADALN")
        }

        if ($HaveComfyKitchenGroupNormPad3d) {
            Write-Host "[strassen-kernels] compiling comfy-kitchen ops\group_norm_pad3d.cu (3D GroupNorm + SiLU + causal pad) for sm_$NormArch..."
            $ObjGn3d = Join-Path $BuildTmp "comfy_kitchen_group_norm_pad3d.obj"
            Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "group_norm_pad3d.cu"), "-o", $ObjGn3d))
            $Objs.Add($ObjGn3d)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
        }

        if ($HaveComfyKitchenCutlassConv3d -or $HaveComfyKitchenCutlassInt8) {
            $KitchenCutlassFlags = @(
                "-DCOMFY_HAVE_CUTLASS",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')"
            )
            if ($HaveComfyKitchenCutlassConv3d) {
                Write-Host "[strassen-kernels] compiling comfy-kitchen ops\cutlass_conv3d_fp16.cu (CUTLASS FP16 NDHWC Conv3d, CUTLASS=$CutlassDir) for sm_$NormArch..."
                $ObjCkConv3d = Join-Path $BuildTmp "comfy_kitchen_cutlass_conv3d_fp16.obj"
                Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + $KitchenCutlassFlags + @("-c", (Join-Path $KitchenOpsDir "cutlass_conv3d_fp16.cu"), "-o", $ObjCkConv3d))
                $Objs.Add($ObjCkConv3d)
                $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
            }
            if ($HaveComfyKitchenCutlassInt8) {
                Write-Host "[strassen-kernels] compiling comfy-kitchen ops\cutlass_gemm_int8.cu (CUTLASS SM80+ INT8 EVT GEMM #351, CUTLASS=$CutlassDir) for sm_$NormArch..."
                $ObjCkInt8 = Join-Path $BuildTmp "comfy_kitchen_cutlass_gemm_int8.obj"
                Invoke-Nvcc ($CommonFlags + $KitchenNvccFlags + $KitchenCutlassFlags + @("-c", (Join-Path $KitchenOpsDir "cutlass_gemm_int8.cu"), "-o", $ObjCkInt8))
                $Objs.Add($ObjCkInt8)
                $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8")
            }
        }

        $CkShimSrc = Join-Path $CsrcDir "strassen_comfy_kitchen_shim.cu"
        if (Test-Path -LiteralPath $CkShimSrc -PathType Leaf) {
            Write-Host "[strassen-kernels] compiling strassen_comfy_kitchen_shim.cu ($($KitchenShimFlags -join ' '))..."
            $ObjCkShim = Join-Path $BuildTmp "strassen_comfy_kitchen_shim.obj"
            Invoke-Nvcc ($CommonFlags + $KitchenShimFlags.ToArray() + @("-I$KitchenCudaDir", "-c", $CkShimSrc, "-o", $ObjCkShim))
            $Objs.Add($ObjCkShim)
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($CozyCsrc)) {
        $ShimFlags = New-Object System.Collections.Generic.List[string]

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
        $KitchenSageDir = if (-not [string]::IsNullOrWhiteSpace($KitchenCudaDir)) { Join-Path $KitchenCudaDir "sage_attention" } else { "" }
        $KitchenQuantVSrc = if (-not [string]::IsNullOrWhiteSpace($KitchenSageDir)) { Join-Path $KitchenSageDir "quant_v_int8.cu" } else { "" }
        $KitchenHeader = if (-not [string]::IsNullOrWhiteSpace($KitchenSageDir)) { Join-Path $KitchenSageDir "qk_int_sv_i8_cuda.cuh" } else { "" }
        if (@("80", "86", "89") -contains $NormArch -and -not [string]::IsNullOrWhiteSpace($ComfyKitchenDir) -and (Test-Path -LiteralPath $KitchenHeader -PathType Leaf) -and (Test-Path -LiteralPath $KitchenQuantVSrc -PathType Leaf) -and (Test-Path -LiteralPath $Attn4QuantSrc -PathType Leaf) -and (Test-Path -LiteralPath $Attn4FwdSrc -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling cozy-runtime attn4\{quant,fwd}.cu (INT4 QK^T attention) for sm_$NormArch..."
            $ObjAttn4Quant = Join-Path $BuildTmp "attn4_quant.obj"
            $ObjAttn4Fwd = Join-Path $BuildTmp "attn4_fwd.obj"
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
            $Objs.Add($ObjAttn4Quant)
            $Objs.Add($ObjAttn4Fwd)
            if (-not $HaveQuantVInt8) {
                $ObjAttn4QuantV = Join-Path $BuildTmp "attn4_quant_v_int8.obj"
                Invoke-Nvcc ($CommonFlags + $Attn4Flags + @("-c", $KitchenQuantVSrc, "-o", $ObjAttn4QuantV))
                $Objs.Add($ObjAttn4QuantV)
                $HaveQuantVInt8 = $true
            }
            $ShimFlags.Add("-DSTRASSEN_HAVE_ATTN4")
        }

        if ($HaveCutlass) {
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
        $ExpectedSyms = New-Object System.Collections.Generic.List[string]
        foreach ($Sym in @(
            "strassen_attn_workspace_bytes",
            "strassen_attn_fwd",
            "strassen_attn_sol_workspace_bytes",
            "strassen_attn_int8_dense_bf16",
            "strassen_attn_sol_bf16",
            "strassen_flash_sdpa_bf16_fp16acc"
        )) {
            $ExpectedSyms.Add($Sym)
        }
        if ($HaveComfyKitchenNa3d) {
            $ExpectedSyms.Add("strassen_window_attention_na3d")
            $ExpectedSyms.Add("strassen_na3d")
        }
        if ($HaveComfyKitchenSageSol) {
            $ExpectedSyms.Add("strassen_comfy_kitchen_sol_workspace_bytes")
            $ExpectedSyms.Add("strassen_comfy_kitchen_sol_bf16")
            $ExpectedSyms.Add("strassen_comfy_kitchen_sage_workspace_bytes")
            $ExpectedSyms.Add("strassen_comfy_kitchen_sage_int8_bf16")
        }
        if ($HaveComfyKitchenAdaln) {
            $ExpectedSyms.Add("strassen_ck_adaln_bf16")
            $ExpectedSyms.Add("strassen_ck_rms_adaln_bf16")
        }
        if ($HaveComfyKitchenGroupNormPad3d) {
            $ExpectedSyms.Add("strassen_ck_group_norm_pad3d_workspace_bytes")
            $ExpectedSyms.Add("strassen_ck_group_norm_stats3d")
            $ExpectedSyms.Add("strassen_ck_group_norm_pad3d")
        }
        if ($HaveComfyKitchenCutlassConv3d) {
            $ExpectedSyms.Add("strassen_ck_cutlass_conv3d_fp16")
        }
        if ($HaveComfyKitchenCutlassInt8) {
            $ExpectedSyms.Add("strassen_ck_int8_gemm")
        }
        if (Test-Path -LiteralPath $MoeSrc -PathType Leaf) {
            $ExpectedSyms.Add("strassen_moe_route_topk_f32")
            $ExpectedSyms.Add("strassen_moe_permute_indices_i32")
            $ExpectedSyms.Add("strassen_moe_grouped_gemm_bf16")
            $ExpectedSyms.Add("strassen_moe_grouped_gemm_swiglu_bf16")
        }
        if ($HaveStrassenCutlassEvtSm120) {
            $ExpectedSyms.Add("strassen_cutlass_fp8_gemm_evt_workspace_bytes")
            $ExpectedSyms.Add("strassen_cutlass_fp8_gemm_evt_res_gate_sm120")
        }
        foreach ($Sym in $ExpectedSyms) {
            if ($ExportLines -notmatch "\b$([regex]::Escape($Sym))\b") {
                throw "$Out is missing expected attention C-ABI export '$Sym'"
            }
        }
    }

    if ((Test-Path -LiteralPath $FusedBlocksSrc -PathType Leaf) -and $DumpbinCmd) {
        $ExportLines = (& dumpbin /NOLOGO /EXPORTS $Out) -join "`n"
        foreach ($Sym in @(
            "strassen_fused_blocks_workspace_bytes",
            "strassen_fused_qkv_norm_rope_bf16",
            "strassen_fused_qkv_norm_rope_quant_int8",
            "strassen_fused_residual_rmsnorm_adaln_bf16",
            "strassen_fused_residual_rmsnorm_adaln_fp8"
        )) {
            if ($ExportLines -notmatch "\b$([regex]::Escape($Sym))\b") {
                throw "$Out is missing expected fused-blocks C-ABI export '$Sym'"
            }
        }
    }

    if ((Test-Path -LiteralPath $Nvfp4Sm100Src -PathType Leaf) -and $DumpbinCmd) {
        $ExportLines = (& dumpbin /NOLOGO /EXPORTS $Out) -join "`n"
        foreach ($Sym in @(
            "strassen_nvfp4_sm100_available",
            "strassen_nvfp4_sm100_workspace_bytes",
            "strassen_nvfp4_sm100_swizzled_scale_bytes",
            "strassen_nvfp4_sm100_swizzle_scales",
            "strassen_nvfp4_sm100_gemm"
        )) {
            if ($ExportLines -notmatch "\b$([regex]::Escape($Sym))\b") {
                throw "$Out is missing expected SM100 NVFP4 C-ABI export '$Sym'"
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
