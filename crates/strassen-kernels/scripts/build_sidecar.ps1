<#
.SYNOPSIS
Build a per-SM C-ABI sidecar DLL (`strassen_kernels_sm<arch>.dll`) on Windows x86_64
from `crates/strassen-kernels/csrc/{shims,adapted,custom}/` using NVIDIA `nvcc` and MSVC
with zero Python, PyTorch, or Triton dependencies (`xs-257`).

.DESCRIPTION
Compiles the 16 exact IEEE-754 custom op units, cuDNN 9 shim, quantized/block-sparse attention,
NVFP4, MoE, LoRA bake, fused blocks, quantized activations, Conv8, W4A8, SVDQuant, and adapted
CUTLASS GEMMs (`gemm_int8_mma.cu` + MSVC C2719-safe `gemm_fp8_tma_windows.cu`) into a single native
Windows DLL exporting all `STRASSEN_EXPORT` C-ABI symbols.

.EXAMPLE
.\crates\strassen-kernels\scripts\build_sidecar.ps1 -Arch sm89

.EXAMPLE
.\crates\strassen-kernels\scripts\build_sidecar.ps1 -Arch sm120 -Out C:\cozy\strassen_kernels_sm120.dll
#>

[CmdletBinding()]
param(
    [string]$Arch = "89",
    [string]$Out = "",
    [string]$CutlassDir = "",
    [string]$ComfyKitchenDir = "",
    [string]$Nvcc = "nvcc",
    [switch]$CheckSpills,
    [string]$SpillAllowlist = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CsrcDir = (Resolve-Path (Join-Path $ScriptDir "..\csrc")).Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..\..")).Path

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
if (-not $CheckSpills -and $env:STRASSEN_CHECK_SPILLS -eq "1") {
    $CheckSpills = $true
}
if ([string]::IsNullOrWhiteSpace($SpillAllowlist) -and -not [string]::IsNullOrWhiteSpace($env:STRASSEN_SPILL_ALLOWLIST)) {
    $SpillAllowlist = $env:STRASSEN_SPILL_ALLOWLIST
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

# Zero-Python / zero-PyTorch header check across all crate-owned CUDA sources (xs-257).
$ForbiddenIncludePattern = '^\s*#\s*include\s*[<"](ATen/|c10/|torch/|Python\.h|nanobind/)'
foreach ($TierDir in @("include", "shims", "adapted", "custom")) {
    $TierPath = Join-Path $CsrcDir $TierDir
    if (Test-Path -LiteralPath $TierPath -PathType Container) {
        $Hits = Get-ChildItem -Path $TierPath -Recurse -File | Select-String -Pattern $ForbiddenIncludePattern
        if ($Hits) {
            throw "Forbidden Python/PyTorch/nanobind header include found in ${TierPath}: $($Hits[0])"
        }
    }
}

$OutDir = Split-Path -Parent $Out
if (-not [string]::IsNullOrWhiteSpace($OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

$BuildTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("strassen-kernels-sm$NormArch-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null
$PtxasLog = Join-Path $BuildTmp "ptxas.log"
Set-Content -LiteralPath $PtxasLog -Value "" -NoNewline

function Invoke-Nvcc {
    param([string[]]$Arguments)
    if ($CheckSpills) {
        $Output = & $Nvcc @Arguments 2>&1
        $Code = $LASTEXITCODE
        foreach ($Line in $Output) {
            $Text = "$Line"
            Write-Host $Text
            Add-Content -LiteralPath $PtxasLog -Value $Text
        }
        if ($Code -ne 0) {
            throw "nvcc failed with exit code $Code (args: $($Arguments -join ' '))"
        }
    } else {
        & $Nvcc @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "nvcc failed with exit code $LASTEXITCODE (args: $($Arguments -join ' '))"
        }
    }
}

function Assert-ZeroSpills {
    param([string]$LogPath, [string]$AllowlistPath)
    $AllowPatterns = New-Object System.Collections.Generic.List[string]
    $DefaultAllow = Join-Path $RepoRoot "scripts\ci\kernel-spill-allowlist.txt"
    $EffectiveAllow = if (-not [string]::IsNullOrWhiteSpace($AllowlistPath)) { $AllowlistPath } elseif (Test-Path -LiteralPath $DefaultAllow -PathType Leaf) { $DefaultAllow } else { "" }
    if (-not [string]::IsNullOrWhiteSpace($EffectiveAllow) -and (Test-Path -LiteralPath $EffectiveAllow -PathType Leaf)) {
        foreach ($Raw in Get-Content -LiteralPath $EffectiveAllow) {
            $Trimmed = $Raw.Trim()
            if ($Trimmed.Length -gt 0 -and -not $Trimmed.StartsWith("#")) {
                $AllowPatterns.Add($Trimmed)
            }
        }
    }
    $CurrentFn = ""
    $PropFn = ""
    $SpillFails = New-Object System.Collections.Generic.List[string]
    foreach ($Line in Get-Content -LiteralPath $LogPath) {
        if ($Line -match "Compiling entry function '([^']+)'") {
            $CurrentFn = $Matches[1]
            $PropFn = ""
        } elseif ($Line -match "Function properties for\s+(\S+)") {
            $PropFn = $Matches[1]
        } elseif ($PropFn.Length -gt 0 -and $Line -match "(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads") {
            $Stores = [int]$Matches[1]
            $Loads = [int]$Matches[2]
            if ($Stores -gt 0 -or $Loads -gt 0) {
                $Allowed = $false
                foreach ($Pat in $AllowPatterns) {
                    if ($PropFn -match $Pat -or $CurrentFn -match $Pat) {
                        $Allowed = $true
                        break
                    }
                }
                if (-not $Allowed) {
                    $SpillFails.Add("$PropFn (stores=$Stores, loads=$Loads)")
                }
            }
            $PropFn = ""
        }
    }
    if ($SpillFails.Count -gt 0) {
        throw "ptxas zero-spill gate FAILED: $($SpillFails -join '; ')"
    }
}

try {
    $IncludeDir = Join-Path $CsrcDir "include"
    $CustomDir = Join-Path $CsrcDir "custom"
    $AdaptedDir = Join-Path $CsrcDir "adapted"
    $ShimsDir = Join-Path $CsrcDir "shims"
    $IncludeFlags = @("-I$IncludeDir", "-I$CustomDir", "-I$AdaptedDir")

    $CommonFlags = @(
        "-arch=sm_$NormArch",
        "-std=c++20",
        "-O3",
        "-Xcompiler", "/MD",
        "-Xcompiler", "/EHsc",
        "-Xcompiler", "/Zc:__cplusplus"
    ) + $IncludeFlags
    $CommonCxx17Flags = @(
        "-arch=sm_$NormArch",
        "-std=c++17",
        "-O3",
        "-Xcompiler", "/MD",
        "-Xcompiler", "/EHsc"
    ) + $IncludeFlags
    $CommonAFlags = @(
        "-gencode=arch=compute_${NormArch}a,code=sm_${NormArch}a",
        "-std=c++17",
        "-O3",
        "-Xcompiler", "/MD",
        "-Xcompiler", "/EHsc"
    ) + $IncludeFlags

    if ($CheckSpills) {
        $CommonFlags += "--ptxas-options=-v"
        $CommonCxx17Flags += "--ptxas-options=-v"
        $CommonAFlags += "--ptxas-options=-v"
    }

    $Objs = New-Object System.Collections.Generic.List[string]
    $TableDefines = New-Object System.Collections.Generic.List[string]

    Write-Host "[strassen-kernels] compiling 16 custom IEEE-754 op units for sm_$NormArch..."
    foreach ($OpUnit in @(
        "norm", "adaln", "rope", "residual", "activation", "sampling",
        "flash_attention", "window_attention",
        "conv1d", "conv2d", "conv3d", "resample", "elementwise", "layout", "flux2_vae", "dat2"
    )) {
        $ObjOp = Join-Path $BuildTmp "custom_$OpUnit.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", (Join-Path $CustomDir "$OpUnit.cu"), "-o", $ObjOp))
        $Objs.Add($ObjOp)
    }

    $CudnnSrc = Join-Path $ShimsDir "cudnn.cu"
    if (Test-Path -LiteralPath $CudnnSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling shims\cudnn.cu (runtime LoadLibraryA cudnn64_9.dll SDPA + Conv2d/3d)..."
        $ObjCudnn = Join-Path $BuildTmp "shims_cudnn.obj"
        Invoke-Nvcc ($CommonCxx17Flags + @("-c", $CudnnSrc, "-o", $ObjCudnn))
        $Objs.Add($ObjCudnn)
    }

    $Nvfp4Src = Join-Path $CustomDir "gemm_nvfp4.cu"
    if (Test-Path -LiteralPath $Nvfp4Src -PathType Leaf) {
        $ObjNvfp4 = Join-Path $BuildTmp "custom_nvfp4.obj"
        if (@("100", "103", "120", "121") -contains $NormArch) {
            Write-Host "[strassen-kernels] compiling custom\gemm_nvfp4.cu for sm_${NormArch}a..."
            Invoke-Nvcc ($CommonAFlags + @("-c", $Nvfp4Src, "-o", $ObjNvfp4))
        } else {
            Write-Host "[strassen-kernels] compiling custom\gemm_nvfp4.cu for sm_$NormArch..."
            Invoke-Nvcc ($CommonCxx17Flags + @("-c", $Nvfp4Src, "-o", $ObjNvfp4))
        }
        $Objs.Add($ObjNvfp4)
    }

    $MoeSrc = Join-Path $CustomDir "moe.cu"
    if (Test-Path -LiteralPath $MoeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling custom\moe.cu for sm_$NormArch..."
        $ObjMoe = Join-Path $BuildTmp "custom_moe.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $MoeSrc, "-o", $ObjMoe))
        $Objs.Add($ObjMoe)
    }

    $QkvNormRopeSrc = Join-Path $CustomDir "qkv_norm_rope_quantize.cu"
    if (Test-Path -LiteralPath $QkvNormRopeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling custom\qkv_norm_rope_quantize.cu for sm_$NormArch..."
        $ObjQkvNormRope = Join-Path $BuildTmp "custom_qkv_norm_rope_quantize.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $QkvNormRopeSrc, "-o", $ObjQkvNormRope))
        $Objs.Add($ObjQkvNormRope)
    }

    $ResRmsAdalnSrc = Join-Path $CustomDir "residual_rms_norm_adaln_quantize.cu"
    if (Test-Path -LiteralPath $ResRmsAdalnSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling custom\residual_rms_norm_adaln_quantize.cu for sm_$NormArch..."
        $ObjResRmsAdaln = Join-Path $BuildTmp "custom_residual_rms_norm_adaln_quantize.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $ResRmsAdalnSrc, "-o", $ObjResRmsAdaln))
        $Objs.Add($ObjResRmsAdaln)
    }

    $LoraBakeSrc = Join-Path $CustomDir "lora_bake.cu"
    if (Test-Path -LiteralPath $LoraBakeSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling custom\lora_bake.cu for sm_$NormArch..."
        $ObjLoraBake = Join-Path $BuildTmp "custom_lora_bake.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $LoraBakeSrc, "-o", $ObjLoraBake))
        $Objs.Add($ObjLoraBake)
    }

    if ([string]::IsNullOrWhiteSpace($CutlassDir)) {
        $DefaultCutlass = Join-Path $RepoRoot "third_party\cutlass"
        if (Test-Path -LiteralPath (Join-Path $DefaultCutlass "include\cutlass\cutlass.h") -PathType Leaf) {
            $CutlassDir = $DefaultCutlass
        }
    }
    $HaveCutlass = (-not [string]::IsNullOrWhiteSpace($CutlassDir)) -and (Test-Path -LiteralPath (Join-Path $CutlassDir "include\cutlass\cutlass.h") -PathType Leaf)

    $HaveStrassenCutlassEvtSm120 = $false
    $CutlassEvtSm120Src = Join-Path $CustomDir "gemm_fp8_gated_residual_tma.cu"
    if (($NormArch -eq "120" -or $NormArch -eq "121") -and $HaveCutlass -and (Test-Path -LiteralPath $CutlassEvtSm120Src -PathType Leaf)) {
        Write-Host "[strassen-kernels] compiling custom\gemm_fp8_gated_residual_tma.cu (CUTLASS 4.x sm_${NormArch}a FP8 GEMM + EVT)..."
        $ObjCutlassEvt = Join-Path $BuildTmp "custom_cutlass_evt_sm120.obj"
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
        $TableDefines.Add("-DHAVE_GEMM_FP8_GATED_RESIDUAL_TMA")
    }

    $Nvfp4Sm100Src = Join-Path $CustomDir "gemm_nvfp4_tcgen05.cu"
    if (Test-Path -LiteralPath $Nvfp4Sm100Src -PathType Leaf) {
        $ObjNvfp4Sm100 = Join-Path $BuildTmp "custom_nvfp4_sm100.obj"
        if ((@("100", "103") -contains $NormArch) -and $HaveCutlass) {
            Write-Host "[strassen-kernels] compiling custom\gemm_nvfp4_tcgen05.cu for sm_${NormArch}a..."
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
            Write-Host "[strassen-kernels] compiling custom\gemm_nvfp4_tcgen05.cu for sm_$NormArch (stub)..."
            Invoke-Nvcc ($CommonCxx17Flags + @(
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

    Write-Host "[strassen-kernels] compiling quantized & block-sparse attention units for sm_$NormArch..."
    foreach ($AttnUnit in @("attention_quantize", "block_sparse_select", "block_sparse_merge", "attention_int8_mma")) {
        $AttnSrc = Join-Path $CustomDir "$AttnUnit.cu"
        $ObjAttn = Join-Path $BuildTmp "attn_$AttnUnit.obj"
        $AttnUnitExtra = @()
        if ($AttnUnit -eq "attention_int8_mma" -and $HaveComfyKitchenSageSol) {
            $AttnUnitExtra = @("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
        }
        Invoke-Nvcc ($CommonCxx17Flags + $AttnUnitExtra + @("-c", $AttnSrc, "-o", $ObjAttn))
        $Objs.Add($ObjAttn)
    }

    $ObjAttnSm90 = Join-Path $BuildTmp "attn_wgmma_sm90.obj"
    $Sm90Flags = if ($NormArch -eq "90") { $CommonAFlags } else { $CommonCxx17Flags }
    Invoke-Nvcc ($Sm90Flags + @("-c", (Join-Path $CustomDir "attention_int8_fp8_wgmma.cu"), "-o", $ObjAttnSm90))
    $Objs.Add($ObjAttnSm90)

    $ObjAttnSm100 = Join-Path $BuildTmp "attn_tcgen05_sm100.obj"
    $Sm100Flags = if (@("100", "103") -contains $NormArch) { $CommonAFlags } else { $CommonCxx17Flags }
    Invoke-Nvcc ($Sm100Flags + @("-c", (Join-Path $CustomDir "attention_fp8_tcgen05.cu"), "-o", $ObjAttnSm100))
    $Objs.Add($ObjAttnSm100)

    $Fp16SdpaSrc = Join-Path $CustomDir "flash_attention_fp16acc.cu"
    if (Test-Path -LiteralPath $Fp16SdpaSrc -PathType Leaf) {
        Write-Host "[strassen-kernels] compiling custom\flash_attention_fp16acc.cu for sm_$NormArch..."
        $ObjFp16Sdpa = Join-Path $BuildTmp "attn_flash_sdpa_fp16acc.obj"
        Invoke-Nvcc ($CommonFlags + @("-c", $Fp16SdpaSrc, "-o", $ObjFp16Sdpa))
        $Objs.Add($ObjFp16Sdpa)
    }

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
            $ObjNa3d = Join-Path $BuildTmp "comfy_kitchen_na3d.obj"
            Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "na3d.cu"), "-o", $ObjNa3d))
            $Objs.Add($ObjNa3d)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_NA3D")
            $TableDefines.Add("-DHAVE_COMFY_KITCHEN_NA3D")
        }
        if ($HaveComfyKitchenSageSol) {
            foreach ($CkUnit in @(
                "sol_attn", "sol_attn_preprocess", "sol_attn_producer", "sol_attn_vtranspose",
                "sol_attn_route", "sol_attn_exact", "sol_attn_token",
                "quant_qk_int8", "quant_v_int8", "sage_attn_launcher"
            )) {
                $ObjCk = Join-Path $BuildTmp "comfy_kitchen_$CkUnit.obj"
                Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenSageDir "$CkUnit.cu"), "-o", $ObjCk))
                $Objs.Add($ObjCk)
            }
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
            $TableDefines.Add("-DHAVE_COMFY_KITCHEN_SAGE_SOL")
        }
        if ($HaveComfyKitchenAdaln) {
            $ObjAdaln = Join-Path $BuildTmp "comfy_kitchen_adaln.obj"
            Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "adaln.cu"), "-o", $ObjAdaln))
            $Objs.Add($ObjAdaln)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_ADALN")
            $TableDefines.Add("-DHAVE_COMFY_KITCHEN_ADALN")
        }
        if ($HaveComfyKitchenGroupNormPad3d) {
            $ObjGn3d = Join-Path $BuildTmp "comfy_kitchen_group_norm_pad3d.obj"
            Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + @("-c", (Join-Path $KitchenOpsDir "group_norm_pad3d.cu"), "-o", $ObjGn3d))
            $Objs.Add($ObjGn3d)
            $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
            $TableDefines.Add("-DHAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
        }
        if ($HaveComfyKitchenCutlassConv3d -or $HaveComfyKitchenCutlassInt8) {
            $KitchenCutlassFlags = @(
                "-DCOMFY_HAVE_CUTLASS",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')"
            )
            if ($HaveComfyKitchenCutlassConv3d) {
                $ObjCkConv3d = Join-Path $BuildTmp "comfy_kitchen_cutlass_conv3d_fp16.obj"
                Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + $KitchenCutlassFlags + @("-c", (Join-Path $KitchenOpsDir "cutlass_conv3d_fp16.cu"), "-o", $ObjCkConv3d))
                $Objs.Add($ObjCkConv3d)
                $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
                $TableDefines.Add("-DHAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
            }
            if ($HaveComfyKitchenCutlassInt8) {
                $ObjCkInt8 = Join-Path $BuildTmp "comfy_kitchen_cutlass_gemm_int8.obj"
                Invoke-Nvcc ($CommonCxx17Flags + $KitchenNvccFlags + $KitchenCutlassFlags + @("-c", (Join-Path $KitchenOpsDir "cutlass_gemm_int8.cu"), "-o", $ObjCkInt8))
                $Objs.Add($ObjCkInt8)
                $KitchenShimFlags.Add("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8")
                $TableDefines.Add("-DHAVE_COMFY_KITCHEN_CUTLASS_INT8")
            }
        }

        $CkShimSrc = Join-Path $ShimsDir "comfy_kitchen.cu"
        if (Test-Path -LiteralPath $CkShimSrc -PathType Leaf) {
            $ObjCkShim = Join-Path $BuildTmp "shims_comfy_kitchen.obj"
            Invoke-Nvcc ($CommonCxx17Flags + $KitchenShimFlags.ToArray() + @("-I$KitchenCudaDir", "-c", $CkShimSrc, "-o", $ObjCkShim))
            $Objs.Add($ObjCkShim)
        }
    }

    Write-Host "[strassen-kernels] compiling custom\quantize_activations.cu for sm_$NormArch..."
    $ObjRotate = Join-Path $BuildTmp "custom_rotate.obj"
    Invoke-Nvcc ($CommonCxx17Flags + @(
        "--expt-relaxed-constexpr",
        "-Xcompiler", "/Zc:__cplusplus",
        "-c", (Join-Path $CustomDir "quantize_activations.cu"),
        "-o", $ObjRotate
    ))
    $Objs.Add($ObjRotate)

    $Conv8Src = Join-Path $CustomDir "conv3d_int8_mma.cu"
    if ($NormArch -ne "103" -and (Test-Path -LiteralPath $Conv8Src -PathType Leaf)) {
        Write-Host "[strassen-kernels] compiling custom\conv3d_int8_mma.cu for sm_$NormArch..."
        $ObjConv8 = Join-Path $BuildTmp "custom_conv8.obj"
        Invoke-Nvcc ($CommonCxx17Flags + @(
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/Zc:__cplusplus",
            "-c", $Conv8Src,
            "-o", $ObjConv8
        ))
        $Objs.Add($ObjConv8)
        $TableDefines.Add("-DHAVE_CONV3D_INT8_MMA")
    }

    $SvdqSrc = Join-Path $CustomDir "svdquant.cu"
    if (($NormArch -eq "120" -or $NormArch -eq "121") -and (Test-Path -LiteralPath $SvdqSrc -PathType Leaf)) {
        Write-Host "[strassen-kernels] compiling custom\svdquant.cu for sm_${NormArch}a..."
        $ObjSvdq = Join-Path $BuildTmp "custom_svdq.obj"
        Invoke-Nvcc ($CommonAFlags + @(
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/Zc:__cplusplus",
            "-c", $SvdqSrc,
            "-o", $ObjSvdq
        ))
        $Objs.Add($ObjSvdq)
        $TableDefines.Add("-DHAVE_SVDQUANT")
    }

    $W4a8Src = Join-Path $CustomDir "gemm_w4a8_mma.cu"
    if ($NormArch -ne "103" -and (Test-Path -LiteralPath $W4a8Src -PathType Leaf)) {
        Write-Host "[strassen-kernels] compiling custom\gemm_w4a8_mma.cu for sm_$NormArch..."
        $ObjW4a8 = Join-Path $BuildTmp "custom_w4a8.obj"
        Invoke-Nvcc ($CommonCxx17Flags + @(
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/Zc:__cplusplus",
            "-c", $W4a8Src,
            "-o", $ObjW4a8
        ))
        $Objs.Add($ObjW4a8)
        $TableDefines.Add("-DHAVE_GEMM_W4A8_MMA")
    }

    if ($HaveCutlass) {
        $GemmSm80Src = Join-Path $AdaptedDir "gemm_int8_mma.cu"
        if ($NormArch -ne "103" -and (Test-Path -LiteralPath $GemmSm80Src -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling adapted\gemm_int8_mma.cu (int8.convrot mma.sync, CUTLASS=$CutlassDir)..."
            $ObjGemmSm80 = Join-Path $BuildTmp "adapted_gemm_sm80.obj"
            Invoke-Nvcc ($CommonCxx17Flags + @(
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-Xcompiler", "/Zc:preprocessor",
                "-DCOZY_MMA_SYNC",
                "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')",
                "-c", $GemmSm80Src,
                "-o", $ObjGemmSm80
            ))
            $Objs.Add($ObjGemmSm80)
            $TableDefines.Add("-DHAVE_GEMM_INT8_MMA")
        }

        $CozyFamilyDefine = switch ($NormArch) {
            "90"  { "COZY_WGMMA" }
            "100" { "COZY_TCGEN05" }
            "103" { "COZY_TCGEN05" }
            "120" { "COZY_MMA_SYNC" }
            "121" { "COZY_MMA_SYNC" }
            default { "" }
        }

        $WinFp8Src = Join-Path $AdaptedDir "gemm_fp8_tma_windows.cu"
        if (-not [string]::IsNullOrWhiteSpace($CozyFamilyDefine) -and (Test-Path -LiteralPath $WinFp8Src -PathType Leaf)) {
            Write-Host "[strassen-kernels] compiling adapted\gemm_fp8_tma_windows.cu ($CozyFamilyDefine, MSVC C2719-safe TMA FP8 GEMM) for sm_${NormArch}a..."
            $ObjWinFp8 = Join-Path $BuildTmp "adapted_win_gemm_fp8.obj"
            Invoke-Nvcc ($CommonAFlags + @(
                "--expt-relaxed-constexpr",
                "-Xcompiler", "/Zc:__cplusplus",
                "-Xcompiler", "/Zc:preprocessor",
                "-D$CozyFamilyDefine",
                "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                "-I$(Join-Path $CutlassDir 'include')",
                "-I$(Join-Path $CutlassDir 'tools\util\include')",
                "-c", $WinFp8Src,
                "-o", $ObjWinFp8
            ))
            $Objs.Add($ObjWinFp8)
            $TableDefines.Add("-DHAVE_GEMM_FP8_TMA")
        }
    } else {
        Write-Warning "[strassen-kernels] CUTLASS_DIR not found; skipping adapted CUTLASS GEMMs (pass -CutlassDir <DIR> to enable)"
    }

    Write-Host "[strassen-kernels] compiling custom\kernel_table.cu ($($TableDefines -join ' '))..."
    $ObjKernelTable = Join-Path $BuildTmp "custom_kernel_table.obj"
    Invoke-Nvcc ($CommonFlags + $TableDefines.ToArray() + @("-c", (Join-Path $CustomDir "kernel_table.cu"), "-o", $ObjKernelTable))
    $Objs.Add($ObjKernelTable)

    Write-Host "[strassen-kernels] linking $Out (single kernel_table export)..."
    $LinkArgs = @(
        "-arch=sm_$NormArch",
        "--shared",
        "-Xcompiler", "/MD"
    ) + $Objs.ToArray() + @(
        "-o", $Out
    )
    Invoke-Nvcc $LinkArgs

    $DumpbinCmd = Get-Command "dumpbin" -ErrorAction SilentlyContinue
    if ($DumpbinCmd) {
        $ExportLines = (& dumpbin /NOLOGO /EXPORTS $Out) -join "`n"
        if ($ExportLines -notmatch "\bkernel_table\b") {
            throw "$Out is missing sole public C-ABI export 'kernel_table'"
        }
    }

    if ($CheckSpills) {
        Assert-ZeroSpills -LogPath $PtxasLog -AllowlistPath $SpillAllowlist
    }

    $Item = Get-Item -LiteralPath $Out
    Write-Host ("[strassen-kernels] built sidecar successfully: {0} ({1:N2} MiB)" -f $Item.FullName, ($Item.Length / 1MB))
}
finally {
    if (Test-Path -LiteralPath $BuildTmp) {
        Remove-Item -LiteralPath $BuildTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
