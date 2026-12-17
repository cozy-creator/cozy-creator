<#
.SYNOPSIS
Reproducibly clone, patch, and build `llama.cpp` at tag `b13235` with CUDA and
`cozy-llm`'s `varena` external device memory + user-loader optional-tensor patches
on Windows x86_64 (MSVC).

.DESCRIPTION
Mirrors `crates/llm/scripts/build_llama_cuda.sh` for Windows x86_64:
- Clones `ggml-org/llama.cpp` at exact tag `b13235` with `core.autocrlf=false`.
- Applies `0001-ggml-cuda-external-device-memory.patch` and
  `0002-llama-user-loader-optional-tensors.patch` idempotently via `git apply`.
- Configures CMake with MSVC + CUDA (`-DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON
  -DLLAMA_BUILD_MTMD=ON -DGGML_CUDA_NO_VMM=ON -DGGML_NATIVE=OFF`) for the
  Windows SM matrix (`86-real;89-real;120-real`).
- Installs `llama.dll`, `mtmd.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`,
  `ggml-cuda.dll` into `<InstallDir>\bin`, their `.lib` import libraries into
  `<InstallDir>\lib`, and all headers required by `crates/llm/csrc/llama_shim.cpp`
  into `<InstallDir>\include`.

Note: `-DGGML_CUDA_NO_VMM=ON` is enabled by default because `cozy-llama` routes all
CUDA allocations through `varena` (`ggml_backend_cuda_set_allocator`, disabling
`ggml_cuda_pool_vmm`), and omitting the static `CUDA::cuda_driver` (`nvcuda.dll`)
import lets `cozy-llama.exe --version` run cleanly on GPU-less Windows hosts and CI
runners.

.EXAMPLE
.\crates\llm\scripts\build_llama_cuda.ps1

.EXAMPLE
.\crates\llm\scripts\build_llama_cuda.ps1 -BuildRoot C:\w\cozy-llama -CudaArch "86-real;89-real;120-real" -BuildTools:$false
#>

[CmdletBinding()]
param(
    [string]$BuildRoot = $(if ($env:LLAMA_BUILD_ROOT) { $env:LLAMA_BUILD_ROOT } else { "" }),
    [string]$InstallDir = $(if ($env:LLAMA_INSTALL_DIR) { $env:LLAMA_INSTALL_DIR } else { "" }),
    [string]$CudaArch = $(if ($env:CMAKE_CUDA_ARCHITECTURES) { $env:CMAKE_CUDA_ARCHITECTURES } else { "86-real;89-real;120-real" }),
    [string]$GgmlCudaFaAllQuants = $(if ($env:GGML_CUDA_FA_ALL_QUANTS) { $env:GGML_CUDA_FA_ALL_QUANTS } else { "OFF" }),
    [string]$GgmlCudaNoVmm = $(if ($env:GGML_CUDA_NO_VMM) { $env:GGML_CUDA_NO_VMM } else { "ON" }),
    [string]$GgmlNative = $(if ($env:GGML_NATIVE) { $env:GGML_NATIVE } else { "OFF" }),
    [int]$Jobs = $(if ($env:JOBS) { [int]$env:JOBS } else { [Environment]::ProcessorCount }),
    [bool]$BuildTools = $(if ($null -ne $env:BUILD_TOOLS -and $env:BUILD_TOOLS -ne "") { $env:BUILD_TOOLS -notin @("0", "false", "FALSE", "off", "OFF") } else { $true }),
    [bool]$CleanSrc = $(if ($null -ne $env:CLEAN_SRC -and $env:CLEAN_SRC -ne "") { $env:CLEAN_SRC -in @("1", "true", "TRUE", "on", "ON") } else { $false }),
    [bool]$SkipIfBuilt = $(if ($null -ne $env:SKIP_IF_BUILT -and $env:SKIP_IF_BUILT -ne "") { $env:SKIP_IF_BUILT -in @("1", "true", "TRUE", "on", "ON") } else { $false })
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$LlamaRepo = "https://github.com/ggml-org/llama.cpp.git"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CrateDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $CrateDir "..\..")).Path
$PatchDir = Join-Path $CrateDir "patches"
$PinFile = Join-Path $CrateDir "llama.pin"

if (-not (Test-Path -LiteralPath $PinFile -PathType Leaf)) {
    throw "Missing llama.cpp pin file: $PinFile"
}
$LlamaTag = ""
$LlamaCommit = ""
foreach ($Line in Get-Content -LiteralPath $PinFile) {
    if ($Line -match '^tag=(.+)$') { $LlamaTag = $Matches[1].Trim() }
    elseif ($Line -match '^commit=(.+)$') { $LlamaCommit = $Matches[1].Trim() }
}
if ([string]::IsNullOrWhiteSpace($LlamaTag) -or ($LlamaCommit -notmatch '^[0-9a-f]{40}$')) {
    throw "Invalid $PinFile (expected tag=... and 40-hex commit=...)"
}

function Assert-LlamaPin {
    param([Parameter(Mandatory = $true)][string]$RepoDir)
    $Actual = (& git -C $RepoDir rev-parse HEAD 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $Actual -ne $LlamaCommit) {
        throw "llama.cpp checkout at $RepoDir is at '$Actual', expected pinned commit $LlamaCommit ($LlamaTag from $PinFile)"
    }
}

if ([string]::IsNullOrWhiteSpace($BuildRoot)) {
    $BuildRoot = Join-Path $RepoRoot "target\cozy-llama-$LlamaTag"
}
$SrcDir = Join-Path $BuildRoot "llama.cpp"
$BuildDir = Join-Path $BuildRoot "build"
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $BuildRoot "install"
}
$InstallBinDir = Join-Path $InstallDir "bin"
$InstallLibDir = Join-Path $InstallDir "lib"
$InstallIncDir = Join-Path $InstallDir "include"

$RequiredDlls = @(
    "llama.dll",
    "mtmd.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml-cuda.dll"
)
$RequiredLibs = @(
    "llama.lib",
    "mtmd.lib",
    "ggml.lib",
    "ggml-base.lib",
    "ggml-cpu.lib",
    "ggml-cuda.lib"
)
$RequiredHeaders = @(
    "llama.h",
    "llama-ext.h",
    "llama-arch.h",
    "ggml.h",
    "ggml-backend.h",
    "ggml-cuda.h",
    "mtmd.h",
    "mtmd-helper.h"
)

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command failed with exit code $LASTEXITCODE (args: $($Arguments -join ' '))"
    }
}

function Test-GitApplyReverse {
    param(
        [string]$RepoDir,
        [string]$PatchPath
    )
    $PrevEap = $ErrorActionPreference
    $HasNativePref = Test-Path Variable:\PSNativeCommandUseErrorActionPreference
    if ($HasNativePref) {
        $PrevNativePref = $PSNativeCommandUseErrorActionPreference
        $PSNativeCommandUseErrorActionPreference = $false
    }
    $ErrorActionPreference = "Continue"
    try {
        & git -C $RepoDir apply --reverse --check $PatchPath 2>$null
        return ($LASTEXITCODE -eq 0)
    }
    finally {
        $ErrorActionPreference = $PrevEap
        if ($HasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $PrevNativePref
        }
    }
}

function Test-PrebuiltReady {
    foreach ($Dll in $RequiredDlls) {
        if (-not (Test-Path -LiteralPath (Join-Path $InstallBinDir $Dll) -PathType Leaf)) {
            return $false
        }
    }
    foreach ($Lib in $RequiredLibs) {
        if (-not (Test-Path -LiteralPath (Join-Path $InstallLibDir $Lib) -PathType Leaf)) {
            return $false
        }
    }
    foreach ($Hdr in $RequiredHeaders) {
        if (-not (Test-Path -LiteralPath (Join-Path $InstallIncDir $Hdr) -PathType Leaf)) {
            return $false
        }
    }
    if ($BuildTools) {
        foreach ($Tool in @("llama-cli.exe", "llama-server.exe")) {
            if (-not (Test-Path -LiteralPath (Join-Path $InstallBinDir $Tool) -PathType Leaf)) {
                return $false
            }
        }
    }
    return $true
}

function Find-BuildArtifact {
    param(
        [string]$SearchRoot,
        [string]$FileName
    )
    $PreferredDirs = @(
        (Join-Path $SearchRoot "bin"),
        (Join-Path $SearchRoot "bin\Release"),
        (Join-Path $SearchRoot "lib"),
        (Join-Path $SearchRoot "lib\Release")
    )
    foreach ($Dir in $PreferredDirs) {
        $Candidate = Join-Path $Dir $FileName
        if (Test-Path -LiteralPath $Candidate -PathType Leaf) {
            return $Candidate
        }
    }
    $Found = Get-ChildItem -Path $SearchRoot -Recurse -File -Filter $FileName -ErrorAction SilentlyContinue |
        Sort-Object { if ($_.FullName -match '\\Release\\') { 0 } else { 1 } }, FullName |
        Select-Object -First 1
    if ($Found) {
        return $Found.FullName
    }
    return $null
}

if ($SkipIfBuilt) {
    if (Test-PrebuiltReady) {
        if (Test-Path -LiteralPath (Join-Path $SrcDir ".git")) {
            Assert-LlamaPin -RepoDir $SrcDir
        }
        Write-Host "==> Prebuilt llama.cpp Windows CUDA libraries and headers already present in $InstallDir; skipping clone/CMake build"
        Write-Host "    DLLs verified in:    $InstallBinDir"
        Write-Host "    Libs verified in:    $InstallLibDir"
        Write-Host "    Headers verified in: $InstallIncDir"
        exit 0
    }
    Write-Host "==> SkipIfBuilt requested, but prebuilt outputs in $InstallDir are incomplete; proceeding with full build"
}

$Patches = @(
    (Join-Path $PatchDir "0001-ggml-cuda-external-device-memory.patch"),
    (Join-Path $PatchDir "0002-llama-user-loader-optional-tensors.patch")
)
foreach ($Patch in $Patches) {
    if (-not (Test-Path -LiteralPath $Patch -PathType Leaf)) {
        throw "Missing required patch: $Patch"
    }
}

foreach ($Tool in @("git", "cmake", "cl", "nvcc")) {
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        throw "'$Tool' not found in PATH; install CUDA Toolkit for Windows and run inside a Visual Studio x64 Developer Prompt"
    }
}

New-Item -ItemType Directory -Force -Path $BuildRoot | Out-Null

if (-not (Test-Path -LiteralPath (Join-Path $SrcDir ".git"))) {
    if (Test-Path -LiteralPath $SrcDir) {
        Write-Host "==> Removing incomplete non-git source directory at $SrcDir"
        Remove-Item -LiteralPath $SrcDir -Recurse -Force
    }
    Write-Host "==> Cloning llama.cpp at pinned tag $LlamaTag ($LlamaCommit) into $SrcDir"
    Invoke-Checked "git" @(
        "clone",
        "-c", "core.autocrlf=false",
        "-c", "core.longpaths=true",
        "--branch", $LlamaTag,
        "--depth", "1",
        $LlamaRepo,
        $SrcDir
    )
    Assert-LlamaPin -RepoDir $SrcDir
} else {
    Write-Host "==> Reusing existing llama.cpp checkout at $SrcDir"
    Assert-LlamaPin -RepoDir $SrcDir
    if ($CleanSrc) {
        Invoke-Checked "git" @("-C", $SrcDir, "reset", "--hard", "HEAD")
        Invoke-Checked "git" @("-C", $SrcDir, "clean", "-fd")
    }
}

Write-Host "==> Applying cozy-llm patches to $SrcDir"
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
foreach ($Patch in $Patches) {
    $PatchName = Split-Path -Leaf $Patch
    $TempPatch = Join-Path $BuildRoot (".tmp-lf-" + [System.Guid]::NewGuid().ToString("N") + "-" + $PatchName)
    try {
        # Normalize CRLF -> LF so patches checked out under Windows core.autocrlf=true
        # apply cleanly against the LF-only llama.cpp clone.
        $LfText = [System.IO.File]::ReadAllText($Patch).Replace("`r`n", "`n")
        [System.IO.File]::WriteAllText($TempPatch, $LfText, $Utf8NoBom)
        if (Test-GitApplyReverse -RepoDir $SrcDir -PatchPath $TempPatch) {
            Write-Host "    [skip] $PatchName (already applied)"
        } else {
            Invoke-Checked "git" @("-C", $SrcDir, "apply", "--check", $TempPatch)
            Invoke-Checked "git" @("-C", $SrcDir, "apply", $TempPatch)
            Write-Host "    [ok]   $PatchName"
        }
    }
    finally {
        if (Test-Path -LiteralPath $TempPatch) {
            Remove-Item -LiteralPath $TempPatch -Force -ErrorAction SilentlyContinue
        }
    }
}

$UseNinja = $false
$NinjaCmd = Get-Command "ninja" -ErrorAction SilentlyContinue
if (-not $NinjaCmd -and $env:VSINSTALLDIR) {
    $VsNinja = Join-Path $env:VSINSTALLDIR "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    if (Test-Path -LiteralPath $VsNinja -PathType Leaf) {
        $NinjaCmd = Get-Command $VsNinja
    }
}

$CmakeGenArgs = @()
if ($NinjaCmd) {
    $UseNinja = $true
    $CmakeGenArgs += @(
        "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=$($NinjaCmd.Source -replace '\\', '/')",
        "-DCMAKE_C_COMPILER=cl",
        "-DCMAKE_CXX_COMPILER=cl"
    )
} else {
    Write-Warning "ninja not found in PATH; falling back to default CMake generator"
}

$NvccPath = (Get-Command "nvcc").Source -replace '\\', '/'
$CmakeCudaArgs = @(
    "-DCMAKE_CUDA_COMPILER=$NvccPath"
)
if ($env:CUDA_PATH) {
    $CmakeCudaArgs += "-DCUDAToolkit_ROOT=$($env:CUDA_PATH -replace '\\', '/')"
}

$ToolsFlag = "OFF"
$Targets = @("llama", "ggml", "ggml-base", "ggml-cpu", "ggml-cuda", "mtmd")
if ($BuildTools) {
    $ToolsFlag = "ON"
    $Targets += @("llama-cli", "llama-server")
}

$ArchiveOutDir = (Join-Path $BuildDir "lib") -replace '\\', '/'
Write-Host "==> Configuring CMake (Generator=$(if ($UseNinja) { 'Ninja' } else { 'default' }), CUDA_ARCH=$CudaArch, BUILD_TOOLS=$ToolsFlag, BUILD_MTMD=ON, GGML_CUDA_NO_VMM=$GgmlCudaNoVmm, GGML_CUDA_FA_ALL_QUANTS=$GgmlCudaFaAllQuants, GGML_NATIVE=$GgmlNative)"

$ConfigureArgs = @(
    "-S", $SrcDir,
    "-B", $BuildDir
) + $CmakeGenArgs + $CmakeCudaArgs + @(
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$ArchiveOutDir",
    "-DGGML_CUDA=ON",
    "-DGGML_CUDA_NO_VMM=$GgmlCudaNoVmm",
    "-DGGML_CUDA_FA_ALL_QUANTS=$GgmlCudaFaAllQuants",
    "-DGGML_NATIVE=$GgmlNative",
    "-DGGML_CCACHE=OFF",
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch",
    "-DBUILD_SHARED_LIBS=ON",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_USE_PREBUILT_UI=OFF",
    "-DLLAMA_BUILD_UI=OFF",
    "-DLLAMA_BUILD_TOOLS=$ToolsFlag",
    "-DLLAMA_BUILD_MTMD=ON"
)
Invoke-Checked "cmake" $ConfigureArgs

Write-Host "==> Building targets: $($Targets -join ' ') (-j $Jobs)"
$BuildArgs = @("--build", $BuildDir, "--parallel", "$Jobs")
if (-not $UseNinja) {
    $BuildArgs += @("--config", "Release")
}
$BuildArgs += @("--target") + $Targets
Invoke-Checked "cmake" $BuildArgs

Write-Host "==> Installing DLLs, import libraries, and headers into $InstallDir"
if (Test-Path -LiteralPath $InstallDir) {
    Remove-Item -LiteralPath $InstallDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $InstallBinDir, $InstallLibDir, $InstallIncDir | Out-Null

foreach ($Dll in $RequiredDlls) {
    $Found = Find-BuildArtifact -SearchRoot $BuildDir -FileName $Dll
    if (-not $Found) {
        throw "Expected shared library '$Dll' was not produced under $BuildDir"
    }
    Copy-Item -LiteralPath $Found -Destination (Join-Path $InstallBinDir $Dll) -Force
}

foreach ($Lib in $RequiredLibs) {
    $Found = Find-BuildArtifact -SearchRoot $BuildDir -FileName $Lib
    if (-not $Found) {
        throw "Expected import library '$Lib' was not produced under $BuildDir"
    }
    Copy-Item -LiteralPath $Found -Destination (Join-Path $InstallLibDir $Lib) -Force
}

if ($BuildTools) {
    foreach ($Tool in @("llama-cli.exe", "llama-server.exe")) {
        $Found = Find-BuildArtifact -SearchRoot $BuildDir -FileName $Tool
        if (-not $Found) {
            throw "Expected tool executable '$Tool' was not produced under $BuildDir"
        }
        Copy-Item -LiteralPath $Found -Destination (Join-Path $InstallBinDir $Tool) -Force
    }
}

# Copy all headers needed by `crates/llm/csrc/llama_shim.cpp` (and llama/ggml/mtmd C callers).
foreach ($HeaderGlob in @(
    (Join-Path $SrcDir "include\*.h"),
    (Join-Path $SrcDir "ggml\include\*.h")
)) {
    Get-ChildItem -Path $HeaderGlob -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $InstallIncDir $_.Name) -Force
    }
}
foreach ($SingleHeader in @(
    (Join-Path $SrcDir "src\llama-ext.h"),
    (Join-Path $SrcDir "src\llama-arch.h"),
    (Join-Path $SrcDir "tools\mtmd\mtmd.h"),
    (Join-Path $SrcDir "tools\mtmd\mtmd-helper.h")
)) {
    if (-not (Test-Path -LiteralPath $SingleHeader -PathType Leaf)) {
        throw "Missing required llama.cpp header: $SingleHeader"
    }
    Copy-Item -LiteralPath $SingleHeader -Destination (Join-Path $InstallIncDir (Split-Path -Leaf $SingleHeader)) -Force
}

if (-not (Test-PrebuiltReady)) {
    throw "Install verification failed under $InstallDir"
}

Write-Host ""
Write-Host "==> Build succeeded! Windows CUDA llama.cpp installed in: $InstallDir"
Write-Host "    DLLs:    $InstallBinDir"
Write-Host "    Libs:    $InstallLibDir"
Write-Host "    Headers: $InstallIncDir"
Write-Host ""
Write-Host "Export these environment variables and build cozy-llama.exe:"
Write-Host ""
Write-Host "  `$env:LLAMA_SRC_DIR  = `"$InstallDir`""
Write-Host "  `$env:LLAMA_LIB_DIR  = `"$InstallLibDir`""
Write-Host "  `$env:PATH           = `"$InstallBinDir;`$env:PATH`""
Write-Host ""
Write-Host "  cargo build --release -p cozy-llm --bin cozy-llama --features cuda,llama"
