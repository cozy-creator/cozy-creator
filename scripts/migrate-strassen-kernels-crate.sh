#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turnkey zero-Python POSIX/bash consolidation script for `xs-257`:
# Migrates GPU kernel sources, sidecar build scripts, and C-ABI loader code from
# `crates/strassen/{csrc,scripts,src/kernels}` + legacy `cozy-runtime/kernels/csrc/`
# into the consolidated `crates/strassen-kernels/` workspace crate with 3 clean tiers:
#   - `csrc/shims/`   (unmodified SHA-pinned upstream wrappers: cuDNN, comfy-kitchen, CUTLASS, Sage3)
#   - `csrc/adapted/` (upstream-derived kernels with mandatory `UPSTREAM.md` base SHA + delta)
#   - `csrc/custom/`  (Cozy-owned Rule-17-gated CUDA C++20 kernels with descriptive filenames)
#   - `csrc/include/` (shared C-ABI headers)
#   - `csrc/metal/`   (Apple Silicon MSL 3.1 kernels)
#
# Safe by default: runs in `--dry-run` preview mode unless `--apply` is passed explicitly.
#
# Usage:
#   ./scripts/migrate-strassen-kernels-crate.sh --dry-run [--cozy-runtime-dir ../cozy-runtime]
#   ./scripts/migrate-strassen-kernels-crate.sh --apply   [--cozy-runtime-dir ../cozy-runtime]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COZY_RUNTIME_DIR="$(cd "${REPO_ROOT}/.." && pwd)/cozy-runtime"
MODE="dry-run"
ALLOW_DIRTY="0"

usage() {
    cat <<'EOF'
Usage: migrate-strassen-kernels-crate.sh [OPTIONS]

Options:
  --dry-run                    Preview every move, copy, rename, and generated file (default)
  --apply                      Execute the migration into crates/strassen-kernels/
  --cozy-runtime-dir <DIR>     Path to sibling cozy-runtime repo (default: ../cozy-runtime)
  --repo-root <DIR>            Override cozy-creator repository root
  --allow-dirty                Allow --apply on a working tree with uncommitted changes
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            MODE="dry-run"
            shift
            ;;
        --apply)
            MODE="apply"
            shift
            ;;
        --cozy-runtime-dir)
            COZY_RUNTIME_DIR="$2"
            shift 2
            ;;
        --repo-root)
            REPO_ROOT="$(cd "$2" && pwd)"
            shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY="1"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

STRASSEN_DIR="${REPO_ROOT}/crates/strassen"
DEST_CRATE="${REPO_ROOT}/crates/strassen-kernels"
COZY_CSRC="${COZY_RUNTIME_DIR}/kernels/csrc"

if [[ ! -d "${STRASSEN_DIR}/csrc" ]]; then
    echo "error: expected '${STRASSEN_DIR}/csrc' to exist (is --repo-root a cozy-creator checkout?)" >&2
    exit 1
fi

if [[ "${MODE}" == "apply" && "${ALLOW_DIRTY}" != "1" ]]; then
    if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain)" ]]; then
        echo "error: working tree is dirty; commit/stash changes or pass --allow-dirty" >&2
        exit 1
    fi
fi

log() {
    printf '[xs-257:%s] %s\n' "${MODE}" "$*"
}

ensure_dir() {
    local d="$1"
    if [[ "${MODE}" == "apply" ]]; then
        mkdir -p "${d}"
    else
        log "mkdir -p ${d#${REPO_ROOT}/}"
    fi
}

move_tracked_or_fs() {
    local src="$1"
    local dst="$2"
    if [[ ! -f "${src}" ]]; then
        log "skip (not present on this branch): ${src#${REPO_ROOT}/} -> ${dst#${REPO_ROOT}/}"
        return 0
    fi
    ensure_dir "$(dirname "${dst}")"
    if [[ "${MODE}" == "apply" ]]; then
        if git -C "${REPO_ROOT}" ls-files --error-unmatch "${src#${REPO_ROOT}/}" >/dev/null 2>&1; then
            git -C "${REPO_ROOT}" mv "${src#${REPO_ROOT}/}" "${dst#${REPO_ROOT}/}"
        else
            mv "${src}" "${dst}"
        fi
    fi
    log "git mv ${src#${REPO_ROOT}/} -> ${dst#${REPO_ROOT}/}"
}

copy_external_file() {
    local src="$1"
    local dst="$2"
    if [[ ! -f "${src}" ]]; then
        log "skip (external source absent): ${src} -> ${dst#${REPO_ROOT}/}"
        return 0
    fi
    ensure_dir "$(dirname "${dst}")"
    if [[ "${MODE}" == "apply" ]]; then
        cp -p "${src}" "${dst}"
    fi
    log "import ${src} -> ${dst#${REPO_ROOT}/}"
}

file_sha256() {
    local f="$1"
    if [[ -f "${f}" ]] && command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${f}" | awk '{ print $1 }'
    else
        printf '<compute-sha256-on-import>'
    fi
}

write_file_content() {
    local dst="$1"
    local desc="$2"
    ensure_dir "$(dirname "${dst}")"
    if [[ "${MODE}" == "apply" ]]; then
        cat > "${dst}"
    else
        cat >/dev/null
    fi
    log "generate ${dst#${REPO_ROOT}/} (${desc})"
}

log "Repository root:   ${REPO_ROOT}"
log "Destination crate: ${DEST_CRATE}"
log "cozy-runtime csrc: ${COZY_CSRC} ($( [[ -d "${COZY_CSRC}" ]] && echo "FOUND" || echo "NOT FOUND — will skip external imports" ))"

# ----------------------------------------------------------------------------
# 1. Create canonical directory hierarchy
# ----------------------------------------------------------------------------
for subdir in \
    "src" \
    "scripts" \
    "csrc/include" \
    "csrc/shims" \
    "csrc/adapted/int8_convrot" \
    "csrc/adapted/svdq" \
    "csrc/adapted/attn4_quant" \
    "csrc/custom" \
    "csrc/custom/attn" \
    "csrc/metal"; do
    ensure_dir "${DEST_CRATE}/${subdir}"
done

# ----------------------------------------------------------------------------
# 2. Tier 1: `csrc/shims/` (unmodified SHA-pinned upstream wrappers)
# ----------------------------------------------------------------------------
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_cudnn.cu" \
    "${DEST_CRATE}/csrc/shims/cudnn_shim.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_comfy_kitchen_shim.cu" \
    "${DEST_CRATE}/csrc/shims/comfy_kitchen_shim.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_nvfp4_sm100.cu" \
    "${DEST_CRATE}/csrc/shims/cutlass_nvfp4_sm100_shim.cu"

if [[ -d "${COZY_CSRC}" ]]; then
    copy_external_file \
        "${COZY_CSRC}/attn4/fwd.cu" \
        "${DEST_CRATE}/csrc/shims/comfy_kitchen_attn4_shim.cu"
    copy_external_file \
        "${COZY_CSRC}/sage3/fwd.cu" \
        "${DEST_CRATE}/csrc/shims/sage3_sm120_shim.cu"
    copy_external_file \
        "${COZY_CSRC}/sage3/quant.cu" \
        "${DEST_CRATE}/csrc/shims/sage3_sm120_quant_shim.cu"
    copy_external_file \
        "${COZY_CSRC}/sage3/sage3.h" \
        "${DEST_CRATE}/csrc/shims/sage3_sm120.h"
fi

# ----------------------------------------------------------------------------
# 3. Tier 2: `csrc/adapted/` (upstream-derived kernels + mandatory UPSTREAM.md)
# ----------------------------------------------------------------------------
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_win_gemm_fp8.cu" \
    "${DEST_CRATE}/csrc/adapted/int8_convrot/win_tma_carrier.cu"

if [[ -d "${COZY_CSRC}" ]]; then
    for f in int8.h rotate.cu gemm_sm80.cu gemm_tma.cu gemm_tma.cuh gemm_fp8.cu; do
        copy_external_file \
            "${COZY_CSRC}/gemm/${f}" \
            "${DEST_CRATE}/csrc/adapted/int8_convrot/${f}"
    done
    copy_external_file "${COZY_CSRC}/gemm/svdq.cu"   "${DEST_CRATE}/csrc/adapted/svdq/svdq.cu"
    copy_external_file "${COZY_CSRC}/gemm/svdq.h"    "${DEST_CRATE}/csrc/adapted/svdq/svdq.h"
    copy_external_file "${COZY_CSRC}/attn4/quant.cu" "${DEST_CRATE}/csrc/adapted/attn4_quant/quant.cu"
    copy_external_file "${COZY_CSRC}/attn4/attn4.h"  "${DEST_CRATE}/csrc/adapted/attn4_quant/attn4.h"
fi

# ----------------------------------------------------------------------------
# 4. Tier 3: `csrc/custom/` (Cozy-owned Rule-17-gated descriptive filenames)
# ----------------------------------------------------------------------------
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_cutlass_evt_sm120.cu" \
    "${DEST_CRATE}/csrc/custom/fp8_gemm_resgate_sm120.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_moe.cu" \
    "${DEST_CRATE}/csrc/custom/moe_grouped_gemm_swiglu.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_nvfp4.cu" \
    "${DEST_CRATE}/csrc/custom/nvfp4_blockscaled_gemm.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_lora_bake.cu" \
    "${DEST_CRATE}/csrc/custom/lora_bake_quantized.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_elementwise.cu" \
    "${DEST_CRATE}/csrc/custom/elementwise_ieee_bf16.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_conv_vae.cu" \
    "${DEST_CRATE}/csrc/custom/vae_2d_conv_sdpa.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_vae_3d.cu" \
    "${DEST_CRATE}/csrc/custom/vae_3d_video_vit.cu"
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_audio_f32.cu" \
    "${DEST_CRATE}/csrc/custom/audio_vocoder_f32.cu"

# Note: `strassen_fused_blocks.cu` moves first to `qkv_norm_rope_quant.cu`; split its
# residual+RMSNorm+AdaLN+quantize entrypoints into `residual_rmsnorm_adaln_quant.cu`
# in the follow-up cleanup commit (both stay 0-spill under Rule 17).
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/strassen_fused_blocks.cu" \
    "${DEST_CRATE}/csrc/custom/qkv_norm_rope_quant.cu"

# Custom attention family (`csrc/custom/attn/`) + canonical C-ABI header (`csrc/include/`)
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/attn/strassen_attn.h" \
    "${DEST_CRATE}/csrc/include/strassen_attn.h"
for attn_file in \
    common.cuh \
    quant_prep.cu \
    sol_route.cu \
    sol_approx_merge_tc.cu \
    attn_int8_sm80.cu \
    attn_wgmma_sm90.cu \
    attn_tcgen05_sm100.cu \
    flash_sdpa_fp16acc.cu; do
    move_tracked_or_fs \
        "${STRASSEN_DIR}/csrc/attn/${attn_file}" \
        "${DEST_CRATE}/csrc/custom/attn/${attn_file}"
done

if [[ -d "${COZY_CSRC}" ]]; then
    copy_external_file \
        "${COZY_CSRC}/gemm/w4a8.cu" \
        "${DEST_CRATE}/csrc/custom/w4a8_convrot_gemm.cu"
    copy_external_file \
        "${COZY_CSRC}/conv/conv8.cu" \
        "${DEST_CRATE}/csrc/custom/conv8_ndhwc_int8.cu"
    copy_external_file \
        "${COZY_CSRC}/conv/conv8.cuh" \
        "${DEST_CRATE}/csrc/custom/conv8_ndhwc_int8.cuh"
fi

# ----------------------------------------------------------------------------
# 5. Metal kernels, build scripts, and Rust ABI/catalog/plan-cache modules
# ----------------------------------------------------------------------------
move_tracked_or_fs \
    "${STRASSEN_DIR}/csrc/metal/strassen_kernels.metal" \
    "${DEST_CRATE}/csrc/metal/strassen_kernels.metal"

for s in build_sidecar.sh build_sidecar.ps1 build_metallib.sh; do
    move_tracked_or_fs \
        "${STRASSEN_DIR}/scripts/${s}" \
        "${DEST_CRATE}/scripts/${s}"
done

for rs in abi.rs catalog.rs plan_cache.rs; do
    move_tracked_or_fs \
        "${STRASSEN_DIR}/src/kernels/${rs}" \
        "${DEST_CRATE}/src/${rs}"
done

# Note: `crates/strassen/csrc/strassen_cozy_shim.cu` is retired once the migrated
# `csrc/adapted/` and `csrc/custom/` TUs export `STRASSEN_EXPORT` symbols directly.
if [[ -f "${STRASSEN_DIR}/csrc/strassen_cozy_shim.cu" ]]; then
    log "retire candidate (remove after direct STRASSEN_EXPORT wiring): crates/strassen/csrc/strassen_cozy_shim.cu"
fi

# ----------------------------------------------------------------------------
# 6. Generate crate manifests, shared C-ABI header, and `UPSTREAM.md` templates
# ----------------------------------------------------------------------------
write_file_content "${DEST_CRATE}/Cargo.toml" "strassen-kernels workspace crate manifest" <<'EOF'
[package]
name = "strassen-kernels"
description = "Precompiled per-SM CUDA/Metal C-ABI sidecar loader, ABI descriptors, SM dispatch catalog, spill gate, and pinned upstream kernel sources for Strassen"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[lib]
name = "strassen_kernels"
path = "src/lib.rs"

[features]
default = []
# Dynamic per-SM CUDA sidecar loading (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.so` / `.dll`).
cuda = ["dep:libloading"]
# Dynamic Apple Silicon `.metallib` loading (`strassen_kernels_apple.metallib`).
metal = ["dep:libloading"]

[dependencies]
serde.workspace = true
thiserror.workspace = true
tracing.workspace = true

libloading = { workspace = true, optional = true }

[dev-dependencies]
tempfile.workspace = true

[lints]
workspace = true
EOF

write_file_content "${DEST_CRATE}/UPSTREAM-PINS.toml" "single source of truth for upstream pins" <<'EOF'
# Single source of truth for every pinned upstream kernel repository consumed by
# `crates/strassen-kernels/csrc/shims/` and `csrc/adapted/`.
# Audited at Step 0 of every RC release via `./scripts/check-upstream-kernels.sh --strict`.

schema_version = 1

[pins.cutlass]
repo = "https://github.com/NVIDIA/cutlass"
tag = "v4.9.0"
license = "BSD-3-Clause"
used_by = [
    "csrc/shims/cutlass_nvfp4_sm100_shim.cu",
    "csrc/custom/fp8_gemm_resgate_sm120.cu",
    "csrc/adapted/int8_convrot/gemm_sm80.cu",
    "csrc/adapted/int8_convrot/gemm_tma.cu",
    "csrc/adapted/int8_convrot/gemm_fp8.cu",
    "csrc/adapted/int8_convrot/win_tma_carrier.cu",
]

[pins.comfy_kitchen]
repo = "https://github.com/Comfy-Org/comfy-kitchen"
tag = "v0.2.44"
license = "Apache-2.0"
used_by = [
    "csrc/shims/comfy_kitchen_shim.cu",
    "csrc/shims/comfy_kitchen_attn4_shim.cu",
    "csrc/shims/comfy_kitchen_rms_rope_shim.cu",
    "csrc/adapted/attn4_quant/quant.cu",
]

[pins.sage_attention]
repo = "https://github.com/thu-ml/SageAttention"
commit = "d1a57a5"
license = "Apache-2.0"
used_by = [
    "csrc/shims/sage3_sm120_shim.cu",
    "csrc/shims/sage3_sm120_quant_shim.cu",
]

[pins.nunchaku]
repo = "https://github.com/mit-han-lab/nunchaku"
commit = "302e0e9"
license = "Apache-2.0"
used_by = [
    "csrc/adapted/svdq/svdq.cu",
]
EOF

write_file_content "${DEST_CRATE}/csrc/include/strassen_export.h" "shared STRASSEN_EXPORT & ABI version header" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#define STRASSEN_SIDECAR_ABI_VERSION 1u
EOF

write_file_content "${DEST_CRATE}/src/lib.rs" "crate root re-exporting ABI, catalog, and plan_cache" <<'EOF'
//! Precompiled per-SM CUDA/Metal kernel sidecar loader, C-ABI descriptors,
//! declarative SM dispatch catalog (`ARCH_SPECS`), and bounded cuDNN plan cache.
//!
//! All `unsafe` symbol-loading FFI lives inside `abi.rs` (tracked by
//! `unsafe-boundaries.txt` and `./scripts/memory-safety.sh`).

pub mod abi;
pub mod catalog;
pub mod plan_cache;

/// Embedded upstream pin manifest (`UPSTREAM-PINS.toml`) audited by RC Step 0.
pub const UPSTREAM_PINS_TOML: &str = include_str!("../UPSTREAM-PINS.toml");
EOF

SHA_ROTATE="$(file_sha256 "${COZY_CSRC}/gemm/rotate.cu")"
SHA_GEMM_SM80="$(file_sha256 "${COZY_CSRC}/gemm/gemm_sm80.cu")"
SHA_GEMM_TMA="$(file_sha256 "${COZY_CSRC}/gemm/gemm_tma.cu")"
SHA_GEMM_FP8="$(file_sha256 "${COZY_CSRC}/gemm/gemm_fp8.cu")"
SHA_SVDQ="$(file_sha256 "${COZY_CSRC}/gemm/svdq.cu")"
SHA_ATTN4_QUANT="$(file_sha256 "${COZY_CSRC}/attn4/quant.cu")"

write_file_content "${DEST_CRATE}/csrc/adapted/int8_convrot/UPSTREAM.md" "int8_convrot provenance" <<EOF
# Upstream Provenance — \`csrc/adapted/int8_convrot/\`

- **Upstreams:** SGLang \`convrot_int8\`, Comfy-Org/comfy-kitchen \`cutlass_gemm_int8.cu\`, vLLM \`scaled_mm_sm90_int8_dispatch.cuh\`, NVIDIA CUTLASS 4.x TMA collectives.
- **License:** Apache-2.0 / BSD-3-Clause (consolidated in crate \`LICENSE\` and \`NOTICE\`).
- **Imported base digests (SHA-256):**
  - \`rotate.cu\`: \`${SHA_ROTATE}\`
  - \`gemm_sm80.cu\`: \`${SHA_GEMM_SM80}\`
  - \`gemm_tma.cu\`: \`${SHA_GEMM_TMA}\`
  - \`gemm_fp8.cu\`: \`${SHA_GEMM_FP8}\`
- **Cozy deltas (why unmodified \`csrc/shims/\` cannot cover):**
  - Fused \`cozy_int8::Prologue\` (RMSNorm/LayerNorm/AdaLN/SiLU/SwiGLU/SiTU/GELU + Hadamard-256 + rowwise INT8/FP8 quant) and skinny-M GEMV.
  - B200 1SM/2SM INT8/FP8 TMA tile dispatch table and \`sm_103\` (no INT8 MMA) exclusions.
  - Win64 MSVC C2719-safe 8-byte-aligned TMA parameter carrier (\`win_tma_carrier.cu\`).
EOF

write_file_content "${DEST_CRATE}/csrc/adapted/svdq/UPSTREAM.md" "svdq provenance" <<EOF
# Upstream Provenance — \`csrc/adapted/svdq/\`

- **Upstream:** \`mit-han-lab/nunchaku\` \`gemm_w4a4.cuh\` (commit \`302e0e9\`, Apache-2.0).
- **Imported base digest (SHA-256):**
  - \`svdq.cu\`: \`${SHA_SVDQ}\`
- **Cozy deltas (why unmodified \`csrc/shims/\` cannot cover):**
  - Zero-PyTorch C-ABI (\`strassen_svdq_quantize\` / \`strassen_svdq_gemm\`) matching \`cozytensors\` \`svdq.nvfp4\` layout.
  - Deterministic low-rank \`la\` accumulation and \`varena\`-only scratch discipline on \`sm_120a\`/\`sm_121a\`.
EOF

write_file_content "${DEST_CRATE}/csrc/adapted/attn4_quant/UPSTREAM.md" "attn4_quant provenance" <<EOF
# Upstream Provenance — \`csrc/adapted/attn4_quant/\`

- **Upstream:** \`Comfy-Org/comfy-kitchen\` \`DataType::kInt4\` thread-scale layout contract (\`qk_int_sv_i8_cuda.cuh\`, Apache-2.0).
- **Imported base digest (SHA-256):**
  - \`quant.cu\`: \`${SHA_ATTN4_QUANT}\`
- **Cozy deltas (why unmodified \`csrc/shims/\` cannot cover):**
  - Hadamard-rotated symmetric INT4 \`[-7, 7]\` Q/K quantizer specialized for \`sm_80\`/\`86\`/\`89\` matching upstream \`kInt4\` fragment packing.
EOF

if [[ -f "${COZY_RUNTIME_DIR}/kernels/LICENSE" ]]; then
    copy_external_file "${COZY_RUNTIME_DIR}/kernels/LICENSE" "${DEST_CRATE}/LICENSE"
fi
if [[ -f "${COZY_RUNTIME_DIR}/kernels/NOTICE" ]]; then
    copy_external_file "${COZY_RUNTIME_DIR}/kernels/NOTICE" "${DEST_CRATE}/NOTICE"
fi

cat <<'EOF'

================================================================================
Next mechanical steps after running `--apply`:
  1. Add `"crates/strassen-kernels"` to root `Cargo.toml` `[workspace.members]`
     and `strassen-kernels = { path = "crates/strassen-kernels", default-features = false }`
     to `[workspace.dependencies]`.
  2. Add `strassen-kernels` dependency to `crates/strassen/Cargo.toml` (forwarding
     `cuda` and `metal` features) and replace `crates/strassen/src/kernels/mod.rs`
     with re-exports from `strassen_kernels`.
  3. Update `unsafe-boundaries.txt`: replace `crates/strassen/src/kernels/abi.rs`
     with `crates/strassen-kernels/src/abi.rs`.
  4. Update `crates/strassen-kernels/scripts/build_sidecar.{sh,ps1}` source paths
     to `csrc/{shims,adapted,custom}/...` and remove `strassen_cozy_shim.cu`.
  5. Verify:
       ./scripts/memory-safety.sh
       bash -n crates/strassen-kernels/scripts/build_sidecar.sh
       cargo check --workspace
================================================================================
EOF
