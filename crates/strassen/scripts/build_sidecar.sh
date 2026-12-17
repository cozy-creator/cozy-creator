#!/usr/bin/env bash
# Build a per-SM C-ABI sidecar shared library (`libstrassen_kernels_sm<arch>.so`)
# with zero Python, PyTorch, or Triton dependencies.
#
# Usage:
#   ./crates/strassen/scripts/build_sidecar.sh [--arch sm89] [--out /path/to/libstrassen_kernels_sm89.so]
#   COZY_RUNTIME_DIR=/path/to/cozy-runtime ./crates/strassen/scripts/build_sidecar.sh --arch sm89
#   COZY_RUNTIME_KERNELS=/path/to/cozy-runtime/kernels/csrc CUTLASS=/path/to/cutlass \
#     ./crates/strassen/scripts/build_sidecar.sh --arch sm100
#
# Precision policy:
# - `strassen_elementwise.cu` is compiled WITHOUT `--use_fast_math` so RMSNorm, AdaLN LayerNorm,
#   Flash SDPA online softmax, 4D RoPE, SwiGLU, and rectified-flow Euler stay exact IEEE-754.
# - Optional `cozy-runtime/kernels/csrc/` quantized/TMA/VAE units (`rotate`,
#   `gemm_sm80`, `gemm_tma`, `gemm_fp8`, `svdq`, `conv8`) are compiled with `-O3 -Xcompiler -fPIC`
#   for the target SM and linked into the same sidecar `.so` when `COZY_RUNTIME_DIR` or
#   `COZY_RUNTIME_KERNELS` is set.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="$(cd "${SCRIPT_DIR}/../csrc" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

COMFY_KITCHEN_PINNED_REF="ab8e3cb3656344814806ef58622389ffbe0dbedf"

ARCH="89"
OUT_PATH=""
NVCC="${NVCC:-nvcc}"
COZY_RUNTIME_DIR="${COZY_RUNTIME_DIR:-${COZY_RUNTIME_KERNELS:-}}"
CUTLASS_DIR="${CUTLASS_DIR:-${CUTLASS:-}}"
COMFY_KITCHEN_DIR="${COMFY_KITCHEN_DIR:-}"
COMFY_KITCHEN_AUTO_CLONE="${COMFY_KITCHEN_AUTO_CLONE:-0}"

usage() {
    cat <<'EOF'
Usage: build_sidecar.sh [OPTIONS]

Options:
  --arch <sm80|sm86|sm89|sm90|sm100|sm103|sm120|sm121|89>   Target SM architecture (default: 89)
  --out <PATH>                                              Output shared library path
  --cozy-runtime-dir <DIR>                                  Optional path to cozy-runtime repo or kernels/csrc (or COZY_RUNTIME_DIR)
  --cutlass-dir <DIR>                                       Optional path to CUTLASS repo (or CUTLASS_DIR)
  --comfy-kitchen-dir <DIR>                                 Optional path to Comfy-Org/comfy-kitchen v0.2.44 (or COMFY_KITCHEN_DIR)
  --fetch-comfy-kitchen                                     Clone/cache pinned comfy-kitchen v0.2.44 (ab8e3cb365) if not found locally
  --nvcc <PATH>                                             nvcc binary (default: nvcc)
  -h, --help                                                Show this help

Environment variables:
  NVCC_EXTRA_FLAGS                                          Optional extra nvcc flags (e.g. '--ptxas-options=-v')
  COMFY_KITCHEN_AUTO_CLONE=1                                Same as --fetch-comfy-kitchen
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            ARCH="${2#sm}"
            ARCH="${ARCH#sm_}"
            shift 2
            ;;
        --out)
            OUT_PATH="$2"
            shift 2
            ;;
        --cozy-runtime-dir)
            COZY_RUNTIME_DIR="$2"
            shift 2
            ;;
        --cutlass-dir)
            CUTLASS_DIR="$2"
            shift 2
            ;;
        --comfy-kitchen-dir)
            COMFY_KITCHEN_DIR="$2"
            shift 2
            ;;
        --fetch-comfy-kitchen)
            COMFY_KITCHEN_AUTO_CLONE="1"
            shift
            ;;
        --nvcc)
            NVCC="$2"
            shift 2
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

ARCH="${ARCH#sm}"
ARCH="${ARCH#sm_}"
case "${ARCH}" in
    80|86|89|90|100|103|120|121) ;;
    *)
        echo "error: unsupported SM architecture '${ARCH}' (expected 80|86|89|90|100|103|120|121)" >&2
        exit 2
        ;;
esac

if [[ -z "${OUT_PATH}" ]]; then
    OUT_PATH="${SCRIPT_DIR}/../target/libstrassen_kernels_sm${ARCH}.so"
fi

if ! command -v "${NVCC}" >/dev/null 2>&1; then
    echo "error: '${NVCC}' not found in PATH; install CUDA Toolkit or pass --nvcc <path>" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PATH}")"
BUILD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/strassen-kernels-sm${ARCH}.XXXXXX")"
trap 'rm -rf "${BUILD_TMP}"' EXIT

COMMON_FLAGS=(
    "-arch=sm_${ARCH}"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC"
)
COMMON_CXX20_FLAGS=(
    "-arch=sm_${ARCH}"
    "-std=c++20"
    "-O3"
    "-Xcompiler" "-fPIC"
)
COMMON_A_FLAGS=(
    "-gencode=arch=compute_${ARCH}a,code=sm_${ARCH}a"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC"
)
if [[ -n "${NVCC_EXTRA_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_NVCC_ARR=(${NVCC_EXTRA_FLAGS})
    COMMON_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
    COMMON_A_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
fi

# Auto-discover pinned `Comfy-Org/comfy-kitchen` checkout (or optionally clone when requested).
if [[ -z "${COMFY_KITCHEN_DIR}" ]]; then
    for candidate in \
        "${REPO_ROOT}/third_party/comfy-kitchen" \
        "/tmp/comfy-kitchen-0244" \
        "/opt/comfy-kitchen"; do
        if [[ -f "${candidate}/comfy_kitchen/backends/cuda/ops/na3d.cu" ]]; then
            COMFY_KITCHEN_DIR="${candidate}"
            break
        fi
    done
fi
if [[ -z "${COMFY_KITCHEN_DIR}" && "${COMFY_KITCHEN_AUTO_CLONE}" == "1" ]]; then
    CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/strassen/comfy-kitchen-${COMFY_KITCHEN_PINNED_REF:0:10}"
    if [[ ! -f "${CACHE_DIR}/comfy_kitchen/backends/cuda/ops/na3d.cu" ]]; then
        echo "[strassen-kernels] fetching Comfy-Org/comfy-kitchen@${COMFY_KITCHEN_PINNED_REF} into ${CACHE_DIR}..."
        mkdir -p "$(dirname "${CACHE_DIR}")"
        rm -rf "${CACHE_DIR}"
        git clone --filter=blob:none --no-checkout https://github.com/Comfy-Org/comfy-kitchen.git "${CACHE_DIR}"
        git -C "${CACHE_DIR}" fetch --depth 1 origin "${COMFY_KITCHEN_PINNED_REF}"
        git -C "${CACHE_DIR}" checkout "${COMFY_KITCHEN_PINNED_REF}"
    fi
    COMFY_KITCHEN_DIR="${CACHE_DIR}"
fi

KITCHEN_CUDA=""
HAVE_COMFY_KITCHEN_NA3D="0"
HAVE_COMFY_KITCHEN_SAGE_SOL="0"
HAVE_QUANT_V_INT8="0"
if [[ -n "${COMFY_KITCHEN_DIR}" && -d "${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda" ]]; then
    KITCHEN_CUDA="${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda"
    if [[ -f "${KITCHEN_CUDA}/ops/na3d.cu" ]]; then
        HAVE_COMFY_KITCHEN_NA3D="1"
    fi
    if [[ "${ARCH}" != "103" \
        && -f "${KITCHEN_CUDA}/sage_attention/sol_attn.cu" \
        && -f "${KITCHEN_CUDA}/sage_attention/sol_attn_exact.cu" \
        && -f "${KITCHEN_CUDA}/sage_attention/sage_attn_launcher.cu" \
        && -f "${KITCHEN_CUDA}/sage_attention/quant_qk_int8.cu" \
        && -f "${KITCHEN_CUDA}/sage_attention/quant_v_int8.cu" ]]; then
        HAVE_COMFY_KITCHEN_SAGE_SOL="1"
    fi
fi

OBJS=()

echo "[strassen-kernels] compiling strassen_elementwise.cu for sm_${ARCH} (exact IEEE fp32 reductions)..."
"${NVCC}" "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_elementwise.cu" \
    -o "${BUILD_TMP}/strassen_elementwise.o"
OBJS+=("${BUILD_TMP}/strassen_elementwise.o")

if [[ -f "${CSRC_DIR}/strassen_cudnn.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_cudnn.cu (runtime dlopen libcudnn.so.9 SDPA + Conv2d)..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_cudnn.cu" \
        -o "${BUILD_TMP}/strassen_cudnn.o"
    OBJS+=("${BUILD_TMP}/strassen_cudnn.o")
fi

echo "[strassen-kernels] compiling strassen_conv_vae.cu for sm_${ARCH} (Conv2d/GroupNorm/GEGLU/VAE)..."
"${NVCC}" "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_conv_vae.cu" \
    -o "${BUILD_TMP}/strassen_conv_vae.o"
OBJS+=("${BUILD_TMP}/strassen_conv_vae.o")

echo "[strassen-kernels] compiling strassen_vae_3d.cu for sm_${ARCH} (4-for-1 H3 3D Video/2D ViT VAE, exact IEEE fp32)..."
"${NVCC}" "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_vae_3d.cu" \
    -o "${BUILD_TMP}/strassen_vae_3d.o"
OBJS+=("${BUILD_TMP}/strassen_vae_3d.o")

echo "[strassen-kernels] compiling strassen_audio_f32.cu for sm_${ARCH} (strict-FP32 Audio VAE/Vocoder, exact IEEE fp32)..."
"${NVCC}" "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_audio_f32.cu" \
    -o "${BUILD_TMP}/strassen_audio_f32.o"
OBJS+=("${BUILD_TMP}/strassen_audio_f32.o")

if [[ -f "${CSRC_DIR}/strassen_nvfp4.cu" ]]; then
    if [[ "${ARCH}" == "100" || "${ARCH}" == "103" || "${ARCH}" == "120" || "${ARCH}" == "121" ]]; then
        echo "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${ARCH}a (hardware Blackwell block-scaled NVFP4 GEMM/GEMV)..."
        "${NVCC}" "${COMMON_A_FLAGS[@]}" \
            -c "${CSRC_DIR}/strassen_nvfp4.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4.o"
    else
        echo "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${ARCH} (plain block-scaled NVFP4 GEMM/GEMV fallback)..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            -c "${CSRC_DIR}/strassen_nvfp4.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4.o"
    fi
    OBJS+=("${BUILD_TMP}/strassen_nvfp4.o")
fi

if [[ -f "${CSRC_DIR}/strassen_moe.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_moe.cu for sm_${ARCH} (GPU-native MoE Top-K, stable permute & Grouped GEMM)..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_moe.cu" \
        -o "${BUILD_TMP}/strassen_moe.o"
    OBJS+=("${BUILD_TMP}/strassen_moe.o")
fi

if [[ -f "${CSRC_DIR}/strassen_fused_blocks.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_fused_blocks.cu for sm_${ARCH} (CUDA C++20 cr-369/cr-370 fused QKV+RoPE & Residual+RMSNorm+AdaLN, exact IEEE fp32 — NO --use_fast_math)..."
    "${NVCC}" "${COMMON_CXX20_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_fused_blocks.cu" \
        -o "${BUILD_TMP}/strassen_fused_blocks.o"
    OBJS+=("${BUILD_TMP}/strassen_fused_blocks.o")
fi

if [[ -d "${CSRC_DIR}/attn" ]]; then
    echo "[strassen-kernels] compiling attn/{quant_prep,sol_route,sol_approx_merge_tc,attn_int8_sm80,attn_wgmma_sm90,attn_tcgen05_sm100}.cu for sm_${ARCH} (Class-A/B/C quantized & Sol block-sparse attention, exact IEEE fp32 — NO --use_fast_math)..."
    ATTN_SM80_EXTRA_FLAGS=()
    if [[ "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ]]; then
        ATTN_SM80_EXTRA_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
    fi
    for attn_unit in quant_prep sol_route sol_approx_merge_tc attn_int8_sm80; do
        UNIT_EXTRA=()
        if [[ "${attn_unit}" == "attn_int8_sm80" && "${#ATTN_SM80_EXTRA_FLAGS[@]}" -gt 0 ]]; then
            UNIT_EXTRA=("${ATTN_SM80_EXTRA_FLAGS[@]}")
        fi
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            "${UNIT_EXTRA[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/${attn_unit}.cu" \
            -o "${BUILD_TMP}/attn_${attn_unit}.o"
        OBJS+=("${BUILD_TMP}/attn_${attn_unit}.o")
    done

    if [[ "${ARCH}" == "90" ]]; then
        "${NVCC}" "${COMMON_A_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_wgmma_sm90.cu" \
            -o "${BUILD_TMP}/attn_wgmma_sm90.o"
    else
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_wgmma_sm90.cu" \
            -o "${BUILD_TMP}/attn_wgmma_sm90.o"
    fi
    OBJS+=("${BUILD_TMP}/attn_wgmma_sm90.o")

    if [[ "${ARCH}" == "100" || "${ARCH}" == "103" ]]; then
        "${NVCC}" "${COMMON_A_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_tcgen05_sm100.cu" \
            -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
    else
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_tcgen05_sm100.cu" \
            -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
    fi
    OBJS+=("${BUILD_TMP}/attn_tcgen05_sm100.o")
fi

# Compile pure-CUDA upstream `Comfy-Org/comfy-kitchen` kernels (zero Python, zero PyTorch):
# - `ops/na3d.cu` (fused 3D neighborhood & RelayVSR window/local GQA attention, all SMs)
# - `sage_attention/{sol_attn*,quant_qk_int8,quant_v_int8,sage_attn_launcher}.cu` (INT8 dense & Sol, non-sm103)
if [[ -n "${KITCHEN_CUDA}" && ( "${HAVE_COMFY_KITCHEN_NA3D}" == "1" || "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ) ]]; then
    KITCHEN_NVCC_FLAGS=(
        "--use_fast_math"
        "--expt-relaxed-constexpr"
        "--expt-extended-lambda"
        "-U__CUDA_NO_HALF_OPERATORS__"
        "-U__CUDA_NO_HALF_CONVERSIONS__"
        "-U__CUDA_NO_BFLOAT16_OPERATORS__"
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"
        "-U__CUDA_NO_BFLOAT162_OPERATORS__"
        "-U__CUDA_NO_BFLOAT162_CONVERSIONS__"
        "-I${KITCHEN_CUDA}"
        "-I${KITCHEN_CUDA}/sage_attention"
    )
    KITCHEN_SHIM_FLAGS=()

    if [[ "${HAVE_COMFY_KITCHEN_NA3D}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/na3d.cu (RelayVSR window_attention + na3d, COMFY_KITCHEN=${COMFY_KITCHEN_DIR}) for sm_${ARCH}..."
        "${NVCC}" "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/na3d.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_na3d.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_na3d.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_NA3D")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen sage_attention/{sol_attn*,quant_qk_int8,quant_v_int8,sage_attn_launcher}.cu for sm_${ARCH}..."
        for ck_sage_unit in \
            sol_attn \
            sol_attn_preprocess \
            sol_attn_producer \
            sol_attn_vtranspose \
            sol_attn_route \
            sol_attn_exact \
            sol_attn_token \
            quant_qk_int8 \
            quant_v_int8 \
            sage_attn_launcher; do
            "${NVCC}" "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/sage_attention/${ck_sage_unit}.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o")
        done
        HAVE_QUANT_V_INT8="1"
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
    fi

    if [[ -f "${CSRC_DIR}/strassen_comfy_kitchen_shim.cu" ]]; then
        echo "[strassen-kernels] compiling strassen_comfy_kitchen_shim.cu (${KITCHEN_SHIM_FLAGS[*]})..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            "${KITCHEN_SHIM_FLAGS[@]}" \
            -c "${CSRC_DIR}/strassen_comfy_kitchen_shim.cu" \
            -o "${BUILD_TMP}/strassen_comfy_kitchen_shim.o"
        OBJS+=("${BUILD_TMP}/strassen_comfy_kitchen_shim.o")
    fi
fi

resolve_cozy_csrc() {
    local base="$1"
    if [[ -d "${base}/gemm" ]]; then
        printf '%s\n' "${base}"
    elif [[ -d "${base}/csrc/gemm" ]]; then
        printf '%s\n' "${base}/csrc"
    elif [[ -d "${base}/kernels/csrc/gemm" ]]; then
        printf '%s\n' "${base}/kernels/csrc"
    else
        return 1
    fi
}

COZY_CSRC=""
if [[ -n "${COZY_RUNTIME_DIR}" ]]; then
    if ! COZY_CSRC="$(resolve_cozy_csrc "${COZY_RUNTIME_DIR}")"; then
        echo "error: --cozy-runtime-dir '${COZY_RUNTIME_DIR}' does not contain kernels/csrc" >&2
        exit 1
    fi
fi

if [[ -n "${COZY_CSRC}" ]]; then
    COZY_KERNELS_ROOT="$(cd "${COZY_CSRC}/.." && pwd)"
    COZY_REPO_ROOT="$(cd "${COZY_KERNELS_ROOT}/.." && pwd)"

    # Auto-discover CUTLASS inside cozy-runtime build tree if not passed explicitly.
    if [[ -z "${CUTLASS_DIR}" ]]; then
        for candidate in \
            "${COZY_KERNELS_ROOT}/build/cutlass-"* \
            "${COZY_REPO_ROOT}/third_party/cutlass" \
            "/opt/cutlass" \
            "/usr/local/include"; do
            if [[ -f "${candidate}/include/cutlass/cutlass.h" ]]; then
                CUTLASS_DIR="${candidate}"
                break
            fi
        done
    fi

    SHIM_FLAGS=()

    echo "[strassen-kernels] compiling cozy-runtime gemm/rotate.cu (Prologue + FP8/INT8 quant + GEMV) for sm_${ARCH}..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -I"${COZY_CSRC}" \
        -I"${COZY_CSRC}/gemm" \
        -c "${COZY_CSRC}/gemm/rotate.cu" \
        -o "${BUILD_TMP}/rotate.o"
    OBJS+=("${BUILD_TMP}/rotate.o")

    # conv8.cu targets int8 mma.sync across sm_80..sm_121, excluding sm_103 (B300 lacks int8 MMA).
    if [[ "${ARCH}" != "103" && -f "${COZY_CSRC}/conv/conv8.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime conv/conv8.cu (NDHWC INT8 Conv3d) for sm_${ARCH}..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            --use_fast_math \
            --expt-relaxed-constexpr \
            -I"${COZY_CSRC}" \
            -I"${COZY_CSRC}/conv" \
            -c "${COZY_CSRC}/conv/conv8.cu" \
            -o "${BUILD_TMP}/conv8.o"
        OBJS+=("${BUILD_TMP}/conv8.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_CONV8")
    fi

    # svdq.cu targets Blackwell consumer/prosumer block-scaled FP4 MMA (`sm_120a`/`sm_121a`).
    if [[ ( "${ARCH}" == "120" || "${ARCH}" == "121" ) && -f "${COZY_CSRC}/gemm/svdq.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime gemm/svdq.cu (NVFP4 SVDQuant) for sm_${ARCH}a..."
        "${NVCC}" "${COMMON_A_FLAGS[@]}" \
            --expt-relaxed-constexpr \
            -I"${COZY_CSRC}" \
            -I"${COZY_CSRC}/gemm" \
            -c "${COZY_CSRC}/gemm/svdq.cu" \
            -o "${BUILD_TMP}/svdq.o"
        OBJS+=("${BUILD_TMP}/svdq.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_SVDQ")
    fi

    # w4a8.cu targets group-16 W4A8 ConvRot-256 mma.sync across sm_80..sm_121 (excluding sm_103).
    if [[ "${ARCH}" != "103" && -f "${COZY_CSRC}/gemm/w4a8.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime gemm/w4a8.cu (W4A8 ConvRot) for sm_${ARCH}..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            --expt-relaxed-constexpr \
            -I"${COZY_CSRC}" \
            -I"${COZY_CSRC}/gemm" \
            -c "${COZY_CSRC}/gemm/w4a8.cu" \
            -o "${BUILD_TMP}/w4a8.o"
        OBJS+=("${BUILD_TMP}/w4a8.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_W4A8")
    fi

    # attn4 targets Ampere/Ada INT4 QK^T attention (`sm_80`/`sm_86`/`sm_89`).
    # Requires explicit `COMFY_KITCHEN_DIR` providing `qk_int_sv_i8_cuda.cuh` and `quant_v_int8.cu`.
    if [[ ( "${ARCH}" == "80" || "${ARCH}" == "86" || "${ARCH}" == "89" ) \
        && -n "${COMFY_KITCHEN_DIR}" \
        && -f "${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda/sage_attention/qk_int_sv_i8_cuda.cuh" \
        && -f "${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda/sage_attention/quant_v_int8.cu" \
        && -f "${COZY_CSRC}/attn4/quant.cu" && -f "${COZY_CSRC}/attn4/fwd.cu" ]]; then
        KITCHEN_CUDA="${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda"
        echo "[strassen-kernels] compiling cozy-runtime attn4/{quant,fwd}.cu (INT4 QK^T attention, COMFY_KITCHEN=${COMFY_KITCHEN_DIR}) for sm_${ARCH}..."
        ATTN4_FLAGS=(
            "--use_fast_math"
            "--expt-relaxed-constexpr"
            "--expt-extended-lambda"
            "-I${COZY_CSRC}"
            "-I${COZY_CSRC}/attn4"
            "-I${KITCHEN_CUDA}/sage_attention"
            "-I${KITCHEN_CUDA}"
        )
        "${NVCC}" "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
            -c "${COZY_CSRC}/attn4/quant.cu" \
            -o "${BUILD_TMP}/attn4_quant.o"
        "${NVCC}" "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
            -c "${COZY_CSRC}/attn4/fwd.cu" \
            -o "${BUILD_TMP}/attn4_fwd.o"
        OBJS+=("${BUILD_TMP}/attn4_quant.o" "${BUILD_TMP}/attn4_fwd.o")
        if [[ "${HAVE_QUANT_V_INT8}" != "1" ]]; then
            "${NVCC}" "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/sage_attention/quant_v_int8.cu" \
                -o "${BUILD_TMP}/attn4_quant_v_int8.o"
            OBJS+=("${BUILD_TMP}/attn4_quant_v_int8.o")
            HAVE_QUANT_V_INT8="1"
        fi
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_ATTN4")
    fi

    if [[ -n "${CUTLASS_DIR}" && -f "${CUTLASS_DIR}/include/cutlass/cutlass.h" ]]; then
        CUTLASS_INCLUDES=(
            "-I${COZY_CSRC}"
            "-I${COZY_CSRC}/gemm"
            "-I${CUTLASS_DIR}/include"
            "-I${CUTLASS_DIR}/tools/util/include"
        )
        CUTLASS_GDC_FLAGS=(
            "--expt-relaxed-constexpr"
            "-DCUTLASS_ENABLE_GDC_FOR_SM90"
            "-DCUTLASS_ENABLE_GDC_FOR_SM100"
        )

        # SM80+ mma.sync INT8 GEMM (all arches with int8 MMA; skipped on B300 sm_103).
        if [[ "${ARCH}" != "103" && -f "${COZY_CSRC}/gemm/gemm_sm80.cu" ]]; then
            echo "[strassen-kernels] compiling cozy-runtime gemm/gemm_sm80.cu (int8.convrot mma.sync, CUTLASS=${CUTLASS_DIR})..."
            "${NVCC}" "${COMMON_FLAGS[@]}" \
                "${CUTLASS_GDC_FLAGS[@]}" \
                -DCOZY_MMA_SYNC \
                "${CUTLASS_INCLUDES[@]}" \
                -c "${COZY_CSRC}/gemm/gemm_sm80.cu" \
                -o "${BUILD_TMP}/gemm_sm80.o"
            OBJS+=("${BUILD_TMP}/gemm_sm80.o")
        else
            SHIM_FLAGS+=("-DSTRASSEN_NO_MMA_SYNC_GEMM")
        fi

        COZY_FAMILY_DEFINE=""
        case "${ARCH}" in
            90) COZY_FAMILY_DEFINE="COZY_WGMMA" ;;
            100|103) COZY_FAMILY_DEFINE="COZY_TCGEN05" ;;
            120|121) COZY_FAMILY_DEFINE="COZY_MMA_SYNC" ;;
        esac

        # TMA INT8 GEMM (`gemm_tma.cu`): sm_90a WGMMA, sm_100a tcgen05 (Linux only).
        if [[ ( "${ARCH}" == "90" || "${ARCH}" == "100" ) && -f "${COZY_CSRC}/gemm/gemm_tma.cu" ]]; then
            echo "[strassen-kernels] compiling cozy-runtime gemm/gemm_tma.cu (${COZY_FAMILY_DEFINE}) for sm_${ARCH}a..."
            "${NVCC}" "${COMMON_A_FLAGS[@]}" \
                "${CUTLASS_GDC_FLAGS[@]}" \
                "-D${COZY_FAMILY_DEFINE}" \
                "${CUTLASS_INCLUDES[@]}" \
                -c "${COZY_CSRC}/gemm/gemm_tma.cu" \
                -o "${BUILD_TMP}/gemm_tma.o"
            OBJS+=("${BUILD_TMP}/gemm_tma.o")
            SHIM_FLAGS+=("-DSTRASSEN_HAVE_TMA_GEMM")
        fi

        # FP8 rowwise GEMM (`gemm_fp8.cu`): sm_90a WGMMA, sm_100a/sm_103a tcgen05, sm_120a/sm_121a mma_sync (Linux only).
        if [[ -n "${COZY_FAMILY_DEFINE}" && -f "${COZY_CSRC}/gemm/gemm_fp8.cu" ]]; then
            echo "[strassen-kernels] compiling cozy-runtime gemm/gemm_fp8.cu (${COZY_FAMILY_DEFINE}) for sm_${ARCH}a..."
            "${NVCC}" "${COMMON_A_FLAGS[@]}" \
                "${CUTLASS_GDC_FLAGS[@]}" \
                "-D${COZY_FAMILY_DEFINE}" \
                "${CUTLASS_INCLUDES[@]}" \
                -c "${COZY_CSRC}/gemm/gemm_fp8.cu" \
                -o "${BUILD_TMP}/gemm_fp8.o"
            OBJS+=("${BUILD_TMP}/gemm_fp8.o")
            SHIM_FLAGS+=("-DSTRASSEN_HAVE_FP8_GEMM")
        fi

        if [[ -n "${COZY_FAMILY_DEFINE}" ]]; then
            SHIM_FLAGS+=("-D${COZY_FAMILY_DEFINE}")
        fi
    else
        echo "[strassen-kernels] warning: CUTLASS_DIR not found; skipping gemm_sm80.cu, gemm_tma.cu, and gemm_fp8.cu (pass --cutlass-dir <DIR> to enable CUTLASS GEMMs)" >&2
        SHIM_FLAGS+=("-DSTRASSEN_NO_MMA_SYNC_GEMM")
    fi

    echo "[strassen-kernels] compiling strassen_cozy_shim.cu (${SHIM_FLAGS[*]:-default})..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        "${SHIM_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${CSRC_DIR}/strassen_cozy_shim.cu" \
        -o "${BUILD_TMP}/strassen_cozy_shim.o"
    OBJS+=("${BUILD_TMP}/strassen_cozy_shim.o")
fi

echo "[strassen-kernels] linking ${OUT_PATH}..."
"${NVCC}" "-arch=sm_${ARCH}" --shared -Xcompiler -fPIC \
    "${OBJS[@]}" \
    -ldl \
    -o "${OUT_PATH}"

if [[ -d "${CSRC_DIR}/attn" ]] && command -v nm >/dev/null 2>&1; then
    EXPORTED_ATTN_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" { print $3 }')"
    EXPECTED_SYMS=(
        strassen_attn_workspace_bytes
        strassen_attn_fwd
        strassen_attn_sol_workspace_bytes
        strassen_attn_int8_dense_bf16
        strassen_attn_sol_bf16
    )
    if [[ "${HAVE_COMFY_KITCHEN_NA3D}" == "1" ]]; then
        EXPECTED_SYMS+=(strassen_window_attention_na3d strassen_na3d)
    fi
    if [[ "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ]]; then
        EXPECTED_SYMS+=(
            strassen_comfy_kitchen_sol_workspace_bytes
            strassen_comfy_kitchen_sol_bf16
            strassen_comfy_kitchen_sage_workspace_bytes
            strassen_comfy_kitchen_sage_int8_bf16
        )
    fi
    for sym in "${EXPECTED_SYMS[@]}"; do
        if ! printf '%s\n' "${EXPORTED_ATTN_SYMS}" | grep -qx "${sym}"; then
            echo "error: ${OUT_PATH} missing expected attention C-ABI symbol '${sym}'" >&2
            exit 1
        fi
    done
fi

if [[ -f "${CSRC_DIR}/strassen_fused_blocks.cu" ]] && command -v nm >/dev/null 2>&1; then
    EXPORTED_FUSED_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" { print $3 }')"
    for sym in \
        strassen_fused_blocks_workspace_bytes \
        strassen_fused_qkv_norm_rope_bf16 \
        strassen_fused_qkv_norm_rope_quant_int8 \
        strassen_fused_residual_rmsnorm_adaln_bf16 \
        strassen_fused_residual_rmsnorm_adaln_fp8; do
        if ! printf '%s\n' "${EXPORTED_FUSED_SYMS}" | grep -qx "${sym}"; then
            echo "error: ${OUT_PATH} missing expected fused-blocks C-ABI symbol '${sym}'" >&2
            exit 1
        fi
    done
fi

if command -v nm >/dev/null 2>&1; then
    EXPORTED_KERNEL_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" && ($3 ~ /^strassen_/ || $3 ~ /^cozy_/) { print $3 }' | sort -u)"
    printf '%s\n' "${EXPORTED_KERNEL_SYMS}" > "${OUT_PATH}.kernels.txt"
    echo "[strassen-kernels] recorded $(printf '%s\n' "${EXPORTED_KERNEL_SYMS}" | grep -c . || true) exported kernel symbols in ${OUT_PATH}.kernels.txt"
fi

ls -lh "${OUT_PATH}"
echo "[strassen-kernels] built sidecar successfully: ${OUT_PATH}"
