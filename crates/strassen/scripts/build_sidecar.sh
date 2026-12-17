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
# - Optional `cozy-runtime/kernels/csrc/` quantized/TMA/VAE units (`rms_rope`, `rotate`,
#   `gemm_sm80`, `gemm_tma`, `gemm_fp8`, `svdq`, `conv8`) are compiled with `-O3 -Xcompiler -fPIC`
#   for the target SM and linked into the same sidecar `.so` when `COZY_RUNTIME_DIR` or
#   `COZY_RUNTIME_KERNELS` is set.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="$(cd "${SCRIPT_DIR}/../csrc" && pwd)"

ARCH="${STRASSEN_SM_ARCH:-89}"
OUT_PATH=""
NVCC="${NVCC:-nvcc}"
COZY_RUNTIME_DIR="${COZY_RUNTIME_DIR:-}"
COZY_RUNTIME_KERNELS="${COZY_RUNTIME_KERNELS:-}"
CUTLASS_DIR="${CUTLASS_DIR:-${CUTLASS:-}}"
COMFY_KITCHEN_DIR="${COMFY_KITCHEN_DIR:-}"
SAGE3_DIR="${SAGE3_DIR:-}"
SAGE3_GEN_DIR="${SAGE3_GEN_DIR:-}"
ENABLE_COZY_KERNELS="${STRASSEN_INCLUDE_COZY_KERNELS:-auto}"

usage() {
    cat <<'EOF'
Usage: build_sidecar.sh [OPTIONS]

Options:
  --arch <sm80|sm86|sm89|sm90|sm100|sm103|sm120|sm121|89>   Target SM architecture (default: 89)
  --out <PATH>                                              Output shared library path
  --cozy-runtime-dir <DIR>                                  Optional path to cozy-runtime repo or kernels/csrc
  --cutlass-dir <DIR>                                       Optional path to CUTLASS repo (needed for gemm_sm80/gemm_tma/gemm_fp8)
  --nvcc <PATH>                                             nvcc binary (default: nvcc)
  -h, --help                                                Show this help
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
COMMON_A_FLAGS=(
    "-gencode=arch=compute_${ARCH}a,code=sm_${ARCH}a"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC"
)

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
    echo "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${ARCH} (plain block-scaled NVFP4 GEMM/GEMV)..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_nvfp4.cu" \
        -o "${BUILD_TMP}/strassen_nvfp4.o"
    OBJS+=("${BUILD_TMP}/strassen_nvfp4.o")
fi

if [[ -f "${CSRC_DIR}/strassen_moe.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_moe.cu for sm_${ARCH} (GPU-native MoE Top-K, stable permute & Grouped GEMM)..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_moe.cu" \
        -o "${BUILD_TMP}/strassen_moe.o"
    OBJS+=("${BUILD_TMP}/strassen_moe.o")
fi

if [[ -d "${CSRC_DIR}/attn" ]]; then
    echo "[strassen-kernels] compiling attn/{quant_prep,sol_route,sol_approx_merge_tc,attn_int8_sm80,attn_wgmma_sm90,attn_tcgen05_sm100}.cu for sm_${ARCH} (Class-A/B/C quantized & Sol block-sparse attention, exact IEEE fp32 — NO --use_fast_math)..."
    for attn_unit in quant_prep sol_route sol_approx_merge_tc attn_int8_sm80; do
        "${NVCC}" "${COMMON_FLAGS[@]}" \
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
if [[ "${ENABLE_COZY_KERNELS}" != "0" ]]; then
    if [[ -n "${COZY_RUNTIME_DIR}" ]]; then
        if ! COZY_CSRC="$(resolve_cozy_csrc "${COZY_RUNTIME_DIR}")"; then
            echo "error: COZY_RUNTIME_DIR='${COZY_RUNTIME_DIR}' does not contain kernels/csrc" >&2
            exit 1
        fi
    elif [[ -n "${COZY_RUNTIME_KERNELS}" ]]; then
        if ! COZY_CSRC="$(resolve_cozy_csrc "${COZY_RUNTIME_KERNELS}")"; then
            echo "error: COZY_RUNTIME_KERNELS='${COZY_RUNTIME_KERNELS}' does not contain gemm/ kernel sources" >&2
            exit 1
        fi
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

    if [[ -f "${COZY_CSRC}/norm/rms_rope.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime norm/rms_rope.cu for sm_${ARCH}..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            --expt-extended-lambda \
            --use_fast_math \
            -I"${COZY_CSRC}" \
            -c "${COZY_CSRC}/norm/rms_rope.cu" \
            -o "${BUILD_TMP}/rms_rope.o"
        OBJS+=("${BUILD_TMP}/rms_rope.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_RMS_ROPE")
    fi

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
        echo "[strassen-kernels] compiling cozy-runtime attn4/{quant,fwd}.cu + quant_v_int8.cu (INT4 QK^T attention, COMFY_KITCHEN=${COMFY_KITCHEN_DIR}) for sm_${ARCH}..."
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
        "${NVCC}" "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/sage_attention/quant_v_int8.cu" \
            -o "${BUILD_TMP}/attn4_quant_v_int8.o"
        OBJS+=("${BUILD_TMP}/attn4_quant.o" "${BUILD_TMP}/attn4_fwd.o" "${BUILD_TMP}/attn4_quant_v_int8.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_ATTN4")
    fi

    # sage3 targets Blackwell consumer/prosumer NVFP4 attention (`sm_120a`/`sm_121a`, per_block_mean forced false).
    # Requires explicit `SAGE3_DIR`, `CUTLASS_DIR`, and `SAGE3_GEN_DIR/quant_kernels.cuh` + C++20.
    if [[ ( "${ARCH}" == "120" || "${ARCH}" == "121" ) \
        && -n "${SAGE3_DIR}" && -d "${SAGE3_DIR}/blackwell" \
        && -n "${CUTLASS_DIR}" && -f "${CUTLASS_DIR}/include/cutlass/cutlass.h" \
        && -n "${SAGE3_GEN_DIR}" && -f "${SAGE3_GEN_DIR}/quant_kernels.cuh" \
        && -f "${COZY_CSRC}/sage3/quant.cu" && -f "${COZY_CSRC}/sage3/fwd.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime sage3/{quant,fwd}.cu (Blackwell FP4 attention, C++20) for sm_${ARCH}a..."
        SAGE3_FLAGS=(
            "-gencode=arch=compute_${ARCH}a,code=sm_${ARCH}a"
            "-std=c++20"
            "-O3"
            "-Xcompiler" "-fPIC"
            "--use_fast_math"
            "--expt-relaxed-constexpr"
            "--expt-extended-lambda"
            "-D__CUDA_NO_HALF2_OPERATORS__"
            "-DCUTLASS_DEBUG_TRACE_LEVEL=0"
            "-DNDEBUG"
            "-DQBLKSIZE=128"
            "-DKBLKSIZE=128"
            "-DCTA256"
            "-DDQINRMEM"
            "-DEXECMODE=0"
            "-I${COZY_CSRC}/sage3/shim"
            "-I${COZY_CSRC}/sage3"
            "-I${COZY_CSRC}"
            "-I${SAGE3_DIR}/blackwell"
            "-I${SAGE3_DIR}/quantization"
            "-I${SAGE3_DIR}"
            "-I${SAGE3_GEN_DIR}"
            "-I${CUTLASS_DIR}/include"
            "-I${CUTLASS_DIR}/tools/util/include"
        )
        "${NVCC}" "${SAGE3_FLAGS[@]}" \
            -c "${COZY_CSRC}/sage3/quant.cu" \
            -o "${BUILD_TMP}/sage3_quant.o"
        "${NVCC}" "${SAGE3_FLAGS[@]}" \
            -c "${COZY_CSRC}/sage3/fwd.cu" \
            -o "${BUILD_TMP}/sage3_fwd.o"
        OBJS+=("${BUILD_TMP}/sage3_quant.o" "${BUILD_TMP}/sage3_fwd.o")
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_SAGE3")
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
    for sym in \
        strassen_attn_workspace_bytes \
        strassen_attn_fwd \
        strassen_attn_sol_workspace_bytes \
        strassen_attn_int8_dense_bf16 \
        strassen_attn_sol_bf16 \
        strassen_sol_merge_prefix_keys_bf16 \
        strassen_sol_approx_merge_bf16 \
        strassen_attn_fp8_hadamard_quant_bf16; do
        if ! printf '%s\n' "${EXPORTED_ATTN_SYMS}" | grep -qx "${sym}"; then
            echo "error: ${OUT_PATH} missing expected attention C-ABI symbol '${sym}'" >&2
            exit 1
        fi
    done
fi

ls -lh "${OUT_PATH}"
echo "[strassen-kernels] built sidecar successfully: ${OUT_PATH}"
