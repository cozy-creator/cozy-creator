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
CHECK_SPILLS="${STRASSEN_CHECK_SPILLS:-0}"
SPILL_ALLOWLIST="${STRASSEN_SPILL_ALLOWLIST:-}"
BUILD_JOBS="${STRASSEN_BUILD_JOBS:-}"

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
  --check-spills                                            Add --ptxas-options=-v and enforce scripts/ci/check-kernel-spills.sh (Rule 17)
  --spill-allowlist <FILE>                                  Optional allowlist file passed to check-kernel-spills.sh
  --nvcc <PATH>                                             nvcc binary (default: nvcc)
  --jobs <N>                                                Max concurrent nvcc -c jobs (default: min(nproc, 4); or STRASSEN_BUILD_JOBS)
  -h, --help                                                Show this help

Environment variables:
  NVCC_EXTRA_FLAGS                                          Optional extra nvcc flags (e.g. '--ptxas-options=-v')
  COMFY_KITCHEN_AUTO_CLONE=1                                Same as --fetch-comfy-kitchen
  STRASSEN_CHECK_SPILLS=1                                   Same as --check-spills
  STRASSEN_SPILL_ALLOWLIST=<FILE>                           Same as --spill-allowlist
  STRASSEN_BUILD_JOBS=<N>                                   Same as --jobs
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
        --check-spills)
            CHECK_SPILLS="1"
            shift
            ;;
        --spill-allowlist)
            SPILL_ALLOWLIST="$2"
            shift 2
            ;;
        --nvcc)
            NVCC="$2"
            shift 2
            ;;
        --jobs)
            BUILD_JOBS="$2"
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

NVCC_LAUNCHER=()
if command -v ccache >/dev/null 2>&1; then
    NVCC_LAUNCHER=(ccache)
    export CCACHE_BASEDIR="${CCACHE_BASEDIR:-${REPO_ROOT}}"
    export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-1}"
    echo "[strassen-kernels] using ccache launcher (CCACHE_BASEDIR=${CCACHE_BASEDIR})"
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
    COMMON_CXX20_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
    COMMON_A_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
fi
if [[ "${CHECK_SPILLS}" == "1" ]]; then
    if [[ " ${NVCC_EXTRA_FLAGS:-} " != *" --ptxas-options=-v "* ]]; then
        COMMON_FLAGS+=("--ptxas-options=-v")
        COMMON_CXX20_FLAGS+=("--ptxas-options=-v")
        COMMON_A_FLAGS+=("--ptxas-options=-v")
    fi
fi

if [[ -z "${BUILD_JOBS}" ]]; then
    detected_cpus="$(nproc 2>/dev/null || echo 2)"
    if [[ "${detected_cpus}" -gt 4 ]]; then
        BUILD_JOBS=4
    else
        BUILD_JOBS="${detected_cpus}"
    fi
fi
if ! [[ "${BUILD_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: invalid --jobs / STRASSEN_BUILD_JOBS value '${BUILD_JOBS}' (expected positive integer)" >&2
    exit 2
fi

PTXAS_LOG="${BUILD_TMP}/ptxas.log"
: > "${PTXAS_LOG}"
UNIT_PIDS=()
UNIT_LOGS=()
UNIT_DONE=()
UNIT_DESCS=()
UNIT_IDX=0

run_nvcc() {
    if [[ "${BUILD_JOBS}" -le 1 ]]; then
        if [[ "${CHECK_SPILLS}" == "1" ]]; then
            ${NVCC_LAUNCHER[@]+"${NVCC_LAUNCHER[@]}"} "${NVCC}" "$@" 2>&1 | tee -a "${PTXAS_LOG}"
        else
            ${NVCC_LAUNCHER[@]+"${NVCC_LAUNCHER[@]}"} "${NVCC}" "$@"
        fi
        return 0
    fi
    while :; do
        local active=0 i
        for i in "${!UNIT_DONE[@]}"; do
            if [[ ! -f "${UNIT_DONE[$i]}" ]]; then
                active=$((active + 1))
            fi
        done
        if [[ "${active}" -lt "${BUILD_JOBS}" ]]; then
            break
        fi
        sleep 0.2
    done
    local idx="${UNIT_IDX}"
    UNIT_IDX=$((UNIT_IDX + 1))
    local log="${BUILD_TMP}/unit_${idx}.log"
    local done_f="${BUILD_TMP}/unit_${idx}.done"
    UNIT_LOGS+=("${log}")
    UNIT_DONE+=("${done_f}")
    UNIT_DESCS+=("$*")
    (
        rc=0
        ${NVCC_LAUNCHER[@]+"${NVCC_LAUNCHER[@]}"} "${NVCC}" "$@" >"${log}" 2>&1 || rc=$?
        printf '%d\n' "${rc}" >"${done_f}.tmp"
        mv "${done_f}.tmp" "${done_f}"
        exit "${rc}"
    ) &
    UNIT_PIDS+=("$!")
}

wait_all_nvcc() {
    if [[ "${BUILD_JOBS}" -le 1 ]]; then
        return 0
    fi
    local failed=0 i rc
    for i in "${!UNIT_PIDS[@]}"; do
        rc=0
        wait "${UNIT_PIDS[$i]}" || rc=$?
        if [[ -s "${UNIT_LOGS[$i]}" ]]; then
            cat "${UNIT_LOGS[$i]}"
            if [[ "${CHECK_SPILLS}" == "1" ]]; then
                cat "${UNIT_LOGS[$i]}" >> "${PTXAS_LOG}"
            fi
        fi
        if [[ "${rc}" -ne 0 ]]; then
            echo "error: nvcc failed (exit ${rc}): ${NVCC} ${UNIT_DESCS[$i]}" >&2
            failed=1
        fi
    done
    if [[ "${failed}" -ne 0 ]]; then
        exit 1
    fi
}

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
COZY_KERNELS_ROOT=""
COZY_REPO_ROOT=""
if [[ -n "${COZY_RUNTIME_DIR}" ]]; then
    if ! COZY_CSRC="$(resolve_cozy_csrc "${COZY_RUNTIME_DIR}")"; then
        echo "error: --cozy-runtime-dir '${COZY_RUNTIME_DIR}' does not contain kernels/csrc" >&2
        exit 1
    fi
    COZY_KERNELS_ROOT="$(cd "${COZY_CSRC}/.." && pwd)"
    COZY_REPO_ROOT="$(cd "${COZY_KERNELS_ROOT}/.." && pwd)"
fi

# Auto-discover CUTLASS early so both comfy-kitchen CUTLASS ops and cozy-runtime GEMMs share it.
if [[ -z "${CUTLASS_DIR}" ]]; then
    CUTLASS_CANDIDATES=("${REPO_ROOT}/third_party/cutlass")
    if [[ -n "${COZY_KERNELS_ROOT}" ]]; then
        for c in "${COZY_KERNELS_ROOT}/build/cutlass-"*; do
            [[ -d "${c}" ]] && CUTLASS_CANDIDATES+=("${c}")
        done
    fi
    if [[ -n "${COZY_REPO_ROOT}" ]]; then
        CUTLASS_CANDIDATES+=("${COZY_REPO_ROOT}/third_party/cutlass")
    fi
    CUTLASS_CANDIDATES+=("/opt/cutlass" "/usr/local/include")
    for candidate in "${CUTLASS_CANDIDATES[@]}"; do
        if [[ -f "${candidate}/include/cutlass/cutlass.h" ]]; then
            CUTLASS_DIR="${candidate}"
            break
        fi
    done
fi
HAVE_CUTLASS="0"
if [[ -n "${CUTLASS_DIR}" && -f "${CUTLASS_DIR}/include/cutlass/cutlass.h" ]]; then
    HAVE_CUTLASS="1"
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
HAVE_COMFY_KITCHEN_ADALN="0"
HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D="0"
HAVE_COMFY_KITCHEN_CUTLASS_CONV3D="0"
HAVE_COMFY_KITCHEN_CUTLASS_INT8="0"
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
    if [[ -f "${KITCHEN_CUDA}/ops/adaln.cu" ]]; then
        HAVE_COMFY_KITCHEN_ADALN="1"
    fi
    if [[ -f "${KITCHEN_CUDA}/ops/group_norm_pad3d.cu" \
        && -f "${KITCHEN_CUDA}/group_norm_config.h" ]]; then
        HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D="1"
    fi
    if [[ "${HAVE_CUTLASS}" == "1" \
        && -f "${KITCHEN_CUDA}/ops/cutlass_conv3d_fp16.cu" ]]; then
        HAVE_COMFY_KITCHEN_CUTLASS_CONV3D="1"
    fi
    if [[ "${ARCH}" != "103" && "${HAVE_CUTLASS}" == "1" \
        && -f "${KITCHEN_CUDA}/ops/cutlass_gemm_int8.cu" ]]; then
        HAVE_COMFY_KITCHEN_CUTLASS_INT8="1"
    fi
fi

OBJS=()

echo "[strassen-kernels] compiling strassen_elementwise.cu for sm_${ARCH} (exact IEEE fp32 reductions)..."
run_nvcc "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_elementwise.cu" \
    -o "${BUILD_TMP}/strassen_elementwise.o"
OBJS+=("${BUILD_TMP}/strassen_elementwise.o")

if [[ -f "${CSRC_DIR}/strassen_cudnn.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_cudnn.cu (runtime dlopen libcudnn.so.9 SDPA + Conv2d)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_cudnn.cu" \
        -o "${BUILD_TMP}/strassen_cudnn.o"
    OBJS+=("${BUILD_TMP}/strassen_cudnn.o")
fi

echo "[strassen-kernels] compiling strassen_conv_vae.cu for sm_${ARCH} (Conv2d/GroupNorm/GEGLU/VAE)..."
run_nvcc "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_conv_vae.cu" \
    -o "${BUILD_TMP}/strassen_conv_vae.o"
OBJS+=("${BUILD_TMP}/strassen_conv_vae.o")

echo "[strassen-kernels] compiling strassen_vae_3d.cu for sm_${ARCH} (4-for-1 H3 3D Video/2D ViT VAE, exact IEEE fp32)..."
run_nvcc "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_vae_3d.cu" \
    -o "${BUILD_TMP}/strassen_vae_3d.o"
OBJS+=("${BUILD_TMP}/strassen_vae_3d.o")

echo "[strassen-kernels] compiling strassen_audio_f32.cu for sm_${ARCH} (strict-FP32 Audio VAE/Vocoder, exact IEEE fp32)..."
run_nvcc "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/strassen_audio_f32.cu" \
    -o "${BUILD_TMP}/strassen_audio_f32.o"
OBJS+=("${BUILD_TMP}/strassen_audio_f32.o")

if [[ -f "${CSRC_DIR}/strassen_nvfp4.cu" ]]; then
    if [[ "${ARCH}" == "100" || "${ARCH}" == "103" || "${ARCH}" == "120" || "${ARCH}" == "121" ]]; then
        echo "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${ARCH}a (hardware Blackwell block-scaled NVFP4 GEMM/GEMV)..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            -c "${CSRC_DIR}/strassen_nvfp4.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4.o"
    else
        echo "[strassen-kernels] compiling strassen_nvfp4.cu for sm_${ARCH} (plain block-scaled NVFP4 GEMM/GEMV fallback)..."
        run_nvcc "${COMMON_FLAGS[@]}" \
            -c "${CSRC_DIR}/strassen_nvfp4.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4.o"
    fi
    OBJS+=("${BUILD_TMP}/strassen_nvfp4.o")
fi

if [[ -f "${CSRC_DIR}/strassen_nvfp4_sm100.cu" ]]; then
    if [[ ( "${ARCH}" == "100" || "${ARCH}" == "103" ) && "${HAVE_CUTLASS}" == "1" ]]; then
        echo "[strassen-kernels] compiling strassen_nvfp4_sm100.cu for sm_${ARCH}a (CUTLASS v4.9.0 tcgen05 NVFP4 GEMM, CUTLASS=${CUTLASS_DIR})..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            --expt-relaxed-constexpr \
            -DSTRASSEN_NVFP4_SM100_ENABLE \
            -DCUTLASS_ENABLE_GDC_FOR_SM100 \
            -I"${CUTLASS_DIR}/include" \
            -I"${CUTLASS_DIR}/tools/util/include" \
            -c "${CSRC_DIR}/strassen_nvfp4_sm100.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4_sm100.o"
    else
        echo "[strassen-kernels] compiling strassen_nvfp4_sm100.cu for sm_${ARCH} (cudaErrorNotSupported stub; sm_100a/sm_103a + CUTLASS_DIR required for tcgen05 NVFP4)..."
        run_nvcc "${COMMON_FLAGS[@]}" \
            -DSTRASSEN_NVFP4_SM100_STUB \
            -c "${CSRC_DIR}/strassen_nvfp4_sm100.cu" \
            -o "${BUILD_TMP}/strassen_nvfp4_sm100.o"
    fi
    OBJS+=("${BUILD_TMP}/strassen_nvfp4_sm100.o")
fi

if [[ -f "${CSRC_DIR}/strassen_moe.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_moe.cu for sm_${ARCH} (GPU-native MoE Top-K, stable permute & 3-stage pipelined Grouped GEMM / SwiGLU)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_moe.cu" \
        -o "${BUILD_TMP}/strassen_moe.o"
    OBJS+=("${BUILD_TMP}/strassen_moe.o")
fi

if [[ -f "${CSRC_DIR}/strassen_lora_bake.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_lora_bake.cu for sm_${ARCH} (CUDA C++20 Quantized-Lane LoRA/LoKr Baking, exact IEEE fp32)..."
    run_nvcc "${COMMON_CXX20_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_lora_bake.cu" \
        -o "${BUILD_TMP}/strassen_lora_bake.o"
    OBJS+=("${BUILD_TMP}/strassen_lora_bake.o")
fi

if [[ -f "${CSRC_DIR}/strassen_fused_blocks.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_fused_blocks.cu for sm_${ARCH} (CUDA C++20 cr-369/cr-370 fused QKV+RoPE & Residual+RMSNorm+AdaLN, exact IEEE fp32 — NO --use_fast_math)..."
    run_nvcc "${COMMON_CXX20_FLAGS[@]}" \
        -c "${CSRC_DIR}/strassen_fused_blocks.cu" \
        -o "${BUILD_TMP}/strassen_fused_blocks.o"
    OBJS+=("${BUILD_TMP}/strassen_fused_blocks.o")
fi

HAVE_STRASSEN_CUTLASS_EVT_SM120="0"
if [[ ( "${ARCH}" == "120" || "${ARCH}" == "121" ) && "${HAVE_CUTLASS}" == "1" \
    && -f "${CSRC_DIR}/strassen_cutlass_evt_sm120.cu" ]]; then
    echo "[strassen-kernels] compiling strassen_cutlass_evt_sm120.cu (CUTLASS 4.x sm_${ARCH}a FP8 GEMM + Fused Residual/Gate EVT, CUTLASS=${CUTLASS_DIR})..."
    run_nvcc "${COMMON_A_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -DCUTLASS_ENABLE_GDC_FOR_SM90 \
        -DCUTLASS_ENABLE_GDC_FOR_SM100 \
        -I"${CUTLASS_DIR}/include" \
        -I"${CUTLASS_DIR}/tools/util/include" \
        -c "${CSRC_DIR}/strassen_cutlass_evt_sm120.cu" \
        -o "${BUILD_TMP}/strassen_cutlass_evt_sm120.o"
    OBJS+=("${BUILD_TMP}/strassen_cutlass_evt_sm120.o")
    HAVE_STRASSEN_CUTLASS_EVT_SM120="1"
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
        run_nvcc "${COMMON_FLAGS[@]}" \
            "${UNIT_EXTRA[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/${attn_unit}.cu" \
            -o "${BUILD_TMP}/attn_${attn_unit}.o"
        OBJS+=("${BUILD_TMP}/attn_${attn_unit}.o")
    done

    if [[ "${ARCH}" == "90" ]]; then
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_wgmma_sm90.cu" \
            -o "${BUILD_TMP}/attn_wgmma_sm90.o"
    else
        run_nvcc "${COMMON_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_wgmma_sm90.cu" \
            -o "${BUILD_TMP}/attn_wgmma_sm90.o"
    fi
    OBJS+=("${BUILD_TMP}/attn_wgmma_sm90.o")

    if [[ "${ARCH}" == "100" || "${ARCH}" == "103" ]]; then
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_tcgen05_sm100.cu" \
            -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
    else
        run_nvcc "${COMMON_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/attn_tcgen05_sm100.cu" \
            -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
    fi
    OBJS+=("${BUILD_TMP}/attn_tcgen05_sm100.o")

    if [[ -f "${CSRC_DIR}/attn/flash_sdpa_fp16acc.cu" ]]; then
        echo "[strassen-kernels] compiling attn/flash_sdpa_fp16acc.cu for sm_${ARCH} (CUDA C++20 consumer GeForce FP16-accum Flash SDPA, exact IEEE fp32 — NO --use_fast_math)..."
        run_nvcc "${COMMON_CXX20_FLAGS[@]}" \
            -I"${CSRC_DIR}/attn" \
            -c "${CSRC_DIR}/attn/flash_sdpa_fp16acc.cu" \
            -o "${BUILD_TMP}/attn_flash_sdpa_fp16acc.o"
        OBJS+=("${BUILD_TMP}/attn_flash_sdpa_fp16acc.o")
    fi
fi

# Compile pure-CUDA upstream `Comfy-Org/comfy-kitchen` kernels (zero Python, zero PyTorch):
# - `ops/na3d.cu` (fused 3D neighborhood & RelayVSR window/local GQA attention, all SMs)
# - `sage_attention/{sol_attn*,quant_qk_int8,quant_v_int8,sage_attn_launcher}.cu` (INT8 dense & Sol, non-sm103)
# - `ops/adaln.cu` (fused LayerNorm/RMSNorm AdaLN, all SMs)
# - `ops/group_norm_pad3d.cu` (fused 3D GroupNorm + SiLU + causal pad3d, all SMs)
# - `ops/cutlass_conv3d_fp16.cu` (CUTLASS FP16 NDHWC Conv3d + bias/residual, all SMs when CUTLASS available)
# - `ops/cutlass_gemm_int8.cu` (CUTLASS SM80+ INT8 EVT GEMM with #351 L2 bands, non-sm103 when CUTLASS available)
if [[ -n "${KITCHEN_CUDA}" && ( \
    "${HAVE_COMFY_KITCHEN_NA3D}" == "1" \
    || "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" \
    || "${HAVE_COMFY_KITCHEN_ADALN}" == "1" \
    || "${HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D}" == "1" \
    || "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" \
    || "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" \
) ]]; then
    KITCHEN_NVCC_FLAGS=(
        "-DNDEBUG"
        "-DNDEBUG"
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
        "-I${KITCHEN_CUDA}/ops"
        "-I${KITCHEN_CUDA}/sage_attention"
    )
    KITCHEN_SHIM_FLAGS=()

    if [[ "${HAVE_COMFY_KITCHEN_NA3D}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/na3d.cu (RelayVSR window_attention + na3d, COMFY_KITCHEN=${COMFY_KITCHEN_DIR}) for sm_${ARCH}..."
        run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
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
            run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/sage_attention/${ck_sage_unit}.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o")
        done
        HAVE_QUANT_V_INT8="1"
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_ADALN}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/adaln.cu (fused LayerNorm/RMSNorm AdaLN) for sm_${ARCH}..."
        run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/adaln.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_adaln.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_adaln.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_ADALN")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/group_norm_pad3d.cu (3D GroupNorm + SiLU + causal pad) for sm_${ARCH}..."
        run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/group_norm_pad3d.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_group_norm_pad3d.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_group_norm_pad3d.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" || "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
        KITCHEN_CUTLASS_FLAGS=(
            "-DCOMFY_HAVE_CUTLASS"
            "-I${CUTLASS_DIR}/include"
            "-I${CUTLASS_DIR}/tools/util/include"
        )
        if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" ]]; then
            echo "[strassen-kernels] compiling comfy-kitchen ops/cutlass_conv3d_fp16.cu (CUTLASS FP16 NDHWC Conv3d, CUTLASS=${CUTLASS_DIR}) for sm_${ARCH}..."
            run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" "${KITCHEN_CUTLASS_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/ops/cutlass_conv3d_fp16.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_cutlass_conv3d_fp16.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_cutlass_conv3d_fp16.o")
            KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
        fi
        if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
            echo "[strassen-kernels] compiling comfy-kitchen ops/cutlass_gemm_int8.cu (CUTLASS SM80+ INT8 EVT GEMM #351, CUTLASS=${CUTLASS_DIR}) for sm_${ARCH}..."
            run_nvcc "${COMMON_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" "${KITCHEN_CUTLASS_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/ops/cutlass_gemm_int8.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_cutlass_gemm_int8.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_cutlass_gemm_int8.o")
            KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8")
        fi
    fi

    if [[ -f "${CSRC_DIR}/strassen_comfy_kitchen_shim.cu" ]]; then
        echo "[strassen-kernels] compiling strassen_comfy_kitchen_shim.cu (${KITCHEN_SHIM_FLAGS[*]})..."
        run_nvcc "${COMMON_FLAGS[@]}" \
            "${KITCHEN_SHIM_FLAGS[@]}" \
            -I"${KITCHEN_CUDA}" \
            -c "${CSRC_DIR}/strassen_comfy_kitchen_shim.cu" \
            -o "${BUILD_TMP}/strassen_comfy_kitchen_shim.o"
        OBJS+=("${BUILD_TMP}/strassen_comfy_kitchen_shim.o")
    fi
fi

if [[ -n "${COZY_CSRC}" ]]; then
    SHIM_FLAGS=()

    echo "[strassen-kernels] compiling cozy-runtime gemm/rotate.cu (Prologue + FP8/INT8 quant + GEMV) for sm_${ARCH}..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -I"${COZY_CSRC}" \
        -I"${COZY_CSRC}/gemm" \
        -c "${COZY_CSRC}/gemm/rotate.cu" \
        -o "${BUILD_TMP}/rotate.o"
    OBJS+=("${BUILD_TMP}/rotate.o")

    # conv8.cu targets int8 mma.sync across sm_80..sm_121, excluding sm_103 (B300 lacks int8 MMA).
    if [[ "${ARCH}" != "103" && -f "${COZY_CSRC}/conv/conv8.cu" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime conv/conv8.cu (NDHWC INT8 Conv3d) for sm_${ARCH}..."
        run_nvcc "${COMMON_FLAGS[@]}" \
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
        run_nvcc "${COMMON_A_FLAGS[@]}" \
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
        run_nvcc "${COMMON_FLAGS[@]}" \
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
            "-DNDEBUG"
            "--use_fast_math"
            "--expt-relaxed-constexpr"
            "--expt-extended-lambda"
            "-I${COZY_CSRC}"
            "-I${COZY_CSRC}/attn4"
            "-I${KITCHEN_CUDA}/sage_attention"
            "-I${KITCHEN_CUDA}"
        )
        run_nvcc "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
            -c "${COZY_CSRC}/attn4/quant.cu" \
            -o "${BUILD_TMP}/attn4_quant.o"
        run_nvcc "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
            -c "${COZY_CSRC}/attn4/fwd.cu" \
            -o "${BUILD_TMP}/attn4_fwd.o"
        OBJS+=("${BUILD_TMP}/attn4_quant.o" "${BUILD_TMP}/attn4_fwd.o")
        if [[ "${HAVE_QUANT_V_INT8}" != "1" ]]; then
            run_nvcc "${COMMON_FLAGS[@]}" "${ATTN4_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/sage_attention/quant_v_int8.cu" \
                -o "${BUILD_TMP}/attn4_quant_v_int8.o"
            OBJS+=("${BUILD_TMP}/attn4_quant_v_int8.o")
            HAVE_QUANT_V_INT8="1"
        fi
        SHIM_FLAGS+=("-DSTRASSEN_HAVE_ATTN4")
    fi

    if [[ "${HAVE_CUTLASS}" == "1" ]]; then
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
            run_nvcc "${COMMON_FLAGS[@]}" \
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
            run_nvcc "${COMMON_A_FLAGS[@]}" \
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
            run_nvcc "${COMMON_A_FLAGS[@]}" \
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
    run_nvcc "${COMMON_FLAGS[@]}" \
        "${SHIM_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${CSRC_DIR}/strassen_cozy_shim.cu" \
        -o "${BUILD_TMP}/strassen_cozy_shim.o"
    OBJS+=("${BUILD_TMP}/strassen_cozy_shim.o")
fi

wait_all_nvcc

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
        strassen_flash_sdpa_bf16_fp16acc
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
    if [[ "${HAVE_COMFY_KITCHEN_ADALN}" == "1" ]]; then
        EXPECTED_SYMS+=(
            strassen_ck_adaln_bf16
            strassen_ck_rms_adaln_bf16
        )
    fi
    if [[ "${HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D}" == "1" ]]; then
        EXPECTED_SYMS+=(
            strassen_ck_group_norm_pad3d_workspace_bytes
            strassen_ck_group_norm_stats3d
            strassen_ck_group_norm_pad3d
        )
    fi
    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" ]]; then
        EXPECTED_SYMS+=(strassen_ck_cutlass_conv3d_fp16)
    fi
    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
        EXPECTED_SYMS+=(strassen_ck_int8_gemm)
    fi
    if [[ -f "${CSRC_DIR}/strassen_moe.cu" ]]; then
        EXPECTED_SYMS+=(
            strassen_moe_route_topk_f32
            strassen_moe_permute_indices_i32
            strassen_moe_grouped_gemm_bf16
            strassen_moe_grouped_gemm_swiglu_bf16
        )
    fi
    if [[ "${HAVE_STRASSEN_CUTLASS_EVT_SM120}" == "1" ]]; then
        EXPECTED_SYMS+=(
            strassen_cutlass_fp8_gemm_evt_workspace_bytes
            strassen_cutlass_fp8_gemm_evt_res_gate_sm120
        )
    fi
    for sym in "${EXPECTED_SYMS[@]}"; do
        if ! printf '%s\n' "${EXPORTED_ATTN_SYMS}" | grep -qx "${sym}"; then
            echo "error: ${OUT_PATH} missing expected sidecar C-ABI symbol '${sym}'" >&2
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

if [[ -f "${CSRC_DIR}/strassen_nvfp4_sm100.cu" ]] && command -v nm >/dev/null 2>&1; then
    EXPORTED_NVFP4_SM100_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" { print $3 }')"
    for sym in \
        strassen_nvfp4_sm100_available \
        strassen_nvfp4_sm100_workspace_bytes \
        strassen_nvfp4_sm100_swizzled_scale_bytes \
        strassen_nvfp4_sm100_swizzle_scales \
        strassen_nvfp4_sm100_gemm; do
        if ! printf '%s\n' "${EXPORTED_NVFP4_SM100_SYMS}" | grep -qx "${sym}"; then
            echo "error: ${OUT_PATH} missing expected SM100 NVFP4 C-ABI symbol '${sym}'" >&2
            exit 1
        fi
    done
fi

if [[ "${CHECK_SPILLS}" == "1" ]]; then
    SPILL_CHECK_ARGS=()
    if [[ -n "${SPILL_ALLOWLIST}" ]]; then
        SPILL_CHECK_ARGS+=(--allowlist "${SPILL_ALLOWLIST}")
    fi
    bash "${REPO_ROOT}/scripts/ci/check-kernel-spills.sh" "${SPILL_CHECK_ARGS[@]}" "${PTXAS_LOG}"
fi
if command -v nm >/dev/null 2>&1; then
    EXPORTED_KERNEL_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" && ($3 ~ /^strassen_/ || $3 ~ /^cozy_/) { print $3 }' | sort -u)"
    printf '%s\n' "${EXPORTED_KERNEL_SYMS}" > "${OUT_PATH}.kernels.txt"
    echo "[strassen-kernels] recorded $(printf '%s\n' "${EXPORTED_KERNEL_SYMS}" | grep -c . || true) exported kernel symbols in ${OUT_PATH}.kernels.txt"
fi

ls -lh "${OUT_PATH}"
echo "[strassen-kernels] built sidecar successfully: ${OUT_PATH}"
