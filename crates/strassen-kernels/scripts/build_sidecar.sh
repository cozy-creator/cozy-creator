#!/usr/bin/env bash
# Build a per-SM C-ABI sidecar shared library (`libstrassen_kernels_sm<arch>.so`)
# from `crates/strassen-kernels/csrc/{shims,adapted,custom}/` with zero Python,
# PyTorch, or Triton dependencies (`xs-257`).
#
# Usage:
#   ./crates/strassen-kernels/scripts/build_sidecar.sh [--arch sm89] [--out /path/to/libstrassen_kernels_sm89.so]
#   CUTLASS=/path/to/cutlass ./crates/strassen-kernels/scripts/build_sidecar.sh --arch sm100
#
# Precision policy:
# - Exact IEEE-754 float32 reduction units (norm, adaln, rope, residual, activation, sampling,
#   flash_attention, window_attention, conv1d, conv2d, conv3d, resample, elementwise, layout,
#   flux2_vae, dat2, attention, fused_blocks, lora_bake) are compiled WITHOUT `--use_fast_math`.
# - CUTLASS / comfy-kitchen / conv8 units preserve their exact upstream compiler flags.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="$(cd "${SCRIPT_DIR}/../csrc" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

COMFY_KITCHEN_PINNED_REF="ab8e3cb3656344814806ef58622389ffbe0dbedf"

ARCH="89"
OUT_PATH=""
NVCC="${NVCC:-nvcc}"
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

# Zero-Python / zero-PyTorch header check across all crate-owned CUDA sources (xs-257).
if grep -rnE '^\s*#\s*include\s*[<"](ATen/|c10/|torch/|Python\.h|nanobind/)' \
    "${CSRC_DIR}/include" "${CSRC_DIR}/shims" "${CSRC_DIR}/adapted" "${CSRC_DIR}/custom" 2>/dev/null; then
    echo "error: forbidden Python/PyTorch/nanobind header include found in ${CSRC_DIR}" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PATH}")"
BUILD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/strassen-kernels-sm${ARCH}.XXXXXX")"
trap 'rm -rf "${BUILD_TMP}"' EXIT

INCLUDE_FLAGS=(
    "-I${CSRC_DIR}/include"
    "-I${CSRC_DIR}/custom"
    "-I${CSRC_DIR}/adapted"
)

COMMON_FLAGS=(
    "-arch=sm_${ARCH}"
    "-std=c++20"
    "-O3"
    "-Xcompiler" "-fPIC,-fvisibility=hidden"
    "${INCLUDE_FLAGS[@]}"
)
COMMON_CXX17_FLAGS=(
    "-arch=sm_${ARCH}"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC,-fvisibility=hidden"
    "${INCLUDE_FLAGS[@]}"
)
COMMON_A_FLAGS=(
    "-gencode=arch=compute_${ARCH}a,code=sm_${ARCH}a"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC,-fvisibility=hidden"
    "${INCLUDE_FLAGS[@]}"
)
if [[ -n "${NVCC_EXTRA_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_NVCC_ARR=(${NVCC_EXTRA_FLAGS})
    COMMON_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
    COMMON_CXX17_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
    COMMON_A_FLAGS+=("${EXTRA_NVCC_ARR[@]}")
fi
if [[ "${CHECK_SPILLS}" == "1" ]]; then
    if [[ " ${NVCC_EXTRA_FLAGS:-} " != *" --ptxas-options=-v "* ]]; then
        COMMON_FLAGS+=("--ptxas-options=-v")
        COMMON_CXX17_FLAGS+=("--ptxas-options=-v")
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

# Auto-discover CUTLASS early so both comfy-kitchen and adapted CUTLASS ops share it.
if [[ -z "${CUTLASS_DIR}" ]]; then
    for candidate in \
        "${REPO_ROOT}/third_party/cutlass" \
        "/opt/cutlass" \
        "/usr/local/include"; do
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
TABLE_DEFINES=()

# ----------------------------------------------------------------------------
# 1. Exact IEEE-754 custom op units (`csrc/custom/*.cu`, NO `--use_fast_math`)
# ----------------------------------------------------------------------------
echo "[strassen-kernels] compiling 16 custom IEEE-754 op units for sm_${ARCH}..."
for op_unit in \
    norm adaln rope residual activation sampling \
    flash_attention window_attention \
    conv1d conv2d conv3d resample elementwise layout flux2_vae dat2; do
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/${op_unit}.cu" \
        -o "${BUILD_TMP}/custom_${op_unit}.o"
    OBJS+=("${BUILD_TMP}/custom_${op_unit}.o")
done

# ----------------------------------------------------------------------------
# 2. Tier 1 shims (`csrc/shims/cudnn.cu`)
# ----------------------------------------------------------------------------
if [[ -f "${CSRC_DIR}/shims/cudnn.cu" ]]; then
    echo "[strassen-kernels] compiling shims/cudnn.cu (runtime dlopen libcudnn.so.9 SDPA + Conv2d/3d)..."
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        -c "${CSRC_DIR}/shims/cudnn.cu" \
        -o "${BUILD_TMP}/shims_cudnn.o"
    OBJS+=("${BUILD_TMP}/shims_cudnn.o")
fi

# ----------------------------------------------------------------------------
# 3. Custom NVFP4, MoE, LoRA bake, fused blocks, and CUTLASS EVT units
# ----------------------------------------------------------------------------
if [[ -f "${CSRC_DIR}/custom/gemm_nvfp4.cu" ]]; then
    if [[ "${ARCH}" == "100" || "${ARCH}" == "103" || "${ARCH}" == "120" || "${ARCH}" == "121" ]]; then
        echo "[strassen-kernels] compiling custom/gemm_nvfp4.cu for sm_${ARCH}a (hardware Blackwell block-scaled NVFP4 GEMM/GEMV)..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            -c "${CSRC_DIR}/custom/gemm_nvfp4.cu" \
            -o "${BUILD_TMP}/custom_nvfp4.o"
    else
        echo "[strassen-kernels] compiling custom/gemm_nvfp4.cu for sm_${ARCH} (block-scaled NVFP4 fallback)..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
            -c "${CSRC_DIR}/custom/gemm_nvfp4.cu" \
            -o "${BUILD_TMP}/custom_nvfp4.o"
    fi
    OBJS+=("${BUILD_TMP}/custom_nvfp4.o")
fi

if [[ -f "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" ]]; then
    if [[ ( "${ARCH}" == "100" || "${ARCH}" == "103" ) && "${HAVE_CUTLASS}" == "1" ]]; then
        echo "[strassen-kernels] compiling custom/gemm_nvfp4_tcgen05.cu for sm_${ARCH}a (CUTLASS v4.9.0 tcgen05 NVFP4 GEMM, CUTLASS=${CUTLASS_DIR})..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            --expt-relaxed-constexpr \
            -DSTRASSEN_NVFP4_SM100_ENABLE \
            -DCUTLASS_ENABLE_GDC_FOR_SM100 \
            -I"${CUTLASS_DIR}/include" \
            -I"${CUTLASS_DIR}/tools/util/include" \
            -c "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" \
            -o "${BUILD_TMP}/custom_nvfp4_sm100.o"
    else
        echo "[strassen-kernels] compiling custom/gemm_nvfp4_tcgen05.cu for sm_${ARCH} (cudaErrorNotSupported stub)..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
            -DSTRASSEN_NVFP4_SM100_STUB \
            -c "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" \
            -o "${BUILD_TMP}/custom_nvfp4_sm100.o"
    fi
    OBJS+=("${BUILD_TMP}/custom_nvfp4_sm100.o")
fi

if [[ -f "${CSRC_DIR}/custom/moe.cu" ]]; then
    echo "[strassen-kernels] compiling custom/moe.cu for sm_${ARCH} (MoE Top-K, stable permute, Grouped GEMM/SwiGLU, combine)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/moe.cu" \
        -o "${BUILD_TMP}/custom_moe.o"
    OBJS+=("${BUILD_TMP}/custom_moe.o")
fi

if [[ -f "${CSRC_DIR}/custom/lora_bake.cu" ]]; then
    echo "[strassen-kernels] compiling custom/lora_bake.cu for sm_${ARCH} (CUDA C++20 Quantized-Lane LoRA/LoKr Baking, exact IEEE fp32)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/lora_bake.cu" \
        -o "${BUILD_TMP}/custom_lora_bake.o"
    OBJS+=("${BUILD_TMP}/custom_lora_bake.o")
fi

if [[ -f "${CSRC_DIR}/custom/qkv_norm_rope_quantize.cu" ]]; then
    echo "[strassen-kernels] compiling custom/qkv_norm_rope_quantize.cu for sm_${ARCH} (CUDA C++20 cr-369, exact IEEE fp32)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/qkv_norm_rope_quantize.cu" \
        -o "${BUILD_TMP}/custom_qkv_norm_rope_quantize.o"
    OBJS+=("${BUILD_TMP}/custom_qkv_norm_rope_quantize.o")
fi

if [[ -f "${CSRC_DIR}/custom/residual_rms_norm_adaln_quantize.cu" ]]; then
    echo "[strassen-kernels] compiling custom/residual_rms_norm_adaln_quantize.cu for sm_${ARCH} (CUDA C++20 cr-370, exact IEEE fp32)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/residual_rms_norm_adaln_quantize.cu" \
        -o "${BUILD_TMP}/custom_residual_rms_norm_adaln_quantize.o"
    OBJS+=("${BUILD_TMP}/custom_residual_rms_norm_adaln_quantize.o")
fi

HAVE_STRASSEN_CUTLASS_EVT_SM120="0"
if [[ ( "${ARCH}" == "120" || "${ARCH}" == "121" ) && "${HAVE_CUTLASS}" == "1" \
    && -f "${CSRC_DIR}/custom/gemm_fp8_gated_residual_tma.cu" ]]; then
    echo "[strassen-kernels] compiling custom/gemm_fp8_gated_residual_tma.cu (CUTLASS 4.x sm_${ARCH}a FP8 GEMM + Fused Residual/Gate EVT, CUTLASS=${CUTLASS_DIR})..."
    run_nvcc "${COMMON_A_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -DCUTLASS_ENABLE_GDC_FOR_SM90 \
        -DCUTLASS_ENABLE_GDC_FOR_SM100 \
        -I"${CUTLASS_DIR}/include" \
        -I"${CUTLASS_DIR}/tools/util/include" \
        -c "${CSRC_DIR}/custom/gemm_fp8_gated_residual_tma.cu" \
        -o "${BUILD_TMP}/custom_cutlass_evt_sm120.o"
    OBJS+=("${BUILD_TMP}/custom_cutlass_evt_sm120.o")
    HAVE_STRASSEN_CUTLASS_EVT_SM120="1"
    TABLE_DEFINES+=("-DHAVE_GEMM_FP8_GATED_RESIDUAL_TMA")
fi

# ----------------------------------------------------------------------------
# 4. Quantized & block-sparse attention (`csrc/custom/`)
# ----------------------------------------------------------------------------
echo "[strassen-kernels] compiling quantized & block-sparse attention units for sm_${ARCH} (exact IEEE fp32 — NO --use_fast_math)..."
ATTN_SM80_EXTRA_FLAGS=()
if [[ "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ]]; then
    ATTN_SM80_EXTRA_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
fi
for attn_unit in attention_quantize block_sparse_select block_sparse_merge attention_int8_mma; do
    UNIT_EXTRA=()
    if [[ "${attn_unit}" == "attention_int8_mma" && "${#ATTN_SM80_EXTRA_FLAGS[@]}" -gt 0 ]]; then
        UNIT_EXTRA=("${ATTN_SM80_EXTRA_FLAGS[@]}")
    fi
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        "${UNIT_EXTRA[@]}" \
        -c "${CSRC_DIR}/custom/${attn_unit}.cu" \
        -o "${BUILD_TMP}/attn_${attn_unit}.o"
    OBJS+=("${BUILD_TMP}/attn_${attn_unit}.o")
done

if [[ "${ARCH}" == "90" ]]; then
    run_nvcc "${COMMON_A_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/attention_int8_fp8_wgmma.cu" \
        -o "${BUILD_TMP}/attn_wgmma_sm90.o"
else
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/attention_int8_fp8_wgmma.cu" \
        -o "${BUILD_TMP}/attn_wgmma_sm90.o"
fi
OBJS+=("${BUILD_TMP}/attn_wgmma_sm90.o")

if [[ "${ARCH}" == "100" || "${ARCH}" == "103" ]]; then
    run_nvcc "${COMMON_A_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/attention_fp8_tcgen05.cu" \
        -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
else
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/attention_fp8_tcgen05.cu" \
        -o "${BUILD_TMP}/attn_tcgen05_sm100.o"
fi
OBJS+=("${BUILD_TMP}/attn_tcgen05_sm100.o")

if [[ -f "${CSRC_DIR}/custom/flash_attention_fp16acc.cu" ]]; then
    echo "[strassen-kernels] compiling custom/flash_attention_fp16acc.cu for sm_${ARCH} (CUDA C++20 FP16-accum Flash SDPA, exact IEEE fp32)..."
    run_nvcc "${COMMON_FLAGS[@]}" \
        -c "${CSRC_DIR}/custom/flash_attention_fp16acc.cu" \
        -o "${BUILD_TMP}/attn_flash_sdpa_fp16acc.o"
    OBJS+=("${BUILD_TMP}/attn_flash_sdpa_fp16acc.o")
fi

# ----------------------------------------------------------------------------
# 5. Pure-CUDA upstream `Comfy-Org/comfy-kitchen` kernels + shim
# ----------------------------------------------------------------------------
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
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/na3d.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_na3d.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_na3d.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_NA3D")
        TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_NA3D")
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
            run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/sage_attention/${ck_sage_unit}.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_${ck_sage_unit}.o")
        done
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL")
        TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_SAGE_SOL")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_ADALN}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/adaln.cu (fused LayerNorm/RMSNorm AdaLN) for sm_${ARCH}..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/adaln.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_adaln.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_adaln.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_ADALN")
        TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_ADALN")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D}" == "1" ]]; then
        echo "[strassen-kernels] compiling comfy-kitchen ops/group_norm_pad3d.cu (3D GroupNorm + SiLU + causal pad) for sm_${ARCH}..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" \
            -c "${KITCHEN_CUDA}/ops/group_norm_pad3d.cu" \
            -o "${BUILD_TMP}/comfy_kitchen_group_norm_pad3d.o"
        OBJS+=("${BUILD_TMP}/comfy_kitchen_group_norm_pad3d.o")
        KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
        TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D")
    fi

    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" || "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
        KITCHEN_CUTLASS_FLAGS=(
            "-DCOMFY_HAVE_CUTLASS"
            "-I${CUTLASS_DIR}/include"
            "-I${CUTLASS_DIR}/tools/util/include"
        )
        if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" ]]; then
            echo "[strassen-kernels] compiling comfy-kitchen ops/cutlass_conv3d_fp16.cu (CUTLASS FP16 NDHWC Conv3d, CUTLASS=${CUTLASS_DIR}) for sm_${ARCH}..."
            run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" "${KITCHEN_CUTLASS_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/ops/cutlass_conv3d_fp16.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_cutlass_conv3d_fp16.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_cutlass_conv3d_fp16.o")
            KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
            TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_CUTLASS_CONV3D")
        fi
        if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
            echo "[strassen-kernels] compiling comfy-kitchen ops/cutlass_gemm_int8.cu (CUTLASS SM80+ INT8 EVT GEMM #351, CUTLASS=${CUTLASS_DIR}) for sm_${ARCH}..."
            run_nvcc "${COMMON_CXX17_FLAGS[@]}" "${KITCHEN_NVCC_FLAGS[@]}" "${KITCHEN_CUTLASS_FLAGS[@]}" \
                -c "${KITCHEN_CUDA}/ops/cutlass_gemm_int8.cu" \
                -o "${BUILD_TMP}/comfy_kitchen_cutlass_gemm_int8.o"
            OBJS+=("${BUILD_TMP}/comfy_kitchen_cutlass_gemm_int8.o")
            KITCHEN_SHIM_FLAGS+=("-DSTRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8")
            TABLE_DEFINES+=("-DHAVE_COMFY_KITCHEN_CUTLASS_INT8")
        fi
    fi

    if [[ -f "${CSRC_DIR}/shims/comfy_kitchen.cu" ]]; then
        echo "[strassen-kernels] compiling shims/comfy_kitchen.cu (${KITCHEN_SHIM_FLAGS[*]})..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
            "${KITCHEN_SHIM_FLAGS[@]}" \
            -I"${KITCHEN_CUDA}" \
            -c "${CSRC_DIR}/shims/comfy_kitchen.cu" \
            -o "${BUILD_TMP}/shims_comfy_kitchen.o"
        OBJS+=("${BUILD_TMP}/shims_comfy_kitchen.o")
    fi
fi

# ----------------------------------------------------------------------------
# 6. Quantized activations, Conv3d INT8, W4A8, SVDQuant, and adapted CUTLASS GEMMs
# ----------------------------------------------------------------------------
echo "[strassen-kernels] compiling custom/quantize_activations.cu (Prologue + FP8/INT8 quant + GEMV) for sm_${ARCH}..."
run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
    --expt-relaxed-constexpr \
    -c "${CSRC_DIR}/custom/quantize_activations.cu" \
    -o "${BUILD_TMP}/custom_rotate.o"
OBJS+=("${BUILD_TMP}/custom_rotate.o")

# conv3d_int8_mma.cu targets int8 mma.sync across sm_80..sm_121, excluding sm_103 (B300 lacks int8 MMA).
if [[ "${ARCH}" != "103" && -f "${CSRC_DIR}/custom/conv3d_int8_mma.cu" ]]; then
    echo "[strassen-kernels] compiling custom/conv3d_int8_mma.cu (NDHWC INT8 Conv3d) for sm_${ARCH}..."
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        --use_fast_math \
        --expt-relaxed-constexpr \
        -c "${CSRC_DIR}/custom/conv3d_int8_mma.cu" \
        -o "${BUILD_TMP}/custom_conv8.o"
    OBJS+=("${BUILD_TMP}/custom_conv8.o")
    TABLE_DEFINES+=("-DHAVE_CONV3D_INT8_MMA")
fi

# svdquant.cu targets Blackwell consumer/prosumer block-scaled FP4 MMA (`sm_120a`/`sm_121a`).
if [[ ( "${ARCH}" == "120" || "${ARCH}" == "121" ) && -f "${CSRC_DIR}/custom/svdquant.cu" ]]; then
    echo "[strassen-kernels] compiling custom/svdquant.cu (NVFP4 SVDQuant) for sm_${ARCH}a..."
    run_nvcc "${COMMON_A_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -c "${CSRC_DIR}/custom/svdquant.cu" \
        -o "${BUILD_TMP}/custom_svdq.o"
    OBJS+=("${BUILD_TMP}/custom_svdq.o")
    TABLE_DEFINES+=("-DHAVE_SVDQUANT")
fi

# gemm_w4a8_mma.cu targets group-16 W4A8 ConvRot-256 mma.sync across sm_80..sm_121 (excluding sm_103).
if [[ "${ARCH}" != "103" && -f "${CSRC_DIR}/custom/gemm_w4a8_mma.cu" ]]; then
    echo "[strassen-kernels] compiling custom/gemm_w4a8_mma.cu (W4A8 ConvRot) for sm_${ARCH}..."
    run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -c "${CSRC_DIR}/custom/gemm_w4a8_mma.cu" \
        -o "${BUILD_TMP}/custom_w4a8.o"
    OBJS+=("${BUILD_TMP}/custom_w4a8.o")
    TABLE_DEFINES+=("-DHAVE_GEMM_W4A8_MMA")
fi

if [[ "${HAVE_CUTLASS}" == "1" ]]; then
    CUTLASS_INCLUDES=(
        "-I${CUTLASS_DIR}/include"
        "-I${CUTLASS_DIR}/tools/util/include"
    )
    CUTLASS_GDC_FLAGS=(
        "--expt-relaxed-constexpr"
        "-DCUTLASS_ENABLE_GDC_FOR_SM90"
        "-DCUTLASS_ENABLE_GDC_FOR_SM100"
    )

    # SM80+ mma.sync INT8 GEMM (all arches with int8 MMA; skipped on B300 sm_103).
    if [[ "${ARCH}" != "103" && -f "${CSRC_DIR}/adapted/gemm_int8_mma.cu" ]]; then
        echo "[strassen-kernels] compiling adapted/gemm_int8_mma.cu (int8.convrot mma.sync, CUTLASS=${CUTLASS_DIR})..."
        run_nvcc "${COMMON_CXX17_FLAGS[@]}" \
            "${CUTLASS_GDC_FLAGS[@]}" \
            -DCOZY_MMA_SYNC \
            "${CUTLASS_INCLUDES[@]}" \
            -c "${CSRC_DIR}/adapted/gemm_int8_mma.cu" \
            -o "${BUILD_TMP}/adapted_gemm_sm80.o"
        OBJS+=("${BUILD_TMP}/adapted_gemm_sm80.o")
        TABLE_DEFINES+=("-DHAVE_GEMM_INT8_MMA")
    fi

    COZY_FAMILY_DEFINE=""
    case "${ARCH}" in
        90) COZY_FAMILY_DEFINE="COZY_WGMMA" ;;
        100|103) COZY_FAMILY_DEFINE="COZY_TCGEN05" ;;
        120|121) COZY_FAMILY_DEFINE="COZY_MMA_SYNC" ;;
    esac

    # TMA INT8 GEMM (`gemm_int8_tma.cu`): sm_90a WGMMA, sm_100a tcgen05 (Linux only).
    if [[ ( "${ARCH}" == "90" || "${ARCH}" == "100" ) && -f "${CSRC_DIR}/adapted/gemm_int8_tma.cu" ]]; then
        echo "[strassen-kernels] compiling adapted/gemm_int8_tma.cu (${COZY_FAMILY_DEFINE}) for sm_${ARCH}a..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            "${CUTLASS_GDC_FLAGS[@]}" \
            "-D${COZY_FAMILY_DEFINE}" \
            "${CUTLASS_INCLUDES[@]}" \
            -c "${CSRC_DIR}/adapted/gemm_int8_tma.cu" \
            -o "${BUILD_TMP}/adapted_gemm_tma.o"
        OBJS+=("${BUILD_TMP}/adapted_gemm_tma.o")
        TABLE_DEFINES+=("-DHAVE_GEMM_INT8_TMA")
    fi

    # FP8 rowwise GEMM (`gemm_fp8_tma.cu`): sm_90a WGMMA, sm_100a/sm_103a tcgen05, sm_120a/sm_121a mma_sync (Linux only).
    if [[ -n "${COZY_FAMILY_DEFINE}" && -f "${CSRC_DIR}/adapted/gemm_fp8_tma.cu" ]]; then
        echo "[strassen-kernels] compiling adapted/gemm_fp8_tma.cu (${COZY_FAMILY_DEFINE}) for sm_${ARCH}a..."
        run_nvcc "${COMMON_A_FLAGS[@]}" \
            "${CUTLASS_GDC_FLAGS[@]}" \
            "-D${COZY_FAMILY_DEFINE}" \
            "${CUTLASS_INCLUDES[@]}" \
            -c "${CSRC_DIR}/adapted/gemm_fp8_tma.cu" \
            -o "${BUILD_TMP}/adapted_gemm_fp8.o"
        OBJS+=("${BUILD_TMP}/adapted_gemm_fp8.o")
        TABLE_DEFINES+=("-DHAVE_GEMM_FP8_TMA")
    fi
else
    echo "[strassen-kernels] warning: CUTLASS_DIR not found; skipping adapted CUTLASS GEMMs (pass --cutlass-dir <DIR> to enable)" >&2
fi

echo "[strassen-kernels] compiling custom/kernel_table.cu (${TABLE_DEFINES[*]:-core})..."
run_nvcc "${COMMON_FLAGS[@]}" \
    ${TABLE_DEFINES[@]+"${TABLE_DEFINES[@]}"} \
    -c "${CSRC_DIR}/custom/kernel_table.cu" \
    -o "${BUILD_TMP}/custom_kernel_table.o"
OBJS+=("${BUILD_TMP}/custom_kernel_table.o")

wait_all_nvcc

echo "[strassen-kernels] linking ${OUT_PATH} (single kernel_table export + -Bsymbolic)..."
"${NVCC}" "-arch=sm_${ARCH}" --shared -Xcompiler -fPIC -Xlinker -Bsymbolic \
    "${OBJS[@]}" \
    -ldl \
    -o "${OUT_PATH}"

if command -v nm >/dev/null 2>&1; then
    EXPORTED_SYMS_FILE="${BUILD_TMP}/exported_syms.txt"
    INTERNAL_SYMS_FILE="${BUILD_TMP}/internal_syms.txt"
    nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" { print $3 }' > "${EXPORTED_SYMS_FILE}"
    if ! grep -Fxq "kernel_table" "${EXPORTED_SYMS_FILE}"; then
        echo "error: ${OUT_PATH} missing sole public C-ABI export 'kernel_table'" >&2
        exit 1
    fi
    nm --defined-only "${OUT_PATH}" | awk '($2 == "T" || $2 == "t") { print $3 }' > "${INTERNAL_SYMS_FILE}"
    EXPECTED_SYMS=(
        kernel_table
        attention_workspace_bytes
        attention_forward
        block_sparse_attention_workspace_bytes
        attention_int8_mma
        block_sparse_attention_int8_mma
        flash_attention_fp16acc
        quantize_int8_hadamard
        quantize_fp8_rowwise
        gemv_int8_hadamard
    )
    if [[ "${HAVE_COMFY_KITCHEN_NA3D}" == "1" ]]; then
        EXPECTED_SYMS+=(window_attention_3d neighborhood_attention_3d)
    fi
    if [[ "${HAVE_COMFY_KITCHEN_SAGE_SOL}" == "1" ]]; then
        EXPECTED_SYMS+=(
            ck_block_sparse_attention_workspace_bytes
            ck_block_sparse_attention_int8_mma
            ck_attention_int8_workspace_bytes
            ck_attention_int8_mma
        )
    fi
    if [[ "${HAVE_COMFY_KITCHEN_ADALN}" == "1" ]]; then
        EXPECTED_SYMS+=(
            ck_adaln_layer_norm_bf16
            ck_adaln_rms_norm_bf16
        )
    fi
    if [[ "${HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D}" == "1" ]]; then
        EXPECTED_SYMS+=(
            group_norm_silu_pad3d_workspace_bytes
            group_norm_stats_3d
            group_norm_silu_pad3d
        )
    fi
    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_CONV3D}" == "1" ]]; then
        EXPECTED_SYMS+=(ck_conv3d_fp16)
    fi
    if [[ "${HAVE_COMFY_KITCHEN_CUTLASS_INT8}" == "1" ]]; then
        EXPECTED_SYMS+=(ck_gemm_int8_mma)
    fi
    if [[ -f "${CSRC_DIR}/custom/moe.cu" ]]; then
        EXPECTED_SYMS+=(
            moe_topk_softmax
            moe_permute
            moe_grouped_gemm
            moe_grouped_gemm_swiglu
            moe_combine
        )
    fi
    if [[ "${HAVE_STRASSEN_CUTLASS_EVT_SM120}" == "1" ]]; then
        EXPECTED_SYMS+=(
            gemm_fp8_gated_residual_tma_workspace_bytes
            gemm_fp8_gated_residual_tma
        )
    fi
    if [[ -f "${CSRC_DIR}/custom/qkv_norm_rope_quantize.cu" ]]; then
        EXPECTED_SYMS+=(
            qkv_norm_rope_quantize_workspace_bytes
            qkv_norm_rope_bf16
            qkv_norm_rope_quantize_int8
            residual_rms_norm_adaln_bf16
            residual_rms_norm_adaln_quantize_fp8
        )
    fi
    if [[ -f "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" ]]; then
        EXPECTED_SYMS+=(
            gemm_nvfp4_tcgen05_available
            gemm_nvfp4_tcgen05_workspace_bytes
            gemm_nvfp4_tcgen05_swizzled_scale_bytes
            gemm_nvfp4_tcgen05_swizzle_scales
            gemm_nvfp4_tcgen05
        )
    fi
    for sym in "${EXPECTED_SYMS[@]}"; do
        if ! grep -Fxq "${sym}" "${INTERNAL_SYMS_FILE}"; then
            echo "error: ${OUT_PATH} missing expected compiled kernel symbol '${sym}'" >&2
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
    EXPORTED_KERNEL_SYMS="$(nm -D --defined-only "${OUT_PATH}" | awk '$2 == "T" && $3 !~ /^_/ { print $3 }' | sort -u)"
    printf '%s\n' "${EXPORTED_KERNEL_SYMS}" > "${OUT_PATH}.kernels.txt"
    echo "[strassen-kernels] recorded $(printf '%s\n' "${EXPORTED_KERNEL_SYMS}" | grep -c . || true) exported kernel symbols in ${OUT_PATH}.kernels.txt"
fi

ls -lh "${OUT_PATH}"
echo "[strassen-kernels] built sidecar successfully: ${OUT_PATH}"
