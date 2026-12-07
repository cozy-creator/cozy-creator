#!/usr/bin/env bash
# Build a per-SM C-ABI sidecar shared library (`libstrassen_kernels_sm<arch>.so`)
# with zero Python, PyTorch, or Triton dependencies.
#
# Usage:
#   ./crates/strassen/scripts/build_sidecar.sh [--arch sm89] [--out /path/to/libstrassen_kernels_sm89.so]
#   COZY_RUNTIME_DIR=/path/to/cozy-runtime ./crates/strassen/scripts/build_sidecar.sh --arch sm89
#
# Precision policy:
# - `strassen_elementwise.cu` is compiled WITHOUT `--use_fast_math` so RMSNorm, AdaLN LayerNorm,
#   Flash SDPA online softmax, 4D RoPE, SwiGLU, and rectified-flow Euler stay exact IEEE-754.
# - Optional `cozy-runtime/kernels/csrc/` `int8`/`rms_rope` wrappers are compiled with
#   `-O3 -Xcompiler -fPIC` and linked into the same sidecar `.so` when `COZY_RUNTIME_DIR` is set.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="$(cd "${SCRIPT_DIR}/../csrc" && pwd)"

ARCH="${STRASSEN_SM_ARCH:-89}"
OUT_PATH=""
NVCC="${NVCC:-nvcc}"
COZY_RUNTIME_DIR="${COZY_RUNTIME_DIR:-}"
CUTLASS_DIR="${CUTLASS_DIR:-}"
ENABLE_COZY_KERNELS="${STRASSEN_INCLUDE_COZY_KERNELS:-auto}"

usage() {
    cat <<'EOF'
Usage: build_sidecar.sh [OPTIONS]

Options:
  --arch <sm80|sm86|sm89|sm90|sm100|sm103|sm120|sm121|89>   Target SM architecture (default: 89)
  --out <PATH>                                              Output shared library path
  --cozy-runtime-dir <DIR>                                  Optional path to cozy-runtime repo for int8/rms_rope
  --cutlass-dir <DIR>                                       Optional path to CUTLASS repo (needed for gemm_sm80.cu)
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

if [[ -n "${COZY_RUNTIME_DIR}" && "${ENABLE_COZY_KERNELS}" != "0" ]]; then
    COZY_CSRC="${COZY_RUNTIME_DIR}/kernels/csrc"
    if [[ ! -d "${COZY_CSRC}" ]]; then
        echo "error: COZY_RUNTIME_DIR='${COZY_RUNTIME_DIR}' does not contain kernels/csrc" >&2
        exit 1
    fi

    # Auto-discover CUTLASS inside cozy-runtime build tree if not passed explicitly.
    if [[ -z "${CUTLASS_DIR}" ]]; then
        for candidate in \
            "${COZY_RUNTIME_DIR}/kernels/build/cutlass-"* \
            "${COZY_RUNTIME_DIR}/third_party/cutlass" \
            "/opt/cutlass" \
            "/usr/local/include"; do
            if [[ -f "${candidate}/include/cutlass/cutlass.h" ]]; then
                CUTLASS_DIR="${candidate}"
                break
            fi
        done
    fi

    echo "[strassen-kernels] compiling optional cozy-runtime rms_rope + rotate C-ABI wrappers from ${COZY_CSRC}..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        --expt-extended-lambda \
        -I"${COZY_CSRC}" \
        -c "${COZY_CSRC}/norm/rms_rope.cu" \
        -o "${BUILD_TMP}/rms_rope.o"
    OBJS+=("${BUILD_TMP}/rms_rope.o")

    "${NVCC}" "${COMMON_FLAGS[@]}" \
        --expt-relaxed-constexpr \
        -I"${COZY_CSRC}" \
        -I"${COZY_CSRC}/gemm" \
        -c "${COZY_CSRC}/gemm/rotate.cu" \
        -o "${BUILD_TMP}/rotate.o"
    OBJS+=("${BUILD_TMP}/rotate.o")

    if [[ -n "${CUTLASS_DIR}" && -f "${CUTLASS_DIR}/include/cutlass/cutlass.h" ]]; then
        echo "[strassen-kernels] compiling cozy-runtime int8.convrot mma.sync GEMM (CUTLASS=${CUTLASS_DIR})..."
        "${NVCC}" "${COMMON_FLAGS[@]}" \
            --expt-relaxed-constexpr \
            -DCOZY_MMA_SYNC \
            -I"${COZY_CSRC}" \
            -I"${COZY_CSRC}/gemm" \
            -I"${CUTLASS_DIR}/include" \
            -I"${CUTLASS_DIR}/tools/util/include" \
            -c "${COZY_CSRC}/gemm/gemm_sm80.cu" \
            -o "${BUILD_TMP}/gemm_sm80.o"
        OBJS+=("${BUILD_TMP}/gemm_sm80.o")

        "${NVCC}" "${COMMON_FLAGS[@]}" \
            -I"${COZY_CSRC}" \
            -c "${CSRC_DIR}/strassen_cozy_shim.cu" \
            -o "${BUILD_TMP}/strassen_cozy_shim.o"
        OBJS+=("${BUILD_TMP}/strassen_cozy_shim.o")
    else
        echo "[strassen-kernels] warning: CUTLASS_DIR not found; skipping gemm_sm80.cu + strassen_cozy_shim.cu (pass --cutlass-dir <DIR> to enable int8.convrot GEMM)" >&2
    fi
fi

echo "[strassen-kernels] linking ${OUT_PATH}..."
"${NVCC}" "-arch=sm_${ARCH}" --shared -Xcompiler -fPIC \
    "${OBJS[@]}" \
    -ldl \
    -o "${OUT_PATH}"

ls -lh "${OUT_PATH}"
echo "[strassen-kernels] built sidecar successfully: ${OUT_PATH}"
