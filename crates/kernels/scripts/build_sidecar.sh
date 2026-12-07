#!/usr/bin/env bash
# Build a per-SM C-ABI sidecar shared library (`libember_kernels_sm<arch>.so`)
# with zero Python, PyTorch, or Triton dependencies.
#
# Usage:
#   ./crates/kernels/scripts/build_sidecar.sh [--arch sm89] [--out /path/to/libember_kernels_sm89.so]
#   COZY_RUNTIME_DIR=/path/to/cozy-runtime ./crates/kernels/scripts/build_sidecar.sh --arch sm89
#
# Precision policy:
# - `ember_elementwise.cu` is compiled WITHOUT `--use_fast_math` so RMSNorm, AdaLN LayerNorm,
#   Flash SDPA online softmax, 4D RoPE, SwiGLU, and rectified-flow Euler stay exact IEEE-754.
# - Optional `cozy-runtime/kernels/csrc/` `int8`/`rms_rope` wrappers are compiled with
#   `-O3 -Xcompiler -fPIC` and linked into the same sidecar `.so` when `COZY_RUNTIME_DIR` is set.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="$(cd "${SCRIPT_DIR}/../csrc" && pwd)"

ARCH="${EMBER_SM_ARCH:-89}"
OUT_PATH=""
NVCC="${NVCC:-nvcc}"
COZY_RUNTIME_DIR="${COZY_RUNTIME_DIR:-}"
ENABLE_COZY_KERNELS="${EMBER_INCLUDE_COZY_KERNELS:-auto}"

usage() {
    cat <<'EOF'
Usage: build_sidecar.sh [OPTIONS]

Options:
  --arch <sm80|sm86|sm89|sm90|sm100|sm120|89>   Target SM architecture (default: 89)
  --out <PATH>                                  Output shared library path
  --cozy-runtime-dir <DIR>                      Optional path to cozy-runtime repo for int8/rms_rope
  --nvcc <PATH>                                 nvcc binary (default: nvcc)
  -h, --help                                    Show this help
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
if [[ ! "${ARCH}" =~ ^[0-9]+$ ]]; then
    echo "error: invalid SM architecture '${ARCH}'" >&2
    exit 2
fi

if [[ -z "${OUT_PATH}" ]]; then
    OUT_PATH="${SCRIPT_DIR}/../target/libember_kernels_sm${ARCH}.so"
fi

if ! command -v "${NVCC}" >/dev/null 2>&1; then
    echo "error: '${NVCC}' not found in PATH; install CUDA Toolkit or pass --nvcc <path>" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PATH}")"
BUILD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/ember-kernels-sm${ARCH}.XXXXXX")"
trap 'rm -rf "${BUILD_TMP}"' EXIT

COMMON_FLAGS=(
    "-arch=sm_${ARCH}"
    "-std=c++17"
    "-O3"
    "-Xcompiler" "-fPIC"
)

OBJS=()

echo "[ember-kernels] compiling ember_elementwise.cu for sm_${ARCH} (exact IEEE fp32 reductions)..."
"${NVCC}" "${COMMON_FLAGS[@]}" \
    -c "${CSRC_DIR}/ember_elementwise.cu" \
    -o "${BUILD_TMP}/ember_elementwise.o"
OBJS+=("${BUILD_TMP}/ember_elementwise.o")

if [[ -n "${COZY_RUNTIME_DIR}" && "${ENABLE_COZY_KERNELS}" != "0" ]]; then
    COZY_CSRC="${COZY_RUNTIME_DIR}/kernels/csrc"
    if [[ ! -d "${COZY_CSRC}" ]]; then
        echo "error: COZY_RUNTIME_DIR='${COZY_RUNTIME_DIR}' does not contain kernels/csrc" >&2
        exit 1
    fi
    echo "[ember-kernels] compiling optional cozy-runtime int8 + rms_rope C-ABI wrappers from ${COZY_CSRC}..."
    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${COZY_CSRC}/norm/rms_rope.cu" \
        -o "${BUILD_TMP}/rms_rope.o"
    OBJS+=("${BUILD_TMP}/rms_rope.o")

    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${COZY_CSRC}/gemm/rotate.cu" \
        -o "${BUILD_TMP}/rotate.o"
    OBJS+=("${BUILD_TMP}/rotate.o")

    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${COZY_CSRC}/gemm/gemm_sm80.cu" \
        -o "${BUILD_TMP}/gemm_sm80.o"
    OBJS+=("${BUILD_TMP}/gemm_sm80.o")

    "${NVCC}" "${COMMON_FLAGS[@]}" \
        -I"${COZY_CSRC}" \
        -c "${CSRC_DIR}/ember_cozy_shim.cu" \
        -o "${BUILD_TMP}/ember_cozy_shim.o"
    OBJS+=("${BUILD_TMP}/ember_cozy_shim.o")
fi

echo "[ember-kernels] linking ${OUT_PATH}..."
"${NVCC}" "-arch=sm_${ARCH}" --shared -Xcompiler -fPIC \
    "${OBJS[@]}" \
    -o "${OUT_PATH}"

ls -lh "${OUT_PATH}"
echo "[ember-kernels] built sidecar successfully: ${OUT_PATH}"
