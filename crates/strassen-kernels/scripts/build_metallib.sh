#!/usr/bin/env bash
# Build the precompiled Apple Silicon Metal kernel library (`strassen_kernels_apple.metallib`)
# from `crates/strassen-kernels/csrc/metal/kernels.metal` using Xcode's Metal toolchain.
#
# Usage:
#   crates/strassen-kernels/scripts/build_metallib.sh [output_path]
#
# Default output: `crates/strassen-kernels/csrc/metal/strassen_kernels_apple.metallib`
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METAL_DIR="$(cd "${SCRIPT_DIR}/../csrc/metal" && pwd)"
SRC="${METAL_DIR}/kernels.metal"
OUT="${1:-${METAL_DIR}/strassen_kernels_apple.metallib}"

if [[ ! -f "${SRC}" ]]; then
    echo "error: Metal kernel source not found: ${SRC}" >&2
    exit 1
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: build_metallib.sh requires macOS with Xcode Metal toolchain (xcrun)" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/strassen-metallib.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

AIR_A7="${TMP_DIR}/strassen_kernels_apple7.air"
AIR_A9="${TMP_DIR}/strassen_kernels_apple9.air"

mkdir -p "$(dirname "${OUT}")"

echo "[strassen-metal] compiling ${SRC} -> ${AIR_A7} (MSL 3.1 Apple7/8+ common + simdgroup_matrix, -O2)"
xcrun -sdk macosx metal \
    -std=metal3.1 \
    -O2 \
    -c "${SRC}" \
    -o "${AIR_A7}"

LINK_INPUTS=("${AIR_A7}")
if xcrun -sdk macosx metal \
    -std=metal3.1 \
    -O2 \
    -DSTRASSEN_METAL_NATIVE_BF16=1 \
    -DSTRASSEN_METAL_A9_ONLY=1 \
    -c "${SRC}" \
    -o "${AIR_A9}" 2>/dev/null; then
    echo "[strassen-metal] compiled Apple9+ native bfloat slice -> ${AIR_A9} (MSL 3.1)"
    LINK_INPUTS+=("${AIR_A9}")
else
    echo "[strassen-metal] note: Xcode toolchain lacks bfloat simdgroup_matrix; universal metallib will use Apple7/8+ simdgroup_float8x8 BF16 path"
fi

echo "[strassen-metal] linking ${LINK_INPUTS[*]} -> ${OUT}"
xcrun -sdk macosx metallib "${LINK_INPUTS[@]}" -o "${OUT}"

ls -lh "${OUT}"
