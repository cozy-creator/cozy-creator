#!/usr/bin/env bash
# Build the precompiled Apple Silicon Metal kernel library (`strassen_kernels_apple.metallib`)
# from `crates/strassen/csrc/metal/strassen_kernels.metal` using Xcode's Metal toolchain.
#
# Usage:
#   crates/strassen/scripts/build_metallib.sh [output_path]
#
# Default output: `crates/strassen/csrc/metal/strassen_kernels_apple.metallib`
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METAL_DIR="$(cd "${SCRIPT_DIR}/../csrc/metal" && pwd)"
SRC="${METAL_DIR}/strassen_kernels.metal"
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

AIR="${TMP_DIR}/strassen_kernels.air"

mkdir -p "$(dirname "${OUT}")"

echo "[strassen-metal] compiling ${SRC} -> ${AIR} (MSL 3.1, -O2)"
xcrun -sdk macosx metal \
    -std=metal3.1 \
    -O2 \
    -c "${SRC}" \
    -o "${AIR}"

echo "[strassen-metal] linking ${AIR} -> ${OUT}"
xcrun -sdk macosx metallib "${AIR}" -o "${OUT}"

ls -lh "${OUT}"
