#!/usr/bin/env bash
# Compute a deterministic 64-hex SHA-256 content address over every input that affects
# compiled CUDA and Metal kernel sidecar binaries and CUDA runtime bundles (`cr-404`).
#
# Hashed inputs:
#   crates/strassen-kernels/csrc/**
#   crates/strassen-kernels/codegen/**          (excluding target/)
#   crates/strassen-kernels/cmake/**
#   crates/strassen-kernels/csrc/include/strassen_kernels_abi.h
#   crates/strassen-kernels/CMakeLists.txt
#   crates/strassen-kernels/CMakePresets.json
#   crates/strassen-kernels/UPSTREAM-PINS.toml
#   crates/strassen-kernels/TOOLCHAIN-PINS.toml
#   crates/strassen-kernels/scripts/build_metallib.sh
#   crates/strassen-kernels/scripts/bundle_cuda_runtime.sh
#   crates/strassen-kernels/scripts/check_linux_floor.sh
#
# Usage:
#   scripts/kernel-input-hash.sh [--verbose]
#
# Zero Python; portable across Linux (sha256sum) and macOS (shasum -a 256).
set -euo pipefail

verbose=0
for arg in "$@"; do
    case "$arg" in
        --verbose|-v) verbose=1 ;;
        -h|--help)
            sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown argument '$arg'" >&2
            exit 2
            ;;
    esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print tolower($1)}'
    else
        echo "error: neither sha256sum nor shasum found in PATH" >&2
        exit 1
    fi
}

sha256_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print tolower($1)}'
    else
        echo "error: neither sha256sum nor shasum found in PATH" >&2
        exit 1
    fi
}

cd "$repo_root"

required_dirs=(
    "crates/strassen-kernels/csrc"
    "crates/strassen-kernels/codegen"
    "crates/strassen-kernels/cmake"
)

required_files=(
    "crates/strassen-kernels/csrc/include/strassen_kernels_abi.h"
    "crates/strassen-kernels/CMakeLists.txt"
    "crates/strassen-kernels/CMakePresets.json"
    "crates/strassen-kernels/UPSTREAM-PINS.toml"
    "crates/strassen-kernels/TOOLCHAIN-PINS.toml"
    "crates/strassen-kernels/scripts/build_metallib.sh"
    "crates/strassen-kernels/scripts/bundle_cuda_runtime.sh"
    "crates/strassen-kernels/scripts/check_linux_floor.sh"
)

for d in "${required_dirs[@]}"; do
    if [[ ! -d "$d" ]]; then
        echo "error: missing required kernel input directory: $d" >&2
        exit 1
    fi
done

for f in "${required_files[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "error: missing required kernel input file: $f" >&2
        exit 1
    fi
done

manifest="$(
    {
        find "${required_dirs[@]}" \
            \( -path 'crates/strassen-kernels/codegen/target' -o -path '*/build' \) -prune -o \
            -type f \
            ! -name '.DS_Store' \
            ! -name '*.metallib' \
            ! -name '*.air' \
            ! -name '*.so' \
            ! -name '*.dll' \
            ! -name '*.o' \
            ! -name '*.obj' \
            -print
        printf '%s\n' "${required_files[@]}"
    } | LC_ALL=C sort -u | while IFS= read -r rel_path; do
        [[ -n "$rel_path" ]] || continue
        digest="$(sha256_file "$rel_path")"
        printf '%s  %s\n' "$digest" "$rel_path"
    done
)"

if [[ -z "$manifest" ]]; then
    echo "error: no kernel input files found" >&2
    exit 1
fi

if [[ "$verbose" -eq 1 ]]; then
    printf '%s\n' "$manifest" >&2
fi

printf '%s\n' "$manifest" | sha256_stdin
