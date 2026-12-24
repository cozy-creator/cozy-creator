#!/usr/bin/env bash
# Build the kernels a processor runs into build/cpu and compare them with exact results. Linux, or Windows with Git's bash.
#
# Usage: build_cpu_kernels.sh <llama.cpp checkout at UPSTREAM-PINS.toml's commit>
set -euo pipefail

llama_cpp="${1:?usage: build_cpu_kernels.sh <llama.cpp checkout>}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

args=(-S csrc/cpu -B build/cpu -DCMAKE_BUILD_TYPE=Release)
case "$(uname -s)" in
    MINGW* | MSYS*)
        llama_cpp="$(cygpath -m "$llama_cpp")"
        # What upstream's own releases are built with.
        args+=(-G Ninja "-DCMAKE_TOOLCHAIN_FILE=$llama_cpp/cmake/x64-windows-llvm.cmake")
        ;;
esac
cmake "${args[@]}" "-DSTRASSEN_LLAMA_CPP_DIR=$llama_cpp"
cmake --build build/cpu --parallel 4 --target strassen_kernels_cpu exactness
build/cpu/exactness

if [ "$(uname -s)" = Linux ]; then
    library=build/cpu/libstrassen_kernels_cpu.so
    exported="$(nm -D --defined-only "$library" | awk '{print $3}')"
    [ "$exported" = strassen_cpu_kernels ] || { echo "error: $library exports: $exported" >&2; exit 1; }
    needed="$(readelf -d "$library" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -vE '^(libc|libm|libdl|libpthread|ld-linux-x86-64)\.so' || true)"
    [ -z "$needed" ] || { echo "error: $library needs: $needed" >&2; exit 1; }
fi
