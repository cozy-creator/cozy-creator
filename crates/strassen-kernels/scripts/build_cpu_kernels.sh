#!/usr/bin/env bash
# Build the kernels a processor runs into build/cpu and compare them with exact results. Linux, or Windows with Git's
# bash and MSVC's environment.
#
# Usage: build_cpu_kernels.sh <llama.cpp checkout at UPSTREAM-PINS.toml's commit>
set -euo pipefail

llama_cpp="${1:?usage: build_cpu_kernels.sh <llama.cpp checkout>}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

generator=()
case "$(uname -s)" in
    MINGW* | MSYS*)
        llama_cpp="$(cygpath -m "$llama_cpp")"
        generator=(-G Ninja)
        ;;
esac
cmake -S csrc/cpu -B build/cpu -DCMAKE_BUILD_TYPE=Release "${generator[@]}" "-DSTRASSEN_LLAMA_CPP_DIR=$llama_cpp"
cmake --build build/cpu --parallel 4 --target strassen_kernels_cpu exactness
build/cpu/exactness

if [ "$(uname -s)" = Linux ]; then
    library=build/cpu/libstrassen_kernels_cpu.so
    exported="$(nm -D --defined-only "$library" | awk '{print $3}')"
    [ "$exported" = strassen_cpu_kernels ] || { echo "error: $library exports: $exported" >&2; exit 1; }
    needed="$(readelf -d "$library" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -vE '^(libc|libm|libdl|libpthread|ld-linux-x86-64)\.so' || true)"
    [ -z "$needed" ] || { echo "error: $library needs: $needed" >&2; exit 1; }
    # In the pinned image this is 2.28 or older, as for cozy itself.
    echo "needs $(objdump -T "$library" | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1)"
fi
