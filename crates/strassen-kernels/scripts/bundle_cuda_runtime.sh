#!/usr/bin/env bash
# Pack the pinned CUDA runtime, cuBLAS, NVRTC and cuDNN 9 libraries that kernel sidecars load at
# run time (`[cuda_runtime.<platform>]` in TOOLCHAIN-PINS.toml) into one deterministic `.tar.gz`,
# published as the platform's `cuda-runtime` KERNEL_PINS blob, each with the licence NVIDIA ships it under.
#
# Usage:
#   crates/strassen-kernels/scripts/bundle_cuda_runtime.sh <linux-x86_64|linux-aarch64|windows-x86_64> <out.tar.gz>
set -euo pipefail

if [[ $# -ne 2 ]]; then
    sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
platform="$1"
out="$2"
crate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pins="${crate_dir}/TOOLCHAIN-PINS.toml"

case "$platform" in
    linux-x86_64 | linux-aarch64)
        cudart=(libcudart.so.13)
        cublas=(libcublas.so.13 libcublasLt.so.13)
        nvrtc=(libnvrtc.so.13 libnvrtc-builtins.so.13.2)
        # every part cuDNN opens on its own; only libcudnn_adv and libcudnn_ext are left out, whose functions no kernel calls
        cudnn=(libcudnn.so.9 libcudnn_ops.so.9 libcudnn_graph.so.9 libcudnn_cnn.so.9
            libcudnn_engines_precompiled.so.9 libcudnn_engines_runtime_compiled.so.9
            libcudnn_engines_tensor_ir.so.9 libcudnn_heuristic.so.9)
        ;;
    windows-x86_64)
        cudart=(cudart64_13.dll)
        cublas=(cublas64_13.dll cublasLt64_13.dll)
        nvrtc=(nvrtc64_130_0.dll nvrtc-builtins64_132.dll)
        cudnn=(cudnn64_9.dll cudnn_ops64_9.dll cudnn_graph64_9.dll cudnn_cnn64_9.dll
            cudnn_engines_precompiled64_9.dll cudnn_engines_runtime_compiled64_9.dll
            cudnn_engines_tensor_ir64_9.dll cudnn_heuristic64_9.dll)
        ;;
    *)
        echo "error: unsupported platform '$platform'" >&2
        exit 2
        ;;
esac

pin() {
    awk -v sec="[cuda_runtime.${platform}]" -v k="$1" '
        /^[[:space:]]*\[/ { line = $0; sub(/^[[:space:]]+/, "", line); sub(/[[:space:]]*(#.*)?$/, "", line); in_sec = (line == sec); next }
        in_sec && $0 ~ "^[[:space:]]*" k "[[:space:]]*=" { val = $0; sub(/^[^=]*=[[:space:]]*"/, "", val); sub(/".*$/, "", val); print val; exit }
    ' "$pins"
}

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
stage="$work/stage"
mkdir -p "$stage"

# fetch <component> <library>...: download the pinned archive, verify its SHA-256, and stage the
# named libraries. On Linux each is linked under its full version too, which cuDNN asks for first when it opens its parts:
# without that name here, the loader takes a cuDNN installed on the system beside ours, and the process crashes (cr-538).
fetch() {
    local component="$1"
    shift
    local url sha pkg dir lib src full
    local patterns=()
    url="$(pin "${component}_url")"
    sha="$(pin "${component}_sha256")"
    if [[ -z "$url" || ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
        echo "error: missing [cuda_runtime.${platform}] ${component}_url / ${component}_sha256 in $pins" >&2
        exit 1
    fi
    pkg="$work/${url##*/}"
    dir="$work/$component"
    mkdir -p "$dir"
    curl -fsSL --retry 5 --retry-all-errors -o "$pkg" "$url"
    printf '%s  %s\n' "$sha" "$pkg" | sha256sum --check --strict --quiet
    case "$pkg" in
        *.tar.xz)
            for lib in "$@"; do patterns+=("*/lib*/${lib}*"); done
            tar -xJf "$pkg" -C "$dir" --wildcards "${patterns[@]}" '*/LICENSE'
            ;;
        *.zip)
            for lib in "$@"; do patterns+=("*/bin/x64/${lib}"); done
            unzip -q -o "$pkg" "${patterns[@]}" '*/LICENSE' -d "$dir"
            ;;
        *) echo "error: unsupported archive $pkg" >&2; exit 1 ;;
    esac
    for lib in "$@"; do
        src="$(find "$dir" -name "$lib" ! -path '*/stubs/*' -print -quit)"
        [[ -n "$src" ]] || { echo "error: $lib missing from $url" >&2; exit 1; }
        cp -L "$src" "$stage/$lib"
        chmod 0755 "$stage/$lib"
        if [[ "$platform" == linux-* ]]; then
            full="$(basename "$(readlink -f "$src")")"
            [[ "$full" == "$lib".* ]] || { echo "error: $lib has no full version in $url" >&2; exit 1; }
            ln -s "$lib" "$stage/$full"
        fi
    done
    install -m 0644 "$(find "$dir" -name LICENSE -print -quit)" "$stage/LICENSE-${component}.txt"
    rm -rf "$pkg" "$dir"
}

fetch cudart "${cudart[@]}"
fetch cublas "${cublas[@]}"
fetch nvrtc "${nvrtc[@]}"
fetch cudnn "${cudnn[@]}"

# cuDNN opens its parts by the names in its own files, so a part missing from the list above would only show on a card.
opened="$(cd "$stage" && LC_ALL=C grep -aohE 'libcudnn[a-z0-9_]*\.so|cudnn[a-z0-9_]*\.dll' "${cudnn[@]}" | sort -u || true)"
[[ "$opened" == *cudnn_graph* ]] || { echo "error: cuDNN's files don't name their parts any more" >&2; exit 1; }
for part in $opened; do
    case "$part" in *cudnn_adv* | *cudnn_ext*) continue ;; esac
    [[ " ${cudnn[*]} " == *" $part"[.\ ]* ]] || { echo "error: cuDNN opens $part, which isn't packed" >&2; exit 1; }
done

if [[ "$platform" == linux-* ]]; then
    # The files stay as NVIDIA made them: its licence allows passing them on only unmodified, and patchelf 0.18 misaligned
    # two of them (cr-538).
    "${crate_dir}/scripts/check_linux_floor.sh" "$stage"/*.so.*

    # Every bundled ELF resolves its CUDA siblings from the bundle and links nothing forbidden.
    for f in "$stage"/*.so.*; do
        dyn="$(readelf -d "$f")"
        while IFS= read -r needed; do
            case "$needed" in
                *python* | *torch*)
                    echo "error: ${f##*/} needs forbidden $needed" >&2
                    exit 1
                    ;;
                libcudart* | libcublas* | libnvrtc* | libcudnn*)
                    [[ -e "$stage/$needed" ]] || { echo "error: ${f##*/} needs unbundled $needed" >&2; exit 1; }
                    grep -qE '\((RPATH|RUNPATH)\).*[$]ORIGIN' <<< "$dyn" || { echo "error: ${f##*/} lacks an \$ORIGIN RPATH" >&2; exit 1; }
                    ;;
            esac
        done < <(sed -nE 's/.*\(NEEDED\).*\[(.*)\]$/\1/p' <<< "$dyn")
    done
fi

mkdir -p "$(dirname "$out")"
mapfile -t files < <(cd "$stage" && LC_ALL=C ls -1)
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --format=gnu \
    -C "$stage" -cf - "${files[@]}" | gzip -n > "$out"
(cd "$stage" && LC_ALL=C ls -l "${files[@]}") >&2
