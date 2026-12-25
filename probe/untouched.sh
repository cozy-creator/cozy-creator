#!/usr/bin/env bash
# The CUDA runtime as it is packed now: is each file NVIDIA's own byte for byte, does it load, and does NVRTC find its
# builtins (a) with the library folder in LD_LIBRARY_PATH, as an executor has it, (b) through the shim alone, (c) without either?
set -euo pipefail
H=$PWD/probe K=$PWD/crates/strassen-kernels a=$(uname -m) p=linux-$(uname -m)
w=$(mktemp -d); mkdir "$w/new" "$w/src" "$w/inc"
bash $K/scripts/bundle_cuda_runtime.sh $p "$w/new.tar.gz"; sha256sum "$w/new.tar.gz" | cut -c1-64; tar -xzf "$w/new.tar.gz" -C "$w/new"; rm "$w/new.tar.gz"
awk -v s="[cuda_runtime.$p]" '/^\[/{i=($0==s)} i&&/_url/{gsub(/.*= "|"$/,"");print}' $K/TOOLCHAIN-PINS.toml | while read -r u; do curl -fsSL --retry 5 --retry-all-errors "$u" | tar -xJ -C "$w/src" --wildcards '*/lib*/*.so*' '*/include/*' '*/LICENSE' || true; done
n=0; for f in "$w"/new/*.so.*; do s=$(find "$w/src" -name "${f##*/}" ! -path '*/stubs/*' -print -quit); cmp "$(readlink -f "$s")" "$f" && n=$((n+1)); done; echo "$n of $(ls "$w"/new/*.so.* | wc -l) libraries are NVIDIA's own, byte for byte"
(cd "$w/new"; wc -c LICENSE-*; for l in cudart cublas nvrtc cudnn; do for d in "$w"/src/*; do if cmp -s "$d/LICENSE" LICENSE-$l.txt; then echo "LICENSE-$l.txt is ${d##*/}'s"; fi; done; done)
cp "$(find "$w/src" -name cudnn.h -print -quit)" "$w/inc/"; cp "$(dirname "$(find "$w/src" -name cudnn.h -print -quit)")"/cudnn*.h "$w/inc/"; rm -rf "$w/src"
img=$(awk -F'"' '/^cuda_container_image/{print $2; exit}' $K/TOOLCHAIN-PINS.toml); echo "$img"
docker run --rm -v "$PWD:/r:ro" -v "$w:/w" --entrypoint bash "$img" -c 'set -e; dnf -q -y install gcc-toolset-13-gcc-c++ >/dev/null 2>&1; . /opt/rh/gcc-toolset-13/enable; g++ -std=c++20 -O2 -Wall -Wextra -fPIC -shared -static-libstdc++ -I/r/crates/strassen-kernels/csrc/include -I/r/crates/strassen-kernels/csrc/shims -I/usr/local/cuda/include -I/w/inc -o /w/new/libshim.so /r/probe/tramp.cpp -ldl; gcc -O1 -w -o /w/both /r/probe/both.c -ldl; gcc -O1 -o /w/dl8 /r/probe/dl.c -ldl'
$K/scripts/check_linux_floor.sh "$w"/new/libshim.so && echo "the shim passes the check"
for i in almalinux:8 ubuntu:20.04 debian:11 rockylinux:9 ubuntu:22.04 debian:12 ubuntu:24.04; do docker pull -q $i >/dev/null; echo "== $i"; docker run --rm -v "$w:/w" $i sh -c '
  ldd --version | head -1; echo "  libgcc has $(grep -aoE "GCC_[0-9]+(\.[0-9]+)*" $(ls /lib/*-linux-gnu/libgcc_s.so.1 /lib64/libgcc_s.so.1 2>/dev/null | head -1) | sort -Vu | tail -3 | tr "\n" " ")"
  /w/dl8 $(ls /w/new/* | grep -v shim) | awk "/loads/{n++} /FAILS/{print} END{print \"  \" n \" of 12 load\"}"
  echo " a) LD_LIBRARY_PATH"; LD_LIBRARY_PATH=/w/new /w/both - /w/new/libnvrtc.so.13; echo " b) the shim"; /w/both /w/new/libshim.so /w/new/libnvrtc.so.13; echo " c) neither"; /w/both - /w/new/libnvrtc.so.13' 2>&1 | cut -c1-200 || true; done
