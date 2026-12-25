#!/usr/bin/env bash
# The same question for the CUDA runtime the RC ships today.
set -euo pipefail
K=$PWD/crates/strassen-kernels p=linux-x86_64; w=$(mktemp -d); mkdir "$w/new" "$w/old" "$w/inc" "$w/src" "$w/win"
pin() { awk -v s="[cuda_runtime.$1]" '/^\[/{i=($0==s)} i&&/_url/{gsub(/.*= "|"$/,"");print}' $K/TOOLCHAIN-PINS.toml; }
curl -fsSL "$(pin $p | grep cudnn-)" | tar -xJ -C "$w/src" --wildcards '*/include/*'
curl -fsSL https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-f4d535c87a87/cuda-runtime-linux-x86_64-f4d535c87a87.tar.gz | tar -xz -C "$w/old"; ls -l "$w/old"
h=$(find "$w/src" -name cudnn.h -print -quit); cp "$(dirname "$h")"/cudnn*.h "$w/inc/"; rm -rf "$w/src"
img=$(awk -F'"' '/^cuda_container_image/{print $2; exit}' $K/TOOLCHAIN-PINS.toml)
docker run --rm -v "$PWD:/r:ro" -v "$w:/w" --entrypoint bash "$img" -c 'set -e; dnf -q -y install gcc-toolset-13-gcc-c++ >/dev/null 2>&1; . /opt/rh/gcc-toolset-13/enable; g++ -std=c++20 -O2 -fPIC -shared -static-libstdc++ -I/r/crates/strassen-kernels/csrc/include -I/r/crates/strassen-kernels/csrc/shims -I/usr/local/cuda/include -I/w/inc -o /w/libshim.so /r/probe/tramp.cpp -ldl; gcc -O1 -w -o /w/who /r/probe/who.c -ldl'
docker rmi -f "$img" >/dev/null
cp "$w/libshim.so" "$w/new/"; cp "$w/libshim.so" "$w/old/"
cat > "$w/in.sh" <<'I'
S=/w/new; O=/w/old; L=/usr/lib/x86_64-linux-gnu; export DEBIAN_FRONTEND=noninteractive
t() { echo " $1"; shift; env "$@" || true; }
all() { t "as an executor" LD_LIBRARY_PATH=$O:$1 /w/who $O/libshim.so $O; }
echo "== $(. /etc/os-release; echo $PRETTY_NAME), no cuDNN on the system"; all ""
apt-get -qq update >/dev/null; apt-get -qq install -y curl ca-certificates >/dev/null 2>&1; curl -fsSLo /tmp/k.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb; dpkg -i /tmp/k.deb >/dev/null; apt-get -qq update >/dev/null
for v in 9.12.0.46-1 9.29.0.40-1; do apt-get -qq install -y --allow-downgrades --no-install-recommends libcudnn9-cuda-13=$v >/dev/null 2>&1; ldconfig; echo "== the system has cuDNN $v: $(ldconfig -p | grep -c libcudnn) names"; all ""; done
I
docker run --rm -v "$w:/w" ubuntu:24.04 bash /w/in.sh
