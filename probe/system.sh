#!/usr/bin/env bash
# The CUDA runtime's package on computers with a cuDNN of their own: does every part come from Cozy's folder?
set -euo pipefail
K=$PWD/crates/strassen-kernels p=linux-x86_64; w=$(mktemp -d); mkdir "$w/new" "$w/old" "$w/inc" "$w/src" "$w/win"
pin() { awk -v s="[cuda_runtime.$1]" '/^\[/{i=($0==s)} i&&/_url/{gsub(/.*= "|"$/,"");print}' $K/TOOLCHAIN-PINS.toml; }
echo "== what NVIDIA packs"; u=$(pin $p | grep cudnn-); curl -fsSL "$u" | tar -xJ -C "$w/src" --wildcards '*/lib*/*.so*' '*/include/*'
find "$w/src" -name '*.so*' ! -path '*/stubs/*' -printf '%11s %P %l\n' | sort -k2
bash $K/scripts/bundle_cuda_runtime.sh $p "$w/new.tar.gz"; tar -xzf "$w/new.tar.gz" -C "$w/new"; ls -l "$w/new"; du -sm "$w/new"; wc -c "$w/new.tar.gz"; rm "$w/new.tar.gz"
cp -al "$w"/new/* "$w/old/"; find "$w/old" -type l -delete; echo "without the links: $(ls "$w/old" | tr '\n' ' ')"
h=$(find "$w/src" -name cudnn.h -print -quit); cp "$(dirname "$h")"/cudnn*.h "$w/inc/"; rm -rf "$w/src"
img=$(awk -F'"' '/^cuda_container_image/{print $2; exit}' $K/TOOLCHAIN-PINS.toml)
docker run --rm -v "$PWD:/r:ro" -v "$w:/w" --entrypoint bash "$img" -c 'set -e; dnf -q -y install gcc-toolset-13-gcc-c++ >/dev/null 2>&1; . /opt/rh/gcc-toolset-13/enable; g++ -std=c++20 -O2 -fPIC -shared -static-libstdc++ -I/r/crates/strassen-kernels/csrc/include -I/r/crates/strassen-kernels/csrc/shims -I/usr/local/cuda/include -I/w/inc -o /w/libshim.so /r/probe/tramp.cpp -ldl; gcc -O1 -w -o /w/who /r/probe/who.c -ldl'
docker rmi -f "$img" >/dev/null
cp "$w/libshim.so" "$w/new/"; cp "$w/libshim.so" "$w/old/"
cat > "$w/in.sh" <<'I'
S=/w/new; O=/w/old; L=/usr/lib/x86_64-linux-gnu; export DEBIAN_FRONTEND=noninteractive
t() { echo " $1"; shift; env "$@" || true; }
all() { t "a) as an executor" LD_LIBRARY_PATH=$S:$1 /w/who $S/libshim.so $S names; t "b) the shim alone, no search path" /w/who $S/libshim.so $S; t "c) the package as it was" LD_LIBRARY_PATH=$O:$1 /w/who $O/libshim.so $O; }
echo "== $(. /etc/os-release; echo $PRETTY_NAME), no cuDNN on the system"; all ""
apt-get -qq update >/dev/null; apt-get -qq install -y curl ca-certificates >/dev/null 2>&1; curl -fsSLo /tmp/k.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb; dpkg -i /tmp/k.deb >/dev/null; apt-get -qq update >/dev/null
for v in 9.12.0.46-1 9.29.0.40-1; do apt-get -qq install -y --allow-downgrades --no-install-recommends libcudnn9-cuda-13=$v >/dev/null 2>&1; ldconfig; echo "== the system has cuDNN $v: $(ldconfig -p | grep -c libcudnn) names"; all ""; done
for f in $S/libcudnn*.so.9; do cmp $f $L/${f##*/} && echo "  ${f##*/} is byte for byte the one of the Ubuntu package"; done
echo "== and libcublas, NVRTC and the CUDA runtime"; apt-get -qq install -y --no-install-recommends cuda-libraries-13-2 >/dev/null 2>&1 || apt-get -qq install -y --no-install-recommends libcublas-13-2 cuda-nvrtc-13-2 cuda-cudart-13-2 2>&1 | tail -2; ldconfig; ldconfig -p | grep -E 'libcublas|libnvrtc|libcudart'; all ""
echo "== the system's files under a newer version's names (9.30.0)"; for f in $L/libcudnn*.so.9.29.0; do mv $f ${f%.29.0}.30.0; done; ldconfig; ls $L | grep cudnn.*30 | tr '\n' ' '; echo; all ""
echo "== and another cuDNN in LD_LIBRARY_PATH"; mkdir /other; cp $L/libcudnn*.so.9.30.0 /other; (cd /other; for f in *; do ln -s $f ${f%.30.0}; ln -s $f ${f%.30.0}.29.0; done); all /other
I
docker run --rm -v "$w:/w" ubuntu:24.04 bash /w/in.sh
