#!/usr/bin/env bash
# The CUDA runtime's package on computers with a cuDNN of their own: does every part come from Cozy's folder?
set -euo pipefail
K=$PWD/crates/strassen-kernels p=linux-x86_64; w=$(mktemp -d); mkdir "$w/new" "$w/old" "$w/inc" "$w/src" "$w/win"
pin() { awk -v s="[cuda_runtime.$1]" '/^\[/{i=($0==s)} i&&/_url/{gsub(/.*= "|"$/,"");print}' $K/TOOLCHAIN-PINS.toml; }
echo "== what NVIDIA packs"; u=$(pin $p | grep cudnn-); curl -fsSL "$u" | tar -xJ -C "$w/src" --wildcards '*/lib*/*.so*' '*/include/*'
find "$w/src" -name '*.so*' ! -path '*/stubs/*' -printf '%11s %P %l\n' | sort -k2
bash $K/scripts/bundle_cuda_runtime.sh $p "$w/new.tar.gz"; tar -xzf "$w/new.tar.gz" -C "$w/new"; ls -l "$w/new"; du -sm "$w/new"; wc -c "$w/new.tar.gz"; rm "$w/new.tar.gz"
cp -l "$w"/new/* "$w/old/"; find "$w/old" -type l -delete; echo "without the links: $(ls "$w/old" | tr '\n' ' ')"
echo "== names of libraries inside each file"; for f in "$w"/new/*.so.*; do [ -L "$f" ] || echo "${f##*/}: $(strings -n 5 "$f" | grep -oE '(lib)?[A-Za-z0-9_-]+\.so(\.[0-9%d.]+)?$' | grep -vE '^(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|ld-linux.*)\.so' | sort -u | tr '\n' ' ')"; done
echo "== the same on Windows"; for u in $(pin windows-x86_64); do curl -fsSL -o "$w/z.zip" "$u"; unzip -q -o "$w/z.zip" '*/bin/x64/*.dll' -d "$w/win"; rm "$w/z.zip"; done
find "$w/win" -name '*.dll' -printf '%11s %f\n' | sort -k2
for f in $(find "$w/win" -name '*.dll'); do echo "${f##*/}: $( (strings -n 5 "$f"; strings -n 5 -el "$f") | grep -oiE '[A-Za-z0-9_%.-]*(cudnn|nvrtc|cublas|cudart|nvcuda)[A-Za-z0-9_%.-]*\.dll|[A-Za-z0-9_]*%[A-Za-z0-9_%]*\.dll' | sort -u | tr '\n' ' ')"; done; rm -rf "$w/win"
h=$(find "$w/src" -name cudnn.h -print -quit); cp "$(dirname "$h")"/cudnn*.h "$w/inc/"; rm -rf "$w/src"
docker run --rm -e U="$(pin $p | grep cudart-)" -v "$PWD:/r:ro" -v "$w:/w" ubuntu:22.04 bash -c 'set -e; apt-get -qq update >/dev/null; apt-get -qq install -y g++ curl ca-certificates xz-utils >/dev/null 2>&1; mkdir /tmp/c; curl -fsSL "$U" | tar -xJ -C /tmp/c --strip-components=1; I="-I/r/crates/strassen-kernels/csrc/include -I/r/crates/strassen-kernels/csrc/shims -I/w/inc -I/tmp/c/include"; g++ -std=c++20 -O2 -fPIC -shared -static-libstdc++ $I -o /w/libshim.so /r/probe/tramp.cpp -ldl; gcc -O1 -w -o /w/who /r/probe/who.c -ldl'
cp "$w/libshim.so" "$w/new/"; cp "$w/libshim.so" "$w/old/"
cat > "$w/in.sh" <<'I'
S=/w/new; O=/w/old; L=/usr/lib/x86_64-linux-gnu; export DEBIAN_FRONTEND=noninteractive
t() { echo " $1"; shift; env "$@" || true; }
all() { t "a) as an executor" LD_LIBRARY_PATH=$S:$1 /w/who $S/libshim.so $S names; t "b) the shim alone, no search path" /w/who $S/libshim.so $S; t "c) the package as it was" LD_LIBRARY_PATH=$O:$1 /w/who $O/libshim.so $O; }
echo "== $(. /etc/os-release; echo $PRETTY_NAME), no cuDNN on the system"; all ""
apt-get -qq update >/dev/null; apt-get -qq install -y curl ca-certificates >/dev/null 2>&1; curl -fsSLo /tmp/k.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb; dpkg -i /tmp/k.deb >/dev/null; apt-get -qq update >/dev/null
for v in 9.12.0.46-1 9.29.0.40-1; do apt-get -qq install -y --allow-downgrades --no-install-recommends libcudnn9-cuda-13=$v >/dev/null 2>&1; echo "== the system has cuDNN $v: $(ldconfig -p | grep -c libcudnn) names"; all ""; done
echo "== and libcublas, NVRTC and the CUDA runtime"; apt-get -qq install -y --no-install-recommends cuda-libraries-13-2 >/dev/null 2>&1 || apt-get -qq install -y --no-install-recommends libcublas-13-2 cuda-nvrtc-13-2 cuda-cudart-13-2 2>&1 | tail -2; ldconfig; ldconfig -p | grep -E 'libcublas|libnvrtc|libcudart'; all ""
echo "== the system's files under a newer version's names (9.30.0)"; for f in $L/libcudnn*.so.9.29.0; do mv $f ${f%.29.0}.30.0; done; ldconfig; ls $L | grep cudnn.*30 | tr '\n' ' '; echo; all ""
echo "== and another cuDNN in LD_LIBRARY_PATH"; mkdir /other; cp $L/libcudnn*.so.9.30.0 /other; (cd /other; for f in *; do ln -s $f ${f%.30.0}; ln -s $f ${f%.30.0}.29.0; done); all /other
I
docker run --rm -v "$w:/w" ubuntu:24.04 bash /w/in.sh
