#!/usr/bin/env bash
# cr-583 with the real packages, without a card: a computer with the RC's files takes this build. What moves, what is downloaded, whose cuDNN opens?
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }; R="-R cozy-creator/cozy-creator"; sudo rm -rf /usr/local/lib/android /opt/hostedtoolcache/CodeQL
w=$RUNNER_TEMP/w; mkdir -p "$w/home" "$w/dl"; export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo} RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
old=$(gh release view rc-0.30.0 $R --json assets --jq '[.assets[]|select(.name|test("^cozy-.*linux-x86_64$"))]|sort_by(.createdAt)|last.name'); gh release download rc-0.30.0 $R -p "$old" -O "$w/old"
gh release download kernel-blobs-925cc723789d $R -p 'KERNEL-PINS-*.toml' -O "$w/pins.toml"
COZY_KERNEL_PINS_FILE="$w/pins.toml" cargo build --locked -p cozy --bin cozy --features strict-kernel-pins-linux-x86_64 > "$O/build.log" 2>&1 || { tail -30 "$O/build.log"; exit 1; }
cp target/debug/cozy "$w/new"; chmod +x "$w/old" "$w/new"
printf '#!/bin/sh\necho "8.9, NVIDIA GeForce RTX 4090"\n' > "$w/nvidia-smi"; chmod +x "$w/nvidia-smi"; export HOME="$w/home" PATH="$w:$PATH"
take() { cp "$w/$1" "$w/next"; mv "$w/next" "$w/cozy"; say "$("$w/cozy" --version)"; }
rx() { cat /sys/class/net/*/statistics/rx_bytes | paste -sd+ | bc; }
doing() { b=$(rx); t=$(date +%s); "$w/cozy" "$@" > "$O/last.txt" 2>&1; e=$?; cat "$O/last.txt" >> "$O/all.txt"; grep -i -E "gpu|sidecar|cudnn|NVIDIA|error|refus" "$O/last.txt" | cut -c1-260 | tee -a "$O/result"; say "  exit $e, $(($(date +%s) - t)) s, $((($(rx) - b) / 1000000)) MB received"; }
S=$HOME/.cozy/sidecars
show() { say "  beside the kernels: $(ls -A "$S"/v*/ | grep -cE 'lib(cudnn|cublas|cudart|nvrtc)|cuda-runtime') of NVIDIA's; packages: $(ls -A "$S/cuda-runtime" 2>/dev/null | cut -c1-12 | tr '\n' ' '), $(ls "$S"/cuda-runtime/*/ 2>/dev/null | wc -l) files; $(du -sm "$S" | cut -f1) MB in all"; }
say "== the RC's build installs"; take old; doing doctor --install-gpu; show
say "== this build, doctor --install-gpu"; take new; doing doctor --install-gpu; show
say "== and once more"; doing doctor --install-gpu; show
gh release download kernel-blobs-925cc723789d $R -p 'cuda-runtime-linux-x86_64-*.tar.gz' -O "$w/dl/p.tgz"; mkdir "$w/dl/p"; tar -xzf "$w/dl/p.tgz" -C "$w/dl/p"; f=$(dirname "$(find "$w/dl/p" -name 'libcudnn.so.9*' | head -1)")
say "== the moved package and the published archive: $(sha256sum "$w/dl/p.tgz" | cut -c1-12), $(ls "$f" | wc -l) files; diff: $(diff -rq "$f" "$S"/cuda-runtime/*/ 2>&1 | head -5; echo "end")"
say "== nothing there, this build installs"; pkill -9 -x cozy; sleep 1; rm -rf "$S"; doing doctor --install-gpu; show
find "$HOME" -name '*.log' -size -20M -exec cat {} + > "$O/cozy.log" 2>/dev/null; exit 0
