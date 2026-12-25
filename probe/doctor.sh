#!/usr/bin/env bash
# Somebody with the files of an earlier build runs `cozy doctor --install-gpu` with a newer one: what gets replaced?
set -euo pipefail
R=https://github.com/cozy-creator/cozy-creator/releases/download
w=$(mktemp -d); mkdir "$w/home"
sudo mount -t tmpfs -o size=3400M,uid=$(id -u) tmpfs "$w/home"
curl -fsSL -o "$w/old" "$R/rc-0.30.0/cozy-0.30.0-rc.284%2Bgc5cce22e-linux-x86_64"
curl -fsSL -o "$w/pins.toml" "$R/kernel-blobs-f4d535c87a87/KERNEL-PINS-f4d535c87a87.toml"
COZY_KERNEL_PINS_FILE="$w/pins.toml" cargo build --locked -p cozy --bin cozy --features strict-kernel-pins-linux-x86_64
cp target/debug/cozy "$w/new"; chmod +x "$w/old" "$w/new"
printf '#!/bin/sh\necho "8.9, NVIDIA GeForce RTX 4090"\n' > "$w/nvidia-smi"; chmod +x "$w/nvidia-smi"
export HOME="$w/home" PATH="$w:$PATH"
# The background service runs the installed cozy, so both builds take the same path, as an update leaves them.
take() { cp "$w/$1" "$w/next"; mv "$w/next" "$w/cozy"; "$w/cozy" --version; }
doctor() { "$w/cozy" doctor --install-gpu 2>&1 | grep -i -E "gpu|sidecar|install|calcifer  " || true; }
show() { (cd "$S" && sha256sum libstrassen_kernels_sm89.so libcudart.so.13 | cut -c1-90; echo "stamp $(cat .cuda-runtime.sha256)"); }
echo "== the earlier build installs"; take old; doctor
S=$(dirname "$(find "$HOME/.cozy" -name libstrassen_kernels_sm89.so | head -1)"); echo "${S#"$w"}"; show
echo "== its runtime becomes one of another digest"; printf x >> "$S/libcudart.so.13"; printf '%064d' 0 > "$S/.cuda-runtime.sha256"; show
echo "== the earlier build again"; doctor; show
echo "== the newer build, with too little room"; take new; df -h --output=size,avail "$HOME" | tail -1; doctor; show
echo "left behind: $(find "$HOME/.cozy/tmp" -type f 2>/dev/null | wc -l) files; $(du -sh "$S" | cut -f1) in the folder"
sudo mount -o remount,size=8G "$HOME"
echo "== the newer build"; doctor; show
ls -l "$S" | grep LICENSE || true
echo "== the newer build again"; t=$(date +%s); doctor; echo "$(($(date +%s) - t)) s"; show
grep -A8 -E 'x86_64-unknown-linux-gnu' "$w/pins.toml" | grep -E "sm89|cuda-runtime|sha256" | head -40
