#!/usr/bin/env bash
# The real packages through Cozy's own code: the published one, then the new one over it, then the new one again.
set -euo pipefail
export PROBE_DIR=$(mktemp -d)
R=https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-f4d535c87a87
curl -fsSL -o "$PROBE_DIR/pins.toml" "$R/KERNEL-PINS-f4d535c87a87.toml"
curl -fsSL -o "$PROBE_DIR/earlier.tar.gz" "$(grep -oE "https://[^\"]*cuda-runtime-linux-x86_64[^\"]*tar.gz" "$PROBE_DIR/pins.toml" | head -1)"
tar -tvzf "$PROBE_DIR/earlier.tar.gz"
bash crates/strassen-kernels/scripts/bundle_cuda_runtime.sh linux-x86_64 "$PROBE_DIR/new.tar.gz"
cargo test --locked -p engine --lib probe_real_packages -- --ignored --nocapture
