#!/bin/bash
# Throwaway: who asks for each flush, and the parts of a run's time. $1: "" or --release
set -euo pipefail
sudo apt-get update -qq; sudo apt-get install -y -qq strace > /dev/null; nproc; grep -m1 'model name' /proc/cpuinfo
rustup target add wasm32-unknown-unknown
cargo build --locked -p hero-shot-workflow --lib --release --target wasm32-unknown-unknown 2>&1 | tail -5
curl -sSfL https://github.com/bytecodealliance/wasm-tools/releases/download/v1.263.0/wasm-tools-1.263.0-x86_64-linux.tar.gz | tar -xz -C "$RUNNER_TEMP"
"$RUNNER_TEMP/wasm-tools-1.263.0-x86_64-linux/wasm-tools" component new target/wasm32-unknown-unknown/release/hero_shot_workflow.wasm -o "$RUNNER_TEMP/maker.wasm"
cargo build --locked ${1:-} -p cozy --bin cozy --features dev-unpinned-kernels 2>&1 | tail -5
kind=debug; [ -z "${1:-}" ] || kind=release
mkdir -p "$RUNNER_TEMP/bin" "$RUNNER_TEMP/probe"; cp "target/$kind/cozy" "$RUNNER_TEMP/bin/cozy"; ls -la "$RUNNER_TEMP/bin"
export COZY=$RUNNER_TEMP/bin/cozy WASM=$RUNNER_TEMP/maker.wasm PROBE_DIR=$RUNNER_TEMP/probe
python3 -u scripts/probe/audit_save.py
