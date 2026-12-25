#!/bin/bash
# Throwaway: how long the processor plans FLUX.3's first step. $1: "" or --release
set -euo pipefail
nproc; grep -m1 'model name' /proc/cpuinfo
cargo test --locked ${1:-} -p flux-3-klein --lib audit_speed -- --ignored --nocapture --test-threads=1 2>&1 | grep -E '^AUDIT|^error|panicked|test result|^  *-->'
