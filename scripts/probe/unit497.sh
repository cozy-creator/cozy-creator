#!/usr/bin/env bash
# cr-497: do the engine's tests pass, and does the whole workspace compile?
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }
for p in engine; do cargo test --locked -p $p --lib -- --test-threads 4 > "$O/$p.log" 2>&1; say "$p: exit $?"; grep -E "^error|^test result|FAILED|panicked" -A6 "$O/$p.log" | head -80 | tee -a "$O/result"; done
cargo clippy --locked -p engine -p cozy-runtime --lib > "$O/clippy.log" 2>&1; grep -E "gpu_service.rs|shell.rs|server.rs|warm_cache.rs" -B6 -A6 "$O/clippy.log" | head -80 >> "$O/result"
cargo check --locked --workspace --all-targets > "$O/check.log" 2>&1; say "check, the whole workspace: exit $?"; grep -E "^error" -A12 "$O/check.log" | head -100 | tee -a "$O/result"
