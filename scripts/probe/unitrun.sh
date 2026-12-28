#!/usr/bin/env bash
# cr-622: does the merge compile with CUDA, and do strassen's tests pass?
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }
cargo check --locked -p strassen --features cuda --lib --tests --examples > "$O/check.log" 2>&1; say "check: exit $?"; grep -E "^(error|warning: unused)" -A12 "$O/check.log" | head -120 | tee -a "$O/result"
cargo clippy --locked -p strassen --features cuda --lib > "$O/clippy.log" 2>&1; grep -E "gpu_merge.rs" -B6 -A8 "$O/clippy.log" | head -60 | tee -a "$O/result"
cargo test --locked -p strassen --lib > "$O/test.log" 2>&1; say "tests: exit $?"; grep -E "^test result|FAILED|panicked" "$O/test.log" | head -20 | tee -a "$O/result"
cargo test --locked -p strassen --features cuda --lib gpu_merge > "$O/merge.log" 2>&1; say "merge test: exit $?"; grep -E "^test |^test result|panicked|^error" -A3 "$O/merge.log" | head -30 | tee -a "$O/result"
