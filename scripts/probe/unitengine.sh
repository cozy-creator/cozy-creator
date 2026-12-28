#!/usr/bin/env bash
# the engine's library tests
set -uo pipefail
O=$RUNNER_TEMP/out; git log -1 --format='%H %s' | tee -a "$O/result"
if cargo test --locked -p engine --lib -- --test-threads 4 > "$O/engine.log" 2>&1; then c=0; else c=$?; fi
echo "engine: exit $c" | tee -a "$O/result"; grep -E "^error|^test result|panicked|FAILED|^failures" -A8 "$O/engine.log" | head -90 | tee -a "$O/result"; exit $c
