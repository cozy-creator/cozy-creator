#!/usr/bin/env bash
# cr-595: strassen with cuda and all targets, its tests, the models that keep keys and values, the whole workspace
set -uo pipefail
O=$RUNNER_TEMP/out; bad=0; say() { echo "$*" | tee -a "$O/result"; }
step() { local n=$1 c; shift; if "$@" > "$O/$n.log" 2>&1; then c=0; else c=$?; bad=1; fi; say "$n: exit $c"; grep -E "^error|^test result|panicked|FAILED|^failures" -A8 "$O/$n.log" | head -60 | tee -a "$O/result"; }
git log -1 --format='%H %s' | tee -a "$O/result"
step check-cuda cargo check --locked -p strassen --features cuda --all-targets
step relayvsr-cuda cargo check --locked -p relayvsr -p qwen-image-2 --features relayvsr/cuda,qwen-image-2/cuda --all-targets
step strassen cargo test --locked -p strassen --lib -- --test-threads 4
step models cargo test --locked -p qwen-image-2 -p minimax-h3 -p flux-3-klein -p strassen-model -p relayvsr --lib -- --test-threads 4
step invariants bash scripts/ci/check-strassen-invariants.sh
step clippy cargo clippy --locked -p strassen --features cuda --lib
grep -E "kv_cache.rs|facade/(host|request|session_host)" -B6 -A8 "$O/clippy.log" | head -60 >> "$O/result"
step workspace cargo check --locked --workspace --all-targets
grep -hE "^warning: (unused|field|method|function|associated|variant)" -A4 "$O/check-cuda.log" "$O/workspace.log" | grep -E "^warning|-->" | paste - - | sort | uniq -c | head -40 >> "$O/result"
exit $bad
