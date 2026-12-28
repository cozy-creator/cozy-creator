#!/usr/bin/env bash
# cr-761: the shared model session with its tests, strassen's, the models that take a LoRA, the whole workspace
set -uo pipefail
O=$RUNNER_TEMP/out; bad=0; say() { echo "$*" | tee -a "$O/result"; }
step() { local n=$1 c; shift; if "$@" > "$O/$n.log" 2>&1; then c=0; else c=$?; bad=1; fi; say "$n: exit $c"; grep -E "^error|^test result|panicked|FAILED|^failures|merged_weights|give_ram|a_need_for_ram" -A8 "$O/$n.log" | head -60 | tee -a "$O/result"; }
git log -1 --format='%H %s' | tee -a "$O/result"
step check-cuda cargo check --locked -p strassen-model --features strassen/cuda --all-targets
step tests cargo test --locked -p strassen-model -p strassen -p varena --lib -- --test-threads 4
step models cargo test --locked -p qwen-image-2 -p minimax-h3 -p flux-3-klein --lib -- --test-threads 4
step invariants bash scripts/ci/check-strassen-invariants.sh
step clippy cargo clippy --locked -p strassen-model -p strassen --features strassen/cuda --lib
grep -E "exec_core.rs|adapter_cache.rs" -B6 -A8 "$O/clippy.log" | head -40 >> "$O/result"
step workspace cargo check --locked --workspace --all-targets
exit $bad
