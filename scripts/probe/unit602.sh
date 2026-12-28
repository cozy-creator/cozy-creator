#!/usr/bin/env bash
# cr-602: RelayVSR with cuda and all targets, its tests
set -uo pipefail
O=$RUNNER_TEMP/out; bad=0; say() { echo "$*" | tee -a "$O/result"; }
step() { local n=$1 c; shift; if "$@" > "$O/$n.log" 2>&1; then c=0; else c=$?; bad=1; fi; say "$n: exit $c"; grep -E "^error|^test result|panicked|FAILED|^failures" -A12 "$O/$n.log" | head -90 | tee -a "$O/result"; }
git log -1 --format='%H %s' | tee -a "$O/result"
step tests cargo test --locked -p relayvsr --lib -- --test-threads 4
step check-cuda cargo check --locked -p relayvsr --features cuda --all-targets
step clippy cargo clippy --locked -p relayvsr --features cuda --all-targets
grep -E "crates/models/relayvsr/src/(wan_vsr|tests|pipeline).rs" -B6 -A8 "$O/clippy.log" | head -60 >> "$O/result"
exit $bad
