#!/usr/bin/env bash
# cr-583: NVIDIA's package in its own folder. $NEW = check | test | rc
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }
M=machine::local_sidecars::tests; K=$M::a_package_is_whole_wherever_its_install_is_killed; F=crates/engine/src/machine/local_sidecars.rs
sudo apt-get install -y -qq strace > /dev/null 2>&1; strace -V | head -1
if [ "$NEW" = rc ]; then
  cp $F /tmp/new.rs; git fetch -q --depth 1 origin rc/0.30.0; git checkout -q FETCH_HEAD; say "RC $(git rev-parse --short HEAD)"; python3 -I "$RUNNER_TEMP/rcpkg.py" /tmp/new.rs
  timeout 3000 cargo test --locked -p engine --lib -- --exact --include-ignored --nocapture --test-threads=1 $M::a_second_version_downloads_nothing $K > "$O/rc.log" 2>&1; e=$?
  grep -E "^error|FAULT|points|^test |^test result|panicked" -A1 "$O/rc.log" | head -150 | tee -a "$O/result"; say "exit $e (must not be 0)"; exit 0
fi
timeout 3000 cargo test --locked --no-fail-fast -p platform -p api -p engine -p strassen-kernels -p cli --lib --bins -- --test-threads=4 > "$O/libs.log" 2>&1; a=$?
grep -E "^error|^test .*FAILED|^test result|panicked at|^warning: unused" -A6 "$O/libs.log" | head -150 | tee -a "$O/result"; say "libraries: exit $a"
grep -q "^error\[E" "$O/libs.log" && exit 1
timeout 1500 cargo test --locked -p engine --lib -- --exact --ignored --nocapture $K > "$O/kill.log" 2>&1; k=$?; grep -E "points|^test result|panicked" -A2 "$O/kill.log" | tee -a "$O/result"; say "killed at every point: exit $k"
timeout 1500 cargo check --locked --workspace --all-targets > "$O/check.log" 2>&1; c=$?; grep -E "^(error|warning)" -A6 "$O/check.log" | head -80 | tee -a "$O/result"; say "whole workspace: exit $c"
[ $a = 0 ] && [ $k = 0 ] && [ $c = 0 ]
