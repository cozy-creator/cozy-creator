#!/usr/bin/env bash
# The library again at this head, and the chat's test that failed once: here and without this branch's change.
set -uo pipefail
O=$RUNNER_TEMP/out; export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo} RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}; H=$(mktemp -d)
C=project::chat_work_tests::it_stops_when_it_gets_nowhere
all() { HOME=$H timeout 1500 cargo test --locked --no-fail-fast -p calcifer --lib -- --skip a_routed_tool_is_not_pinned_to_the_machine_its_routing_rented > "$O/all-$1.log" 2>&1; e=$?; grep "^test result\|^test .*FAILED" "$O/all-$1.log" | tee -a "$O/result"; echo "whole library, $1: exit $e" | tee -a "$O/result"; return $e; }
all first; r1=$?; b0=$PWD; all second; r2=$?
rounds() { b=$PWD/$(ls -t target/debug/deps/calcifer-* | grep -v '\.' | head -1); n=0; for i in $(seq 40); do (cd crates/calcifer && HOME=$H timeout 300 "$b" --exact $C) >> "$O/chat-$1.log" 2>&1 && n=$((n+1)); done; echo "$C, $1: $n of 40 pass" | tee -a "$O/result"; }
rounds here
base=$(git merge-base HEAD origin/rc/0.30.0 2> /dev/null || git rev-parse HEAD~1); git checkout -q "$base" -- crates && HOME=$H cargo test --locked -p calcifer --lib --no-run > "$O/base.log" 2>&1; rounds "without the change ($(git rev-parse --short $base))"
[ $r1 = 0 ] && [ $r2 = 0 ]
