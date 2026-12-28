#!/usr/bin/env bash
# cl-1611's follow-ups: the library, the chat's test 60 times, and the update's test without each half of the change
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }; export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo} RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}; H=$(mktemp -d)
U=rc::tests::an_update_asked_before_the_last_one_is_not_done_after_it; C=project::chat_work_tests::it_stops_when_it_gets_nowhere; F=crates/calcifer/src/update.rs
HOME=$H timeout 2400 cargo test --locked --no-fail-fast -p calcifer --lib > "$O/all.log" 2>&1; a=$?; grep -E "^error|^warning: unused|^test result|^test .*FAILED|panicked at" -A5 "$O/all.log" | head -80 | tee -a "$O/result"; say "library: exit $a"; grep -q "^error" "$O/all.log" && exit 1
b=$PWD/$(ls -t target/debug/deps/calcifer-* | grep -v '\.' | head -1); n=0; for i in $(seq 60); do (cd crates/calcifer && HOME=$H timeout 300 "$b" --exact $C) >> "$O/chat.log" 2>&1 && n=$((n+1)); done; say "$C: $n of 60 pass"
without() { cp $F "$O/update.rs"; python3 -I - "$1" <<'P'
import sys
p='crates/calcifer/src/update.rs'; s=open(p).read()
a,b={'the end':("if by_hand => return Err(superseded())","if false => return Err(superseded())"),'the locks':("entry(name.to_owned())","entry(String::new())")}[sys.argv[1]]
assert s.count(a)==1; open(p,'w').write(s.replace(a,b))
P
  HOME=$H timeout 900 cargo test --locked -p calcifer --lib --no-run > "$O/without.log" 2>&1 || { tail -20 "$O/without.log"; }; HOME=$H timeout 90 cargo test --locked -p calcifer --lib -- --exact $U > "$O/without-$1.log" 2>&1; say "without $1: exit $? (124: it waits for ever)"; grep -E "panicked|goes on|superseded" -A2 "$O/without-$1.log" | head -8 | tee -a "$O/result"; cp "$O/update.rs" $F; }
without "the end"; without "the locks"; exit $a
