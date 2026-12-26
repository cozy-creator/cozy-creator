#!/usr/bin/env bash
set -uo pipefail
O=$RUNNER_TEMP/out; export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo} RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}; H=$(mktemp -d)
T=local::tests::a_start_goes_on_when_its_caller_leaves; T2=local::tests::a_run_waiting_for_the_start_stays_queued_when_calcifer_stops
one() { HOME=$H timeout 900 cargo test --locked -p calcifer --lib -- --exact ${1:-$T}; }
for i in 1 2 3 4 5 6 7 8 9 10; do one >> "$O/ten.log" 2>&1 || echo "FAIL round $i" | tee -a "$O/result"; done; for i in 1 2 3 4 5; do one $T2 >> "$O/five.log" 2>&1 || echo "FAIL stop round $i" | tee -a "$O/result"; done
echo "a stop while a run waits: $(grep -c "^test result: ok. 1 passed" "$O/five.log") of 5 rounds pass" | tee -a "$O/result"
perl -0pi -e 's/tokio::spawn\(async move \{\n                let me = going/self.spawn(async move {\n                let me = going/' crates/calcifer/src/machines.rs; git diff --stat | cat; one $T2 > "$O/without2.log" 2>&1; echo "the same with the start among close's tasks: exit $? (must not be 0)" | tee -a "$O/result"; grep -A3 "panicked" "$O/without2.log" | head -5 | tee -a "$O/result"; git checkout -q -- crates
python3 - <<'P'
p='crates/calcifer/src/machines.rs'; s=open(p).read()
a=s.index("        if let Some(done) = begin {\n            let going = LocalStart"); b=s.index("    async fn start_local(")
s=s[:a]+"""        let _ = (begin, start);
        let going = LocalStart(self.clone());
        let _starting = self.local.starting.lock().await;
        let up = self.start_local().await;
        drop(going);
        up
    }

"""+s[b:]
open(p,'w').write(s)
P
git diff --stat | cat; one > "$O/without.log" 2>&1; without=$?; tail -25 "$O/without.log"
git checkout -q -- crates; ten=$(grep -c "^test result: ok. 1 passed" "$O/ten.log"); echo "with the change: $ten of 10 rounds pass; without: exit $without (must not be 0)" | tee -a "$O/result"; grep -E "panicked|STORE_BUSY|another machine" "$O/without.log" | head -4 | tee -a "$O/result"
HOME=$H timeout 1500 cargo test --locked --no-fail-fast -p calcifer --lib -- --skip a_routed_tool_is_not_pinned_to_the_machine_its_routing_rented > "$O/all.log" 2>&1; all=$?; tail -30 "$O/all.log"; grep "^test result" "$O/all.log" | tee -a "$O/result"
echo "whole library: exit $all; the test with the start inside its caller: exit $without (must not be 0)" | tee -a "$O/result"
[ "$all" = 0 ] && [ "$without" != 0 ] && ! grep -q FAIL "$O/result"
