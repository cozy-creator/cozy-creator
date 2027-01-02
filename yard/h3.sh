#!/bin/bash
# H3's sparse block, its fingerprint and its whole plan, here and on the RC.
set -uo pipefail
BASE=$1
print() {
  python3 /tmp/print.py
  cargo test -p minimax-h3 --lib h3_dit_block_sol_int8 -- --nocapture > /tmp/log 2>&1; x=$?
  grep -E '^(FINGERPRINT|PLAN)' /tmp/log > "$1"; [ $x = 0 ] || { grep -E '^error|panicked' -A8 /tmp/log | head -40; exit 1; }
}
cp yard/print.py /tmp/print.py
print /tmp/after; git checkout -q -f "$BASE" -- crates; print /tmp/before
wc -c /tmp/before /tmp/after; head -1 /tmp/after | cut -c1-200
cmp /tmp/before /tmp/after && echo "H3 SAME PLAN"
