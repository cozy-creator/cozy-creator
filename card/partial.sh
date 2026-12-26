#!/bin/bash
# partial.sh <build> <kills>|exact: Cozy is killed while it downloads a model, again and again. Can it go on with the download each time? (tfs-330)
# A number: killed at any moment. exact: the engine is killed by strace as it asks for the first removal (`unlink`) or renaming, before that is done.
# It deletes ~/.cozy and ~/.cache/tensorfs, so it runs nowhere but on a GitHub runner.
[ "${GITHUB_ACTIONS:-}" = true ] && [ "$HOME" = /home/runner ] || { echo "only on a GitHub runner"; exit 2; }
W=$RUNNER_TEMP/w; T=~/.cache/tensorfs/tmp; rm -rf $W ~/.cozy ~/.cache/tensorfs; mkdir -p $W; export PATH=$1:$PATH; hash -r; echo "#### $(cozy --version | head -1)"
ours() { for d in /proc/[0-9]*; do e=$(readlink $d/exe 2>/dev/null) || continue; case "$e" in */cozy|*/cozy\ *|"$HOME"/.cozy/*) echo ${d#/proc/};; esac; done; }
stop() { kill -9 $(ours) 2>/dev/null; for _ in $(seq 40); do [ -n "$(ours)" ] || return 0; sleep 0.5; done; echo "still there"; }
protected() { find $T -name 'partial-*' ! -name '*.held' ! -perm -u+w 2>/dev/null; }
ask() { timeout $1 cozy run qwen4/ask --on local 'messages:=[{"role":"user","text":"Say hello."}]' max_tokens=1 2>&1; }
(cd $W && cozy new p --unencrypted --no-open --json >/dev/null 2>&1); cd $W/p; failed=0; hits=0
if [ "$2" = exact ]; then
  which strace >/dev/null || (sudo apt-get update && sudo apt-get install -y strace) >/dev/null 2>&1; strace -V | head -1
  count() { ls ~/.cache/tensorfs/blobs/*/* 2>/dev/null | grep -cE '^[0-9a-f]{64}$'; }
  state() { local j=0 b=0 f; for f in $(protected); do if [ -e $f.held ]; then j=$((j+1)); else b=$((b+1)); fi; done; echo "$j read-only with their journal, $b without"; }
  said() { grep -aoE 'IO_FAILED[^)]*\)?|failed \[[a-z_]*\]' ../said | sort -u | tr '\n' ' '; }
  for at in unlink rename; do for try in $(seq 6); do
    touch ../mark; (ask 90 > ../said &); for _ in $(seq 100); do e=$(for p in $(ours); do ls -l /proc/$p/fd 2>/dev/null | grep -q "tensorfs/tmp/partial-" && echo $p; done | head -1); [ -n "$e" ] && [ -n "$(find $T -name 'partial-*.held' -size +0 -newer ../mark 2>/dev/null | head -1)" ] && break; sleep 0.25; done
    [ $at = unlink ] && calls=unlink,unlinkat || calls=rename,renameat,renameat2
    [ -n "$e" ] || { echo "$at $try: nobody downloads"; stop; continue; }
    timeout 60 sudo strace -f -qq -o ../calls -e trace=$calls -e inject=$calls:signal=SIGKILL:when=1 -p $e >/dev/null 2>&1; [ -d /proc/$e ] && echo "  still runs"; stop; now=$(state); last=$(grep -aE "$at" ../calls | head -1 | sed -E 's/^[0-9]+ +//; s/([0-9a-f]{8})[0-9a-f]{56}/\1/g' | cut -c1-150); whole=$(count)
    (ask 25 > ../said &); sleep 12; stop; why=$(said); echo "$at $try: killed at $last"; echo "    left: $now. The next try: files whole $whole, then $(count) ${why:-"no failure"}" | cut -c1-420
    [ -z "$why" ] || { failed=$((failed+1)); for f in $(protected); do echo "    deleted by hand: $(basename $f | cut -c1-16)"; rm -f $f $f.held; done; }
  done; done; set -- "$1" 0
fi
for kill in $(seq $2); do
  before=$(protected | sort)
  (ask 60 > ../said &) ; sleep $((2 + kill % 4)).$((kill * 7 % 10)); stop
  why=$(grep -aoE 'IO_FAILED[^)]*\)?|failed \[[a-z_]*\]' ../said | sort -u | tr '\n' ' '); [ -z "$why" ] || failed=$((failed+1))
  new=$(comm -13 <(echo "$before") <(protected | sort) | grep -c .); hits=$((hits+new)); with=0; for f in $(protected); do [ -e $f.held ] && with=$((with+1)); done
  echo "kill $kill: $(ls ~/.cache/tensorfs/blobs/*/* 2>/dev/null | grep -cE '^[0-9a-f]{64}$') files whole, $(ls $T | grep -c 'held$') cut, $(protected | grep -c .) of them read-only ($with with a journal) $why" | cut -c1-330
done
echo "#### $failed tries failed after a kill; $hits of $2 kills at any moment left a read-only file"
echo "#### once more, not killed"; ask 600 | tail -c 420; echo "left over: $(ls $T | grep -c held) cut, $(protected | grep -c .) read-only"; stop
