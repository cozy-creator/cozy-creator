#!/bin/bash
# refuse.sh <build dir>...: when does an engine refuse a new project's run with private_storage_recovery? On a runner without a GPU: each run sent waits.
# It deletes ~/.cozy, so it runs nowhere but on a GitHub runner.
[ "${GITHUB_ACTIONS:-}" = true ] && [ "$HOME" = /home/runner ] || { echo "only on a GitHub runner"; exit 2; }
W=$RUNNER_TEMP/w; mkdir -p $W; n=0
# Cozy's processes by the file they run: a daemon may go by another name, and `pkill cozy` left the engine running over a deleted folder.
ours() { for d in /proc/[0-9]*; do e=$(readlink $d/exe 2>/dev/null) || continue; case "$e" in */cozy|*/cozy\ *|"$HOME"/.cozy/*) echo ${d#/proc/};; esac; done; }
end() { local p; p=$(ours); echo "  ends ($1): $(for x in $p; do echo "$x $(cat /proc/$x/comm)"; done | tr '\n' ',')"; [ -z "$p" ] || kill -$1 $p; for i in $(seq 40); do [ -n "$(ours)" ] || return 0; sleep 0.5; done; echo "  still there: $(ours)"; }
new() { n=$((n+1)); P=$W/p$n; (cd $W && timeout 60 cozy new "$P" --unencrypted --no-open --json >/dev/null 2>$W/err) || { echo "  NEW FAILED $(tail -c 300 $W/err)"; }; }
ask() { (cd "$1" && timeout ${2:-12} cozy run qwen4/ask --on local 'messages:=[{"role":"user","text":"Say hello."}]' max_tokens=1 2>&1 | tail -c 260 | tr '\n' ' '); echo; }
full() { (cd "$1" && timeout 20 cozy run show 1 --json --full 2>&1 | python3 -c 'import json,sys
t=sys.stdin.read()
try: r=json.loads(t); r=r.get("run",r); print({k:r.get(k) for k in ("status","machine_state","error","progress","created_at_ms","started_at_ms","settled_at_ms","gpu")})
except ValueError: print(t[-300:])'); }
records() { for f in $(find ~/.cozy $W -name '*.db' -size +0 2>/dev/null | head -12); do python3 - "$f" <<'P'
import sqlite3,sys
f=sys.argv[1]
try:
    c=sqlite3.connect(f"file:{f}?mode=ro",uri=True)
    for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall():
        cols=[x[1] for x in c.execute(f"pragma table_info({t})")]
        if "state" in cols and t.startswith(("exec","run")):
            keep=[k for k in cols if k in ("id","state","error","process","processes","custody_root","started_at_ms","ended_at_ms","pid","birth")]
            for row in c.execute(f"select {','.join(keep)} from {t} limit 6"): print("  DB",f.replace("/home/runner/",""),t,dict(zip(keep,(str(v)[:160] for v in row))))
except sqlite3.Error as e: print("  DB",f,e)
P
done; }
cause() { grep -rhaE "CAUSE|couldn't be written|recovery|unwritten|can't be" ~/.cozy --include='*log*' --include='*.jsonl' 2>/dev/null | tail -n ${1:-8} | cut -c1-500; }
said() { echo "  the first run: $(full $A)"; echo "  the newest project's: $(full $P)"; cause | sed 's/^/  LOG /'; ls ~/.cozy ~/.cozy/machine 2>/dev/null | tr '\n' ' '; echo; }
after() { echo "## $1"; eval "$2"; for k in 1 2; do new; echo "  new project $k: $(ask $P)"; done; said; }
export PATH=$1:$PATH; hash -r; echo "#### $1 $(cozy --version 2>&1 | head -1)"; new; A=$P
echo "  the model comes: $(ask $A 420)"; echo "  with it here: $(ask $A 15)"; cozy machine evict local -y 2>&1 | tail -n 1; (cd $A; for i in 1 2 3; do cozy run qwen4/ask --on local --detach 'messages:=[{"role":"user","text":"Say hello."}]' max_tokens=1 >/dev/null 2>&1; done); sleep 5; said
waiting() { (cd $A; cozy run flux-3-klein --on local --detach "prompt=a red kite $RANDOM" 2>&1 | tail -n 1 | cut -c1-160); sleep 2; }
engine() { for x in $(ours); do ls -l /proc/$x/fd 2>/dev/null | grep -q "executions.sqlite3" && echo $x; done; }
alone() { local x=$(engine); echo "  the engine alone ends: $x ($(tr "\\0" " " < /proc/$x/cmdline | cut -c1-80)), beside it $(for y in $(ours); do cat /proc/$y/comm; done | sort | uniq -c | tr '\n' ' ')"; kill -9 $x; }
for k in 1 2 3; do waiting; after "the engine alone killed with a run on its way, $k" alone; done
waiting; after "asked to stop (SIGTERM) with a run on its way" "end TERM"
waiting; after "killed (SIGKILL) with a run on its way" "end KILL"
waiting; after "killed, the first project's folder deleted" "end KILL; rm -rf \$A"
after "the machine's folder deleted while it runs" "rm -rf ~/.cozy/machine"
after "killed, its folder deleted" "end KILL; rm -rf ~/.cozy/machine"
end KILL
