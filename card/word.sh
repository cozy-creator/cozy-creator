#!/bin/bash
# word.sh <build>: does the engine start when one waiting run's record holds a word it doesn't know, as after going back a version?
# It deletes ~/.cozy, so it runs nowhere but on a GitHub runner.
[ "${GITHUB_ACTIONS:-}" = true ] && [ "$HOME" = /home/runner ] || { echo "only on a GitHub runner"; exit 2; }
W=$RUNNER_TEMP/w; rm -rf $W; mkdir -p $W; n=0; OLD=$PATH
new() { n=$((n+1)); P=$W/p$n; (cd $W && timeout 60 cozy new "$P" --unencrypted --no-open --json 2>&1 | tail -c 200 | grep -i error); }
ask() { (cd "$1" && timeout ${2:-15} cozy run qwen4/ask --on local 'messages:=[{"role":"user","text":"Say hello."}]' max_tokens=1 2>&1 | tail -c 300 | tr '\n' ' '); echo; }
log() { grep -rhaE "WARN|ERROR" ~/.cozy --include='*log*' 2>/dev/null | tail -n ${1:-12} | cut -c1-420 | sed 's/^/  LOG /'; }
ours() { for d in /proc/[0-9]*; do e=$(readlink $d/exe 2>/dev/null) || continue; case "$e" in */cozy|*/cozy\ *|"$HOME"/.cozy/*) echo ${d#/proc/};; esac; done; }
stop() { kill -9 $(ours); for i in $(seq 40); do [ -n "$(ours)" ] || return 0; sleep 0.5; done; echo "still there"; }

say() { grep -rhaE "ERROR|unknown variant|refus|can't start|didn't start|exited|boot" ~/.cozy --include='*log*' 2>/dev/null | tail -n 14 | cut -c1-400 | sed 's/^/  LOG /'; }
rows() { python3 - "$1" <<'P'
import json,os,sqlite3,sys
f=os.path.expanduser("~/.cozy/machine/var/lib/cozy/engine/execution/executions.sqlite3"); c=sqlite3.connect(f)
have={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
for (i,state,rec) in c.execute("select id,state,record from executions order by id").fetchall():
    r=json.loads(rec); inv=r.get("invocation",{}); kept=c.execute("select count(*) from run_specs where execution=?",(i,)).fetchone()[0]
    print("  row",i,state,repr(r.get("waiting_reason"))[:80],inv.get("package"),inv.get("entrypoint"),"project" if inv.get("local_private") else "no project","kept request" if kept else "","priority",inv.get("priority"))
    if sys.argv[1]!="-" and state=="queued" and not inv.get("local_private") and kept:
        if sys.argv[1]: inv["priority"]=sys.argv[1]
        else: inv.pop("priority",None)
        c.execute("update executions set record=? where id=?",(json.dumps(r),i)); print("    its record now has priority",repr(sys.argv[1]))
        # A run of a newer kind has the word in the request kept for the next start too.
        (k,)=c.execute("select spec from run_specs where execution=?",(i,)).fetchone(); d=json.loads(k)
        if sys.argv[1]: d["spec"]["priority"]=sys.argv[1]
        else: d["spec"].pop("priority",None)
        c.execute("update run_specs set spec=? where execution=?",(json.dumps(d).encode() if isinstance(k,bytes) else json.dumps(d),i)); print("    and its kept request; it came with access:",d.get("access"))
c.commit()
P
}
rm -rf ~/.cozy; export PATH=$1:$OLD; hash -r; echo "#### $(cozy --version | head -1)"; new; echo "  before: $(ask $P 20)"
(timeout 30 cozy model install qwen/qwen3.5-9b@0.2.2 --on local -y > $W/install.txt 2>&1 &); sleep 14; stop; tail -c 300 $W/install.txt; echo
echo "#### the same build again, nothing changed (control)"; rows -; new; echo "  a new project: $(ask $P 25)"; stop; say
echo "#### one waiting run says a word it doesn't know"; rows later; : > $W/mark; find ~/.cozy -name '*log*' -type f -exec truncate -s0 {} +; for i in 1 2; do new; echo "  a new project, try $i: $(ask $P 40)"; done; timeout 20 cozy machine show local 2>&1 | head -12; timeout 20 cozy machine logs local -n 12 2>&1 | cut -c1-300; timeout 20 cozy machine ls 2>&1 | head -4; timeout 20 cozy logs -n 20 2>&1 | cut -c1-300; say; stop
echo "#### the word taken out again"; rows ""; new; echo "  a new project: $(ask $P 25)"; stop
