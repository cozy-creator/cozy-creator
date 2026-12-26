#!/bin/bash
# older.sh <newer build> <older build>: does the older engine start with the journal the newer one left, runs made ahead of time in it? (cl-1607)
# It deletes ~/.cozy, so it runs nowhere but on a GitHub runner.
[ "${GITHUB_ACTIONS:-}" = true ] && [ "$HOME" = /home/runner ] || { echo "only on a GitHub runner"; exit 2; }
W=$RUNNER_TEMP/w; rm -rf $W; mkdir -p $W; n=0; OLD=$PATH
new() { n=$((n+1)); P=$W/p$n; (cd $W && timeout 60 cozy new "$P" --unencrypted --no-open --json 2>&1 | tail -c 200 | grep -i error); }
ask() { (cd "$1" && timeout ${2:-15} cozy run qwen4/ask --on local 'messages:=[{"role":"user","text":"Say hello."}]' max_tokens=1 2>&1 | tail -c 300 | tr '\n' ' '); echo; }
words() { python3 - <<'P'
import glob,os,re,sqlite3
for f in glob.glob(os.path.expanduser("~/.cozy/**/*"),recursive=True)+glob.glob(os.environ["RUNNER_TEMP"]+"/w/**/*",recursive=True):
    try:
        if not os.path.isfile(f) or open(f,"rb").read(15)!=b"SQLite format 3": continue
        c=sqlite3.connect(f"file:{f}?mode=ro",uri=True); short=f.replace("/home/runner/","")
        for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall():
            rows=c.execute(f'select * from "{t}"').fetchall(); hits=[]
            for r in rows:
                s=" ".join(v.decode("utf8","replace") if isinstance(v,bytes) else str(v) for v in r)
                hits+=re.findall(r'"priority": ?"(\w+)"',s)
            if hits: print("  WORDS",short,t,len(rows),"rows",{w:hits.count(w) for w in set(hits)})
            if t=="executions":
                for r in rows[-8:]: print("   ",[str(v)[:60] for v in r][:8])
    except Exception as e: print("  ?",f[-60:],e)
P
}
log() { grep -rhaE "WARN|ERROR" ~/.cozy --include='*log*' 2>/dev/null | tail -n ${1:-12} | cut -c1-420 | sed 's/^/  LOG /'; }
ours() { for d in /proc/[0-9]*; do e=$(readlink $d/exe 2>/dev/null) || continue; case "$e" in */cozy|*/cozy\ *|"$HOME"/.cozy/*) echo ${d#/proc/};; esac; done; }
stop() { kill -9 $(ours); for i in $(seq 40); do [ -n "$(ours)" ] || return 0; sleep 0.5; done; echo "still there"; }
rm -rf ~/.cozy; export PATH=$1:$OLD; hash -r; echo "#### newer: $(cozy --version | head -1)"; new; A=$P; echo "  $(ask $A 20)"
(cd $A; for i in 1 2 3; do cozy run flux-3-klein --on local --detach "prompt=a red kite $i" 2>&1 | tail -n 1 | cut -c1-200; cozy run qwen4/ask --on local --detach 'messages:=[{"role":"user","text":"Say hello '$i'."}]' max_tokens=1 2>&1 | tail -n 1 | cut -c1-200; done); sleep 8
timeout 20 cozy machine status local 2>&1 | head -30; stop; words; python3 - <<'P'
import glob,json,os,sqlite3
for f in glob.glob(os.path.expanduser("~/.cozy/**/*"),recursive=True)+glob.glob(os.environ["RUNNER_TEMP"]+"/w/**/*",recursive=True):
    if not os.path.isfile(f) or open(f,"rb").read(15)!=b"SQLite format 3": continue
    c=sqlite3.connect(f); t={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    if "executions" not in t: continue
    row=c.execute("select id,record from executions where state='queued' order by id desc limit 1").fetchone()
    if not row: continue
    r=json.loads(row[1]); r["invocation"].update(priority="batch",background=True,prepares=True)
    c.execute("update executions set record=? where id=?",(json.dumps(r),row[0]))
    for (e,s) in c.execute("select execution,spec from run_specs where execution=?",(row[0],)).fetchall() if "run_specs" in t else []:
        k=json.loads(s); k["spec"]["priority"]="batch"; c.execute("update run_specs set spec=? where execution=?",(json.dumps(k).encode() if isinstance(s,bytes) else json.dumps(k),e))
        print("  its kept request says batch too")
    c.commit(); print("  run",row[0],"in",f.replace(os.environ["HOME"],"~"),"says batch now, as a run made ahead of time does; private:",bool(r["invocation"].get("local_private")))
P
export PATH=$2:$OLD; hash -r; echo "#### older: $(cozy --version | head -1)"; new; echo "  a new project: $(ask $P 30)"; echo "  the first one: $(ask $A 30)"; timeout 20 cozy machine ls 2>&1 | head; log 15; stop
export PATH=$1:$OLD; hash -r; echo "#### the newer again"; new; echo "  a new project: $(ask $P 30)"; stop
