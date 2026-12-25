"""Throwaway (cl-1631): a whole Calcifer on any system is killed and leaves a project's log. The next one opens it, has every edit, and takes more."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
COZY, T = sys.argv[1], Path(sys.argv[2]); T.mkdir(parents=True, exist_ok=True); FAILS = []
def say(*a): print(*a, flush=True)
def check(what, ok, detail=""): ok or FAILS.append(what); say("PASS" if ok else "FAIL", what, "" if ok else str(detail)[:1500])
def cozy(*a, cwd=None, stdin=None):
    try: p = subprocess.run([COZY, *map(str, a)], cwd=cwd or T, input=stdin, text=True, capture_output=True, timeout=120, encoding="utf-8", errors="replace"); return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as x: return "timeout", str(x.stdout), str(x.stderr)
P = T / "left"; c, o, e = cozy("new", P, "--unencrypted", "--no-open", "--json"); check("the project is made", c == 0, (c, o, e))
def edit(name):
    c, o, e = cozy("apply", "-f", "-", cwd=P, stdin=f'{name}:\n  kind: text\n  text: "{name} {"x" * 700}"\n'); return c, (o + e)[-400:]
def files(): return {f.name: f.stat().st_size for f in P.iterdir() if f.name.startswith("project.db")}
def pid(): return json.loads((Path.home() / ".cozy/run/calcifer.lock.holder").read_text())["pid"]
def kill():
    was = pid()
    subprocess.run(["taskkill", "/F", "/PID", str(was)], capture_output=True) if os.name == "nt" else os.kill(was, 9)
    time.sleep(1); return was
saved = []
for turn in range(3):
    for n in range(6):
        name = f"e{turn}x{n}"; c, said = edit(name); saved.append(name) if c == 0 else say("  refused:", name, said)
    was = kill(); left = files(); say(f"turn {turn}: Calcifer {was} killed; left {left}"); check(f"turn {turn}: a log is left", left.get("project.db-wal", 0) > 0, left)
    # The next one is started by the first of several who look at the project and write to it at once.
    looks = [threading.Thread(target=cozy, args=("get", "--json"), kwargs={"cwd": P}) for _ in range(3 * (turn > 0))]; [t.start() for t in looks]
    begun = time.time(); c, said = edit(f"after{turn}"); saved.append(f"after{turn}") if c == 0 else None; check(f"turn {turn}: it takes an edit after {time.time() - begun:.1f} s", c == 0, said); [t.join() for t in looks]
    c, o, e = cozy("get", "--json", cwd=P); there = [n["name"] for n in json.loads(o).get("nodes", [])] if c == 0 else []; check(f"turn {turn}: every edit is there ({len(saved)})", sorted(there) == sorted(saved), (saved, there, e)); say(f"  now {files()}, Calcifer {pid()}")
time.sleep(4); say("  closed:", files()); c, o, e = cozy("status", "--json", cwd=P); say("  warnings:", str((json.loads(o) if c == 0 else {}).get("warnings"))[:600])
for f in (Path.home() / ".cozy").rglob("*.log*"):
    if f.is_file():
        for line in f.read_text(errors="replace").splitlines():
            if "its log stays" in line or "refused a part" in line or "checkpoint" in line: say("  LOG", f.name, line[-300:])
kill(); say("FAILED" if FAILS else "all good", FAILS); sys.exit(bool(FAILS))
