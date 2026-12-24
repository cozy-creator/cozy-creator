"""Item 3: kills, then a lock."""
import os
from lib import *
h = Home("home", os.environ["COZY_MINE"])
say(h.cozy("--version").out.strip())
say(h.start())
package(h)
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"

# 1
p = Project(h, "one"); say(p.new)
a = word("first"); o = p.echo(a); say(o)
if not check("1 a run completes in an encrypted project, no GPU", o.code == 0 and a in o.out, o):
    say(p.cozy("machine", "ls", "--json")); say(p.cozy("status", "--json"))
    for f in (h.dir/".cozy").rglob("*.log"): print("-----", f); print(f.read_text(errors="replace")[-6000:])
    finish()
say("vault", p.vault()); v = p.view()
for d, _, files in os.walk(v):
    for f in files: print("   view:", os.path.relpath(os.path.join(d, f), v), os.path.getsize(os.path.join(d, f)))
before = p.snapshot(); print(json.dumps(before, indent=1)[:9000])
check("1 its log is in its record", a in json.dumps(before), "")
o = p.lock(); check("1 it locks", o.code == 0 and p.vault().get("state") == "locked", o); say(f"lock {o.ms:.0f} ms")
hit, seen = leaks(p.dir, a); check(f"1 no plaintext in the project folder ({seen} files)", not hit, hit)
hit, seen = leaks(h.dir, a); check(f"1 no plaintext in Cozy's home ({seen} files)", not hit, hit)
o = p.unlock(); check("1 it unlocks", o.code == 0, o)
after = p.snapshot(); check("1 the run and its logs read the same", not differ(before, after) and before, differ(before, after))
b = word("second"); o = p.echo(b); check("1 it runs again", o.code == 0 and b in o.out, o)
if FAILS: finish()

def settled(tag):
    left = [r for r in p.runs() if r.get("status", r.get("state")) not in ("completed", "failed", "canceled", "cancelled")]
    check(f"{tag}: no run is left unfinished", not left, left)

def locked(tag, o):
    ok = check(f"{tag}: the lock is not refused", o.code == 0 and p.vault().get("state") == "locked", o)
    u = p.unlock()
    return ok & check(f"{tag}: it unlocks", u.code == 0, u)

# Three ended runs and one a lock ended.
for i in range(3): p.echo(word(f"r{i}"))
p.echo(word("ended"), "spin", "--detach"); time.sleep(3); locked("3 first", p.lock())
last = p.runs()[0]; say("the run the lock ended", last)

# 3
base = p.snapshot()
def same(tag):
    now = p.snapshot(); d = differ(base, {k: v for k, v in now.items() if k in base}); check(f"{tag}: every earlier run reads the same", not d, d[:8])
    w = word("again"); o = p.echo(w); check(f"{tag}: it runs again", o.code == 0 and w in o.out, o)
p.echo(word("x"))
ex = processes("__cozy_runtime"); say("executors", ex)
for pid, _ in ex: os.kill(pid, signal.SIGKILL)
locked("3 executor killed, idle", p.lock()); same("3 executor killed, idle")
p.echo(word("x"), "spin", "--detach"); time.sleep(3)
for pid, _ in processes("__cozy_runtime"): os.kill(pid, signal.SIGKILL)
locked("3 executor killed in a run", p.lock()); settled("3 executor killed in a run"); same("3 executor killed in a run")
for tag, going, first in (("idle", False, "start"), ("idle, lock first", False, "lock"), ("in a run", True, "start"), ("in a run, lock first", True, "lock")):
    w = word("kill"); p.echo(w, "spin" if going else "echo", *(["--detach"] if going else [])); time.sleep(3 if going else 0)
    say("killed Calcifer", h.kill(), "left:", [c[:120] for _, c in processes("cozy")], "vault files", os.listdir(p.dir))
    if first == "start": h.start(); say("vault after the restart", p.vault())
    tag = f"3 Calcifer killed {tag}"
    locked(tag, p.lock()); settled(tag); same(tag)
    hit, seen = leaks(p.dir, w) if p.lock().code == 0 else (["not locked"], 0); check(f"{tag}: no plaintext on disk", not hit, hit); p.unlock()
# The view's own process ends under an open database.
fs = [x for x in processes("securefs") + processes("project-mount")]; say("mounts", fs)
finish()
