"""Item 2: locks at every moment of a run, on both builds: what each says, and whether the lock it promises happens."""
import collections
from lib import *
N = int(os.environ.get("N", "90"))
for side in ("COZY_MINE", "COZY_RC"):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); h.start(); package(h); p = Project(h, side.lower()); p.echo("warm")
    said, at, kept = collections.Counter(), collections.defaultdict(collections.Counter), 0
    marks = ["run.created", '"in_progress"', "starting", "CANARY", "encoding the outputs", "saving the outputs", "output_finished", "run.completed", None]
    for i in range(N):
        mark = marks[i % len(marks)]; r = h.popen("run", f"{T}/pkg/module.wasm/echo", f"input=CANARY{i}", "--json", cwd=p.dir); seen = []
        while mark:
            line = r.stdout.readline(); seen.append(line)
            if not line or mark in line: break
        time.sleep((i // len(marks)) * 0.002)
        l = p.lock(); state = p.vault().get("state"); error = ((l.json() or {}).get("error") or {})
        what = "locked" if l.code == 0 and state == "locked" else f"{error.get('code')}: {error.get('message')}"; said[what] += 1; at[mark][what[:40]] += 1
        if l.code:
            t = time.time()
            while p.vault().get("state") != "locked" and time.time() - t < 20: time.sleep(0.05)
            kept += p.vault().get("state") == "locked"; say(side, i, mark, what, "| then", p.vault().get("state"), f"after {time.time()-t:.2f} s")
        r.communicate(timeout=100); u = p.unlock()
        if u.code: check(f"{side} unlock {i}", False, u); break
    say(side, "locks said", dict(said)); say(side, "by moment", {str(k): dict(v) for k, v in at.items()})
    states = collections.Counter(r.get("status") for r in p.runs()); say(side, "runs", dict(states)); check(f"2 {side}: no run is left unfinished", not set(states) - {"completed", "canceled", "failed"}, states)
    check(f"2 {side}: no lock was refused for an open file", not any("programs using" in w for w in said), said)
    check(f"2 {side}: a lock that waits for a run's writing happens by itself", kept == sum(n for w, n in said.items() if w != "locked"), kept)
    o = p.echo("CANARYlast"); check(f"2 {side}: it runs after them all", o.code == 0, o)
finish()
