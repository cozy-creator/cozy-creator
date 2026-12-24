"""Why a lock at a run's end is refused: each step's time, on instrumented builds of both."""
import collections, re
from lib import *
N = int(os.environ.get("N", "120")); MARKS = Path("/tmp/marks")
for side in ("COZY_MINE", "COZY_RC"):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); h.start(); package(h); p = Project(h, side.lower()); p.echo("warm")
    said, spans = collections.Counter(), collections.defaultdict(list)
    for i in range(N):
        MARKS.unlink(missing_ok=True)
        r = h.popen("run", f"{T}/pkg/module.wasm/echo", f"input=CANARY{i}", "--json", cwd=p.dir)
        while "saving the outputs" not in (line := r.stdout.readline()) and line: pass
        time.sleep(i % 30 * 0.001 * 1.0)
        l = p.lock(); r.communicate(timeout=100); time.sleep(0.2)
        what = "locked" if l.code == 0 else "REFUSED"; said[what] += 1
        t = sorted((int(m[1]), m[2].strip()) for m in re.finditer(r"(\d{16}) ([A-Za-z][^\n]*)", MARKS.read_text()))
        base = next((a for a, b in t if b == "last batch recorded"), t[0][0]); at = {b: a for a, b in t}
        for a, b in (("last batch recorded", "settle returned"), ("settle returned", "told"), ("told", "followed to the end"), ("followed to the end", "handed on"), ("handed on", "driver gone"), ("LOCK operating", "LOCK receipt kept")):
            if a in at and b in at: spans[f"{a} -> {b}"].append((at[b] - at[a]) / 1000)
        commit = next((a for a, b in t if b == "project commit" and a > base), None)
        if commit and "driver gone" in at: spans["the settled run seen -> driver gone"].append((at["driver gone"] - commit) / 1000)
        if "LOCK ended 0 run(s)" in at and "driver gone" in at:
            seen = max((a for a, b in t if b == "project commit" and a < at.get("settle returned", 0)), default=0); inside = seen < at["LOCK ended 0 run(s)"] < at["driver gone"]
            said["the lock looked between the settled run and its driver's end"] += inside
        if what == "REFUSED" or i < 12: say(side, i, what, f"{l.ms:.0f} ms:", "; ".join(f"{(a - base) / 1000:.1f} {b}" for a, b in t if -30000 < a - base < 200000))
        p.unlock()
    say(side, dict(said))
    for k, v in spans.items(): v.sort(); say(side, k, f"median {v[len(v)//2]:.1f} ms, most {v[-1]:.1f}, n={len(v)}")
finish()
