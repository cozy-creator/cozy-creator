"""A lock aimed at the moment between a run's settled row and its driver's end, on instrumented builds of both: each side's own delays
are learned as it goes, so that a slower `cozy` still asks in time."""
import collections, re
from lib import *
N = int(os.environ.get("N", "100")); MARKS = Path("/tmp/marks")
for side in ("COZY_RC", "COZY_MINE"):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); h.start(); package(h); p = Project(h, side.lower()); p.echo("warm")
    said, run_ms, lock_ms, inside, refused = collections.Counter(), [], [], 0, 0
    median = lambda v, d: sorted(v[-15:])[len(v[-15:]) // 2] if v else d
    def marks(): return sorted((int(m[1]), m[2].strip()) for m in re.finditer(r"(\d{16}) ([A-Za-z][^\n]*)", MARKS.read_text()))
    for i in range(8):  # what a run takes here, unlocked
        MARKS.unlink(missing_ok=True); begun = time.time(); p.echo(f"alone{i}"); time.sleep(0.2)
        run_ms.append(dict((b, a) for a, b in marks())["last batch recorded"] / 1e3 - begun * 1e3)
    for i in range(N):
        MARKS.unlink(missing_ok=True);
        wait = max(0, median(run_ms, 150) - median(lock_ms, 60) + (i % 16 - 4))
        r = h.popen("run", f"{T}/pkg/module.wasm/echo", f"input=CANARY{i}", "--json", cwd=p.dir); begun = time.time()
        while (time.time() - begun) * 1e3 < wait: time.sleep(0.0002)
        asked = time.time(); l = p.lock(); r.communicate(timeout=100); time.sleep(0.3)
        t = marks(); at = {b: a for a, b in t}
        if "last batch recorded" in at: run_ms.append(at["last batch recorded"] / 1e3 - begun * 1e3)
        if "LOCK operating" in at: lock_ms.append(at["LOCK operating"] / 1e3 - asked * 1e3)
        ended = next((a for a, b in t if b.startswith("LOCK ended 0")), None)
        settled = max((a for a, b in t if b.startswith("project commit") and a < at.get("settle returned", 0)), default=None)
        hit = bool(ended and settled and "driver gone" in at and settled < ended < at["driver gone"]); no = "project_busy" in l.out + l.err
        inside += hit; refused += no; said[("in the window" if hit else "outside it") + (", refused" if no else ", locked" if l.code == 0 else f", {l.code}")] += 1
        if no: said["refused, and locked by itself"] += p.vault().get("state") == "locked"
        for _ in range(100):
            if p.vault().get("state") == "locked": break
            time.sleep(0.05)
        p.unlock()
    say(side, dict(said), f"a lock takes {median(lock_ms, 0):.0f} ms to be asked for, a run {median(run_ms, 0):.0f} ms to its last word")
finish()
