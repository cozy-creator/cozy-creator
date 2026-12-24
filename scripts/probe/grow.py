"""What one run adds to a project's `payloads`, and what it added to `journal/` on the RC."""
import collections, sqlite3
from lib import *
for side in ("COZY_MINE", "COZY_RC"):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); package(h)
    p = None; seen = collections.Counter(), collections.Counter()
    def rows():
        area = p.dir / ".vault-machine"; n, b = collections.Counter(), collections.Counter()
        kind = lambda c: ":".join(x for x in c.split(":") if not x.isdigit() and len(x) < 20)
        if side == "COZY_MINE":
            db = sqlite3.connect(area / "objects.sqlite3"); got = db.execute("select context,length(body) from payloads").fetchall(); db.close()  # or its lock keeps the engine out
            for c, size in got: n[kind(c)] += 1; b[kind(c)] += size
        else:
            for f in (area / "journal").glob("*"): j = json.loads(f.read_text()); n[kind(j["context"])] += 1; b[kind(j["context"])] += f.stat().st_size
        return n, b, sum(f.stat().st_size for f in area.glob("objects.sqlite3*"))
    h.start(); p = Project(h, side.lower(), plain=True); p.echo("x"); say("one run", len(p.runs())); h.kill(signal.SIGTERM); say("stopped"); last = rows()
    for size, times in ((20, 1), (20, 5), (10_000, 1), (60_000, 1)):
        h.start()
        for i in range(times): o = p.cozy("run", f"{T}/pkg/module.wasm/echo", "input=" + "y" * size, "--json", timeout=60); say(side, size, i, o.code, f"{o.ms:.0f} ms"); check(f"{side} {size} B", o.code == 0, o) if o.code else None
        h.kill(signal.SIGTERM); now = rows()
        say(side, f"{times} run(s) of {size} B add per run: rows", {k: (now[0][k] - last[0][k]) / times for k in now[0]}, "bytes", {k: (now[1][k] - last[1][k]) / times for k in now[1]}, "in all", sum((now[0] - last[0]).values()) / times, sum((now[1] - last[1]).values()) / times, "file", (now[2] - last[2]) / times); last = now
finish()
