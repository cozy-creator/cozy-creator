"""How large the logs of Calcifer's own database and the engine's list of runs get while runs follow each other as fast as they can."""
import os
os.environ.update(KINDS="none")
import signal, threading
from lib import *
h = Home("home-state", os.environ["COZY_MINE"]); package(h); h.start(); p = Project(h, "state", plain=True)
check("a run answers", (o := p.echo("first")).code == 0, o)
stop, ran, failed = time.time() + 150, [0] * 8, []
def go(k):
    while time.time() < stop:
        o = p.echo(f"{k} {ran[k]} " + "x" * 2000); ran[k] += 1
        if o.code != 0: failed.append(str(o)[-600:])
threads = [threading.Thread(target=go, args=(k,)) for k in range(8)]; [t.start() for t in threads]; most = {}
while any(t.is_alive() for t in threads):
    for f in (h.dir / ".cozy").rglob("*-wal"):
        try: most[f] = max(most.get(f, 0), f.stat().st_size)
        except OSError: pass
    most["project"] = max(most.get("project", 0), (p.dir / "project.db-wal").stat().st_size if (p.dir / "project.db-wal").exists() else 0)
    time.sleep(.2)
say(sum(ran), "runs,", len(failed), "failed", failed[:2])
for f, size in most.items(): say(f"{size / 1e6:8.1f} MB at most", f, "" if f == "project" else f"beside {Path(str(f)[:-4]).stat().st_size / 1e6:.1f} MB")
h.kill(signal.SIGTERM); finish()
