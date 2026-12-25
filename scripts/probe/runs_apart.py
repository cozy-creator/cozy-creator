"""How many runs a project gets through with each build, in turn on one machine, eight at a time."""
import os
os.environ.update(KINDS="none")
import random, signal, threading
from lib import *
HOMES = {side: Home("home-" + side, os.environ[f"COZY_{side.upper()}"]) for side in ("rc", "mine")}; package(HOMES["mine"]); PS = {}
for side, h in HOMES.items(): h.start(); PS[side] = Project(h, "runs-" + side, plain=True); check(f"{side}: a run answers", (o := PS[side].echo("first")).code == 0, o)
took, failed, rounds, most = {"rc": [], "mine": []}, [], {"rc": [], "mine": []}, {"rc": 0, "mine": 0}
def go(side, k, stop, mine):
    while time.time() < stop:
        o = PS[side].echo(f"{k} " + "x" * 2000); mine.append(o.ms)
        if o.code != 0: failed.append(str(o)[-600:])
for turn in range(8):
    order = ["rc", "mine"]; turn % 2 and order.reverse()
    for side in order:
        got = []; stop = time.time() + 30; threads = [threading.Thread(target=go, args=(side, k, stop, got)) for k in range(8)]; [t.start() for t in threads]; [t.join() for t in threads]
        f = PS[side].dir / "project.db-wal"; size = f.stat().st_size / 1e6 if f.exists() else 0; most[side] = max(most[side], size)
        took[side] += got; rounds[side].append(len(got)); say(f"{side}: {len(got)} runs, log {size:.1f} MB")
for side, t in took.items(): t.sort(); say(f"{side}: {len(t)} runs {rounds[side]}, each {t[len(t) // 2]:.0f} ms at the median, {t[len(t) * 9 // 10]:.0f} at the 90th percentile, {t[len(t) * 99 // 100]:.0f} at the 99th, the longest {', '.join(f'{x:.0f}' for x in t[-8:])}; the log at most {most[side]:.1f} MB")
check("no run fails", not failed, failed[:2])
for h in HOMES.values(): h.kill(signal.SIGTERM)
finish()
