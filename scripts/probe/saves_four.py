"""cl-1631: whether a save got slower, or only the place where it lies: each build twice, each in a project of its own, by turns in a random order. Time of an edit (`cozy apply`), and the processor time that Calcifer takes for it."""
import os, random, statistics, math
os.environ.update(KINDS="none", SIDES="rc", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
FOUR = {"rc": HOMES["rc"], "mine": HOMES["mine"], "rc2": Home("home-rc2", os.environ["COZY_RC"]), "mine2": Home("home-mine2", os.environ["COZY_MINE"])}; PS = {}
for name, h in FOUR.items(): h.start(); installed(h, Project(h, f"{name}-first", True)); PS[name] = Project(h, f"{name}-plain", True)
def cpu(h): f = open(f"/proc/{h.pid()}/stat").read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) * 1e3 / os.sysconf("SC_CLK_TCK")
random.seed(1631); ROUNDS, N = 120, 10; took = {n: [] for n in FOUR}; all = {n: [] for n in FOUR}; bad = 0; before = {n: cpu(h) for n, h in FOUR.items()}
def sizes():
    out = []
    for n, p in PS.items():
        for f in sorted(p.dir.rglob("project.db*")): out.append(f"{n} {f.name} {f.stat().st_size / 1e6:.1f} MB")
        out.append(f"{n} all {sum(f.stat().st_blocks * 512 for f in p.dir.rglob('*') if f.is_file()) / 1e6:.1f} MB")
    return "; ".join(out) + f"; free {shutil.disk_usage(T / 'projects').free / 1e6:.0f} MB"
confirmed = {n: [] for n in FOUR}
for turn in range(ROUNDS):
    if turn % 10 == 0: say(f"round {turn}:", sizes())
    if bad: break
    for name in random.sample(list(FOUR), 4):
        one = []
        for n in range(N): began = time.time(); code, why = note(PS[name], f"note{turn}x{n}", 10 + n * 37 % 600); one.append((time.time() - began) * 1e3); bad += code != 0; code or confirmed[name].append(f"note{turn}x{n}"); code and say(f"{name}, round {turn}, edit {n}: {code} {why}")
        took[name].append(statistics.mean(one)); all[name] += one
check("all saved", bad == 0); say("at the end:", sizes())
for n, p in PS.items(): there = set(boxes(p)[0] or []); gone = [x for x in confirmed[n] if x not in there]; check(f"{n}: each of the {len(confirmed[n])} edits reported as saved is there", not gone, gone[:9])
for n, p in PS.items():
    c = sqlite3.connect(f"file:{p.dir / 'project.db'}?mode=ro", uri=True, timeout=20); say(n, "pages", c.execute("PRAGMA page_count").fetchone(), "free", c.execute("PRAGMA freelist_count").fetchone(), "largest:", c.execute("SELECT name, SUM(pgsize) s FROM dbstat GROUP BY name ORDER BY s DESC LIMIT 6").fetchall() if "ENABLE_DBSTAT_VTAB" in str(c.execute("PRAGMA compile_options").fetchall()) else ""); c.close()
for n, h in FOUR.items(): t = sorted(all[n]); say(f"{n}: median {statistics.median(t):.2f} ms, p90 {t[int(len(t) * .9)]:.1f}, mean {statistics.mean(t):.2f}; Calcifer's processor time {(cpu(h) - before[n]) / len(t):.2f} ms an edit")
for n in FOUR: t = sorted(all[n]); say(f"{n}: p99 {t[len(t) * 99 // 100]:.1f} ms, the longest {', '.join(f'{x:.0f}' for x in t[-6:])}")
def pairs(a, b): d = [y / x - 1 for x, y in zip(a, b)]; m, w = statistics.mean(d) * 100, 1.98 * statistics.stdev(d) / math.sqrt(len(d)) * 100; return f"{m:+.1f}% [{m - w:+.1f}, {m + w:+.1f}], median pair {statistics.median(d) * 100:+.1f}%"
for a, b in (("rc", "rc2"), ("mine", "mine2"), ("rc", "mine"), ("rc2", "mine2"), ("rc", "mine2"), ("rc2", "mine")): say(f"{a} to {b}: {pairs(took[a], took[b])}")
say("both of the RC to both of mine:", pairs([(x + y) / 2 for x, y in zip(took["rc"], took["rc2"])], [(x + y) / 2 for x, y in zip(took["mine"], took["mine2"])]))
for h in FOUR.values(): h.kill(signal.SIGTERM)
finish()
