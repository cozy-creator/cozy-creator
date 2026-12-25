"""cl-1541: what it costs that each save ends in a block of its own: 200 edits, plain and encrypted, this build and the RC in turn. Time of each `cozy apply`, bytes written to the disk by Calcifer and the folder's provider, the log's size."""
import os, statistics
os.environ.update(KINDS="none", SIDES="rc", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
PS = {}; TOOK = {}; N = int(os.environ.get("EDITS", 200))
for side, h in HOMES.items():
    h.start(); installed(h, Project(h, f"{side}-first", True))
    for plain in (True, False): PS[side, plain] = Project(h, f"{side}-{'plain' if plain else 'encrypted'}", plain)
def pids(h):
    all = {}; ps = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout.split("\n")
    kids = [tuple(map(int, l.split())) for l in ps if l.split()]; want = [h.pid()]
    for one in want: want += [k for k, of in kids if of == one]
    return want
def io(h):
    total = 0
    for pid in pids(h):
        try: total += int(next(l for l in subprocess.run(["sudo", "cat", f"/proc/{pid}/io"], capture_output=True, text=True).stdout.split("\n") if l.startswith("write_bytes")).split()[1])
        except StopIteration: pass
    return total
def log(p): v = Path(p.info.get("view") or p.info["path"]); f = v / "project.db-wal"; return f.stat().st_size if f.exists() else 0
import math
for plain in (True, False):
    kind = "plain" if plain else "encrypted"; pairs = []; bad = 0
    for turn in range(120 if plain else 60):
        mean = {}
        for side in (("rc", "mine") if turn % 4 in (1, 2) else ("mine", "rc")):
            p = PS[side, plain]; took = []
            for n in range(10):
                began = time.time(); code, why = note(p, f"note{turn}x{n}", 10 + n * 37 % 600); took.append((time.time() - began) * 1e3); bad += code != 0; code and say(why)
            mean[side] = statistics.mean(took); TOOK.setdefault((kind, side), []).extend(took)
        turn and pairs.append(mean["mine"] / mean["rc"] - 1)
    check(f"{kind}: all saved", bad == 0)
    for side in ("rc", "mine"):
        t = sorted(TOOK[kind, side]); say(f"{kind}, {side}: an edit takes {statistics.median(t):.2f} ms (median), p90 {t[int(len(t) * .9)]:.1f}, mean {statistics.mean(t):.2f}, of {len(t)}")
    m, w = statistics.mean(pairs) * 100, 1.98 * statistics.stdev(pairs) / math.sqrt(len(pairs)) * 100; say(f"{kind}: by pairs {m:+.1f}% [{m - w:+.1f}, {m + w:+.1f}], median pair {statistics.median(pairs) * 100:+.1f}%, {len(pairs)} pairs")
for h in HOMES.values(): h.kill(signal.SIGTERM)
finish()
