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
for plain in (True, False):
    kind = "plain" if plain else "encrypted"
    for turn in range(4):
        for side in (("rc", "mine") if turn % 2 else ("mine", "rc")):
            p = PS[side, plain]; subprocess.run(["sync"]); before = io(HOMES[side]); bad = 0
            for n in range(N // 4):
                began = time.time(); code, why = note(p, f"note{turn}x{n}", 10 + n * 37 % 600); TOOK.setdefault((kind, side), []).append((time.time() - began) * 1e3); bad += code != 0; code and say(why)
            time.sleep(1); say(f"{kind} {side} {turn}: {N // 4} edits, {(io(HOMES[side]) - before) / 1e6:.2f} MB written, log {log(p) >> 10} KiB"); check(f"{kind} {side} {turn}: saved", bad == 0)
    for side in ("rc", "mine"):
        t = sorted(TOOK[kind, side]); say(f"{kind}, {side}: an edit takes {statistics.median(t):.1f} ms (median), p90 {t[int(len(t) * .9)]:.1f}, mean {statistics.mean(t):.1f}, of {len(t)}")
for h in HOMES.values(): h.kill(signal.SIGTERM)
finish()
