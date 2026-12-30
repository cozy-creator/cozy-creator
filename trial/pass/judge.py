"""judge.py <row> <now> <was> <folder> now|end. The rule, written before the first paid minute:
RED: the new one fails, or runs out of memory, where the old one of the same turn doesn't. Under 6 GiB: more than 6 GiB of the card. At the end also: slower by more than 3 % and more than 0.1 s, by the middle AND by the best start of each side. One start of a side says nothing about speed (B3, and B2 with STARTS=1).
LOOK: other files than the old one's for the same request (nothing since 5ba1c1c5d9 explains that for these requests, as none is rewritten): both are kept, somebody looks at them. Two starts of one side that differ from each other say nothing about the change.
NOT WHOLE (exit 2): the old one failed too, or a request wasn't asked for want of time."""
import json, statistics as st, sys
from pathlib import Path
B, NOW, WAS, O, WHEN = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
R = [json.loads(l) for f in sorted(O.glob("*/rows.jsonl")) for l in open(f)]; R = [r for r in R if r["start"] != "first"]
turn = lambda r: r["start"].rsplit("-", 1)[-1]; ok = {(r["what"], r["arm"], turn(r)): r for r in R}; red, open_, look = [], [], []
for (what, arm, i), r in ok.items():
    if arm != NOW: continue
    old = ok.get((what, WAS, i), {})
    if r.get("not_run"): open_.append(f"{what} wasn't asked ({r['not_run']})")
    elif not r["ok"]: (red if old.get("ok") and "cut off by" not in r.get("why", "") else open_).append(f"{what}, start {i}: {r.get('why', '?')[:200]}" + ("" if old.get("ok") else " (the old one failed too)"))
    if B == "B3" and r.get("ok") and r["mib"] > 6 * 1024 + 600: (red if old.get("mib", 0) <= 6 * 1024 + 600 else open_).append(f"{what}: {r['mib']} MiB of the card at 6 GiB (old {old.get('mib')})")
if WHEN == "now":
    if red: print("; ".join(red)[:600]); sys.exit(1)
    sys.exit(0)
print(f"{'':34} {'old':>8} {'new':>8}   more   files")
for what in dict.fromkeys(r["what"] for r in R):
    g = {arm: [r for r in R if r["what"] == what and r["arm"] == arm and r.get("ok")] for arm in (WAS, NOW)}
    if not g[WAS] or not g[NOW]: open_.append(f"{what}: not on both sides"); continue
    a, b = ([r["ran"] or r["wall"] for r in g[x]] for x in (WAS, NOW)); m = st.median(b) / st.median(a) - 1; best = min(b) / min(a) - 1
    slow = min(len(a), len(b)) > 1 and min(m, best) > .03 and min(st.median(b) - st.median(a), min(b) - min(a)) > .1; s = {x: {tuple(r["sha"]) for r in g[x]} for x in (WAS, NOW)}; same = "the same" if s[WAS] == s[NOW] else "LOOK: others" + (" (the old one's own starts differ too)" if len(s[WAS]) > 1 else "")
    print(f"{what:34} {st.median(a):8.2f} {st.median(b):8.2f} {100 * m:+6.1f} %  {same}; {max(r.get('mib', 0) for r in g[WAS])} and {max(r.get('mib', 0) for r in g[NOW])} MiB; {a} {b}")
    if slow: red.append(f"{what}: {100 * m:+.1f} % by the middle, {100 * best:+.1f} % by the best")
    if same != "the same": look.append(what)
if look: print("LOOK at:", ", ".join(look))
if red: print("; ".join(red)[:600]); sys.exit(1)
if open_: print("; ".join(dict.fromkeys(open_))[:600]); sys.exit(2)
