"""cl-1772: what each download says is left, against how long it really took. Two renders asked for together, whose models share the line, and one more whose come after those."""
from floor_lib import *
for side in [side for side in ("rc", "mine") if os.path.exists(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"])]:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start(); p = Project(h, f"times-{side}", True); p.cozy("machine", "use", "local"); PROMPT = {"prompt": "a wooden sailing boat leaves the harbour at dawn"}
    for name, tool in (("boat", "qwen-image-2/image"), ("gull", "flux.3-klein/image")): subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({name: {"kind": "image", "rewriter": "off", tool: PROMPT}}), text=True, capture_output=True)
    going = [h.popen("render", "gull", "boat", cwd=p.dir)]
    t = time.time(); rows, quiet = [], 0
    while time.time() - t < 400 and quiet < 12:
        o = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("activity") or []; now = time.time() - t; quiet = 0 if o or now < 15 else quiet + 1
        rows += [(now, a.get("display_label") or a["subject"], a["bytes_done"], a["bytes_total"], a.get("eta_s"), a.get("bytes_per_s", 0)) for a in o]; time.sleep(.4)
    ends = {n: max(r[0] for r in rows if r[1] == n) for n in {r[1] for r in rows}}; worst = []
    for n, end in sorted(ends.items(), key=lambda kv: kv[1]):
        mine = [r for r in rows if r[1] == n]; told = [(r[4], end - r[0], r) for r in mine if r[4] is not None]; big = max(told, key=lambda x: x[0] - x[1], default=None)
        say(f"{side}: {n}: {mine[-1][3] / 1e9:.2f} GB, gone from the list after {end:.0f} s; it said a time {len(told)} of {len(mine)} times;", f"furthest off: {big[0]} s left at {big[2][0]:.0f} s with {big[2][2] / 1e9:.3f} GB here and {big[2][5] / 1e6:.3f} MB/s, really {big[1]:.0f}" if big else ""); worst += [big[0] - big[1]] if big else []
    off = [(r[0], r[4], ends[r[1]] - r[0]) for r in rows if r[4] is not None]
    for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 10), (10, 20), (20, 60), (60, 400)):
        some = [(told, real) for at, told, real in off if lo <= at < hi]
        if some: say(f"{side}: {lo} to {hi} s after the start: a time {len(some)} times, at most {max(a - b for a, b in some):.0f} s too long and {max(b - a for a, b in some):.0f} too short; over a minute too long {sum(a - b > 60 for a, b in some)} times")
    say(f"{side}: at worst {max(worst, default=0):.0f} s too long; the last came after {max(ends.values(), default=0):.0f} s")
    if side == "mine": check("mine: hardly any time is over a minute too long, none over ten", sum(a - b > 60 for _, a, b in off) < len(off) / 50 and max(a - b for _, a, b in off) < 600, worst)
    say(f"{side}: the runs:", [(r.get("status"), (r.get("reason") or {}).get("message", "")[:120]) for r in p.runs() or []]); [g.poll() is None and g.kill() for g in going]; h.kill(); shutil.rmtree(T / f"home-{side}", ignore_errors=True)
finish()
