"""cl-1531: what the flush costs: how long a new project, encrypting one with 2,000 small files and 300 MB, and a new key take."""
from lib import *
HOMES = {side: Home("home-" + side, os.environ[f"COZY_{side.upper()}"]) for side in ("rc", "mine")}; TOOK = {}
for h in HOMES.values(): h.start()
def timed(side, what, f):
    began = time.time(); o = f(); ms = (time.time() - began) * 1e3; TOOK.setdefault(what, {}).setdefault(side, []).append(round(ms)); return o
for i in range(int(os.environ.get("REPEATS", 8))):
    for side in (("rc", "mine") if i % 2 else ("mine", "rc")):
        h = HOMES[side]; p = timed(side, "a new project", lambda: Project(h, f"{side}-new-{i}"))
        p = Project(h, f"{side}-{i}", True)
        for n in range(2000): f = p.dir / f"small/{n % 40}/{n}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(os.urandom(4000))
        for n in range(3): (p.dir / f"big{n}.bin").write_bytes(os.urandom(100 << 20))
        subprocess.run(["sync"])
        for what in ("encrypt", "rotate"):
            o = timed(side, what, lambda: p.cozy("vault", what, "--passphrase-file", p.passfile, "--recovery-out", T / f"{side}-{i}.{what}", "--json", timeout=300)); check(f"{side} {i} {what}", o.code == 0, o) if o.code else None
        p.lock(); shutil.rmtree(p.dir, ignore_errors=True)
for what, sides in TOOK.items():
    for side, all in sides.items(): say(f"{what}, {side}: median {sorted(all)[len(all) // 2]} ms of {sorted(all)}")
finish()
