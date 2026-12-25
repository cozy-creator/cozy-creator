"""cl-1637: what a run's outputs and a file put into a project take, both builds in turn on one runner."""
import statistics as st
from refuse import *
ROUNDS = 10; took = {}
def there(root, size, stop): return {str(f): f.stat().st_size for f in walk(root, lambda f: f.stat().st_size == size and not f.name.endswith(".part"))}
for kind in ("plain", "encrypted"):
    P = {}
    for side in ("rc", "mine"):
        h = Home(f"home-speed-{kind}-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start(); p = Project(h, f"speed-{side}-{kind}", kind == "plain"); P[side] = (h, p, p.dir if kind == "plain" else p.view(), big(h))
        p.cozy("run", f"{P[side][3]}/module.wasm/big", "input=1", "--on", "local", "--json"); time.sleep(3)
    src = T / "one.wav"; size = 1 << 30
    for r in range(ROUNDS):
        for side in (("rc", "mine") if r % 2 == 0 else ("mine", "rc")):
            h, p, root, pkg = P[side]; subprocess.run(["sync"]); before = len(there(root, 32 << 20, 0)); t = time.time(); o = p.cozy("run", f"{pkg}/module.wasm/big", f"input={1000 + r}", "--on", "local", "--json"); done = time.time() - t
            while len(there(root, 32 << 20, 0)) < before + 7 and time.time() - t < 90: time.sleep(0.01)
            all_ = time.time() - t; took.setdefault((kind, "a run with 224 MB of outputs, until all are there", side), []).append(all_); o.code and say("  run:", o)
            if r < 4:
                with open(src, "wb") as f:
                    f.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
                    for _ in range(1024): f.write(os.urandom(1 << 20))
                subprocess.run(["sync"]); note = T / "put.yaml"; note.write_text(f'snd{r}:\n  kind: audio\n  takes:\n    - file: "{src}"\n'); t = time.time(); o = p.cozy("apply", "-f", note, "--json"); took.setdefault((kind, "a file of 1 GB put into a project", side), []).append(time.time() - t); o.code and say("  put:", o); [f.unlink() for f in walk(root, lambda f: f.stat().st_size == size + 44)]
    for side in P: say(kind, side, "flushes of an output, ms:", sorted(float(m) for f in walk(P[side][0].dir / ".cozy", lambda f: ".log" in f.name) for l in f.read_text(errors="replace").splitlines() if "output_check" in l and "sync_ms" in l for m in re.findall(r"sync_ms[^0-9]{1,12}([0-9.]+)", l))[-80:])
    for side in P: P[side][0].kill()
for (kind, what, side), v in took.items(): say(f"{kind}, {what}, {side}: median {st.median(v):.2f} s of {len(v)}; {[round(x, 2) for x in v]}")
check("measured", True); finish()
