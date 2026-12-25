"""cl-1637: what a run with one result of 100 MB and a file of 1 GB put into a project take, both builds in turn on one runner."""
import statistics as st
from refuse import *
took = {}; MB = 1 << 20
def there(root): return sum(1 for _ in walk(root, lambda f: f.stat().st_size == 100 * MB and not f.name.endswith((".part", ".linked")) and "files" in f.parts))
def one(h):
    d = T / f"one-{h.dir.name}"; d.mkdir(exist_ok=True); shutil.copy(HERE / "one.wasm", d / "module.wasm")
    (d / "cozy.toml").write_text('[package]\nname = "journeys/one"\nversion = "0.1.0"\nsummary = "Answers with one file of 100 MB"\n\n[[functions]]\nname = "one"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [{ name = "f0", type = { asset = "video" } }]\n')
    o = h.cozy("package", "build", d, "--json"); o.code and check("the package builds", False, o); shutil.copy(d / "manifest.json", d / "interface.json"); return d
for kind in os.environ.get("KINDS", "plain encrypted").split():
    P = {}
    for side in ("rc", "mine"):
        h = Home(f"home-speed-{kind}-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start(); p = Project(h, f"speed-{side}-{kind}", kind == "plain"); P[side] = (h, p, p.dir if kind == "plain" else p.view(), one(h))
        p.cozy("run", f"{P[side][3]}/module.wasm/one", "input=1", "--on", "local", "--json"); time.sleep(3)
    src = T / "one.wav"; size = 1 << 30
    for r in range(60):
        for side in (("rc", "mine") if r % 2 == 0 else ("mine", "rc")):
            h, p, root, pkg = P[side]; subprocess.run(["sync"]); before = there(root); t = time.time(); o = p.cozy("run", f"{pkg}/module.wasm/one", f"input={1000 + r}", "--on", "local", "--json"); ended = time.time() - t
            while there(root) < before + 1 and time.time() - t < 90: time.sleep(0.005)
            took.setdefault((kind, "a run with one result of 100 MB, until the file is there", side), []).append(time.time() - t); took.setdefault((kind, "the same, until the command ends", side), []).append(ended); o.code and say("  run:", o)
            if r % 3 == 0:
                if not src.exists():
                    with open(src, "wb") as f:
                        f.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
                        for _ in range(1024): f.write(os.urandom(MB))
                with open(src, "r+b") as f: f.seek(4096); f.write(os.urandom(4096)) # another file each time
                subprocess.run(["sync"]); note = T / "put.yaml"; note.write_text(f'snd{r}:\n  kind: audio\n  takes:\n    - file: "{src}"\n'); t = time.time(); o = p.cozy("apply", "-f", note, "--json"); took.setdefault((kind, "a file of 1 GB put into a project", side), []).append(time.time() - t); o.code and say("  put:", o); [f.unlink() for f in walk(root, lambda f: f.stat().st_size == size + 44)]
    for side in P: P[side][0].kill()
    for side in P: shutil.rmtree(P[side][1].dir, ignore_errors=True)
import random
for (kind, what, side), v in took.items():
    base = took[(kind, what, "rc")]; pairs = [y / x - 1 for x, y in zip(base, v)]; spread = sorted(st.mean(random.choices(pairs, k=len(pairs))) for _ in range(4000))
    say(f"{kind}, {what}, {side}: median {st.median(v):.3f} s ({(st.median(v) / st.median(base) - 1) * 100:+.1f} %), mean {st.mean(v):.3f} s, by pairs {st.mean(pairs) * 100:+.1f} % [{spread[100] * 100:+.1f}, {spread[3900] * 100:+.1f}] of {len(v)}; {[round(x, 2) for x in v]}")
check("measured", True); finish()
