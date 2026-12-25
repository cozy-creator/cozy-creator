"""cl-1637: a model of 7 GB downloaded, both builds in turn on one runner."""
import statistics as st
from lib import *
MODEL = "cyberdelia/cyberrealistic-xl"; took = {}; H = {}
subprocess.run(["df", "-h", str(T)])
for side in ("rc", "mine"): H[side] = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); H[side].cozy("config", "set", "machine.store", T / f"store-{side}"); H[side].start()
for r, side in enumerate(("rc mine mine rc " * 5).split()):
    h = H[side]; subprocess.run(["sync"]); t = time.time(); o = h.cozy("model", "install", MODEL, "--on", "local", "--json", timeout=900); s = time.time() - t; size = sum(f.stat().st_size for f in (T / f"store-{side}").rglob("*") if f.is_file() and "blobs" in f.parts); took.setdefault(side, []).append((round(s, 1), round(size / s / 1e6))); say(side, f"exit {o.code}, {s:.1f} s, {size / 1e9:.2f} GB, {size / s / 1e6:.0f} MB/s", (o.out + o.err)[-200:] if o.code else ""); check(f"{side}: installed", o.code == 0, o)
    say("  uninstall", h.cozy("model", "uninstall", MODEL, "--on", "local", "--yes").code); shutil.rmtree(T / "x", ignore_errors=True)
    left = sum(f.stat().st_size for f in (T / f"store-{side}").rglob("*") if f.is_file() and "blobs" in f.parts); say(f"  left {left / 1e9:.2f} GB")
for side, v in took.items(): say(side, f"median {st.median(x for x, _ in v):.2f} s, mean {st.mean(x for x, _ in v):.2f} s of {len(v)}", v)
finish()
