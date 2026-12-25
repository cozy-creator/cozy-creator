"""cl-1637: a checkpoint of 1.2 GB written, one made int8, and a project of 1 GB encrypted and decrypted, both builds in turn on one runner."""
import os, statistics as st
os.environ["SIDES"] = "rc mine"
import runpy
from refuse import *
G = {}; code = (HERE / "refuse_convert.py").read_text().split("src = T /")[0]; exec(compile(code, "convert", "exec"), G); tfs, safetensors = G["tfs"], G["safetensors"]
src = T / "src.safetensors"; safetensors(src); took = {}; stores = {}
for side in SIDES: stores[side] = T / f"store-{side}"; o = tfs(side, stores[side], "import", src, "--name", "local/src"); say(side, "import", o.returncode, (o.stdout + o.stderr)[-200:].strip())
def timed(what, side, do):
    subprocess.run(["sync"]); t = time.time(); o = do(); s = time.time() - t; code = o.returncode if hasattr(o, "returncode") else o.code; took.setdefault(what, {}).setdefault(side, []).append(s); say(f"{side}, {what}: exit {code}, {s:.2f} s", str(o)[-300:] if code else "")
for r, side in enumerate("rc mine mine rc".split() * 5):
    timed("written", side, lambda: tfs(side, stores[side], "dev", "ckpt", "--plain", "--name", "local/made")); timed("int8", side, lambda: tfs(side, stores[side], "quantize", "local/src", "--scheme", "int8.convrot", "--name", "local/small"))
    [shutil.rmtree(d) for d in stores[side].glob("*") if False]
H = {side: Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]) for side in SIDES}; P = {}
for side, h in H.items():
    h.start(); P[side] = p = Project(h, f"p-{side}")
    for i in range(20):
        f = T / "in.wav"; size = 50 << 20
        with open(f, "wb") as w: w.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little") + os.urandom(size))
        note = T / "put.yaml"; note.write_text(f'snd{i}:\n  kind: audio\n  takes:\n    - file: "{f}"\n'); o = p.cozy("apply", "-f", note, "--json"); o.code and say(o)
for r, side in enumerate("rc mine mine rc".split() * 4):
    p = P[side]; timed("decrypted", side, lambda: p.cozy("vault", "decrypt", "--json")); timed("encrypted", side, lambda: p.cozy("vault", "encrypt", "--passphrase-file", p.passfile, "--recovery-out", T / f"r{r}", "--json"))
for what, by in took.items():
    a, b = by["rc"], by["mine"]; d = [y / x - 1 for x, y in zip(a, b)]; m = st.mean(d); e = 2.1 * st.stdev(d) / len(d) ** .5; say(f"{what}: median {st.median(a):.2f} -> {st.median(b):.2f} s; by pairs {m * 100:+.1f}% [{(m - e) * 100:+.1f}, {(m + e) * 100:+.1f}], {len(d)} each")
finish()
