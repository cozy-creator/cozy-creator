"""cl-1637, a conversion: the disk refuses what is unwritten of the writer's temporary file, once, and then all is well. What does `tfs` say, and what does the checkpoint hold?"""
import json, struct
from refuse import *
TFS = {s: str(Path(os.environ["COZY_RC" if s == "rc" else "COZY_MINE"]).parent / "tfs") for s in SIDES}
def tfs(side, store, *a, **k): return subprocess.run([TFS[side], "--store", str(store), "--json", *map(str, a)], capture_output=True, text=True, timeout=600, **k)
def head(o):
    m = re.search(r'"header":\s*(?:\{[^{}]*?"sha256":\s*)?"(?:sha256:)?([0-9a-f]{64})"', o.stdout) or re.search(r"([0-9a-f]{64})", o.stdout); return m and m[1]
def safetensors(f, n=12):
    """`n` finite F32 matrices of 64 MB."""
    shape = [4096, 4096]; size = 4096 * 4096 * 4; at = 0; heads = {}
    for i in range(n): heads[f"blocks.{i}.attn.to_q.weight"] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + size]}; at += size
    j = json.dumps(heads).encode(); j += b" " * (-len(j) % 8)
    with open(f, "wb") as w:
        w.write(struct.pack("<Q", len(j)) + j)
        for i in range(n):
            for _ in range(16): # a random mantissa and sign, the exponent of 0.5 to 2
                b = bytearray(os.urandom(4 << 20)); b[2::4] = bytes(x & 0x7F | 0x80 * (x >> 7) for x in b[2::4]); b[3::4] = bytes(0x3F if x < 128 else 0xBF for x in b[3::4]); w.write(b)
src = T / "src.safetensors"; safetensors(src)
for side in SIDES:
    sound = T / f"sound-{side}"; sound.mkdir(); disk = Disk(f"dconv{side}", T / f"failing-{side}", 12); bad = disk.at / "store"
    o = tfs(side, sound, "import", src, "--name", "local/src"); say(side, "import:", o.returncode, (o.stdout + o.stderr)[-400:].strip()); imported = o.returncode == 0
    shutil.copytree(sound, bad, dirs_exist_ok=True)
    cases = {"a checkpoint written": ("dev", "ckpt", "--plain", "--name", "local/made")}
    if imported: cases["a model made int8"] = ("quantize", "local/src", "--scheme", "int8.convrot", "--name", "local/small")
    for case, ask in cases.items():
        o = tfs(side, sound, *ask); want = head(o); say(f"{side}, {case}, a sound disk: exit {o.returncode}, {want}", (o.stdout + o.stderr)[-500:].strip()); ends = []
        for n in range(4):
            subprocess.run(["sync"]); seen = len(lost()); q = subprocess.Popen([TFS[side], "--store", str(bad), "--json", *ask], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); spool = None
            while q.poll() is None:
                spool = max(walk(bad, lambda f: f.name == "spool"), key=lambda f: f.stat().st_size, default=None)
                try:
                    if spool and spool.stat().st_size >= ((40 + 40 * n) if "int8" in case else (120 + 90 * n)) << 20: break
                except FileNotFoundError: pass
                time.sleep(0.005)
            if q.poll() is None: # all that the kernel still has to write is refused, and then leaves memory, as it does with a model larger than that
                os.kill(q.pid, signal.SIGSTOP); size = spool.stat().st_size if spool.exists() else 0; disk.set(disk.free(1024)); subprocess.run(["sync"]); disk.set([]); told = lost()[seen:]; drop(); os.kill(q.pid, signal.SIGCONT)
            else: size, told = 0, []
            out, err = q.communicate(timeout=600); o = subprocess.CompletedProcess(ask, q.returncode, out, err); got = head(o) if q.returncode == 0 else None
            v = tfs(side, bad, "verify", ask[-1]) if got else None; end = f"exit {q.returncode}" + (", the right checkpoint" if got and got == want else ", ANOTHER CHECKPOINT, and `tfs verify` " + ("finds nothing wrong" if v.returncode == 0 else "finds it") if got else "")
            ends.append(end); say(f"{side}, {case}, try {n}: {len(told)} lines of the kernel at {size >> 20} MB of the spool: {end}", (err or out)[-300:].strip() if not got else got[:16]); left = [f"{f.name} {f.stat().st_size}" for f in walk(bad / "tmp", lambda f: f.stat().st_size > 1 << 20)]; say("  left in the store's tmp:", left)
        o = tfs(side, bad, *ask); check(f"{side}, {case}: asked again on the sound disk it's right", head(o) == want, (o.stdout + o.stderr)[-300:]); check(f"{side}, {case}: {ends}", not any("ANOTHER" in e for e in ends), ends)
    disk.end(); shutil.rmtree(sound)
finish()
