"""cl-1522: a project on a small disk of its own, with room, with little and with none. Does a run go, what does it say while it waits, and is it completed once there's room?"""
from floor_lib import *
class Small(Vol):
    def __init__(s, at, mb): s.at, s.image = at, T / f"{at.name}-{mb}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{mb}M", str(s.image)], check=True); sudo("mkfs.ext4", "-q", "-m", "0", s.image); sudo("mount", "-o", "loop", s.image, at); sudo("chown", os.getuid(), at)
    def end(s): time.sleep(.5); subprocess.run(["sudo", "umount", "-l", str(s.at)])
    def none(s): [f.unlink() for f in s.at.glob("filler*")]; subprocess.run(["sync"]); subprocess.run(["sh", "-c", f"dd if=/dev/zero of={s.at}/filler bs=1M status=none; dd if=/dev/zero of={s.at}/filler2 bs=4k status=none; sync"], capture_output=True)
tally = {}
def sizes(root):
    out = {}
    for f in root.rglob("*"):
        try:
            if f.is_file() and not f.name.startswith("filler"): out[str(f.relative_to(root))[-60:]] = f.stat().st_blocks // 2
        except OSError: pass
    return out
side = "mine"; h = Home("home-mine", os.environ["COZY_MINE"]); h.start(); d = T / "pkg"; package(h)
for kind in ("plain", "encrypted"):
    shutil.rmtree(T / "projects", ignore_errors=True); vol = Small(T / "projects", 900); p = Project(h, f"wait-{kind}", kind == "plain")
    big = T / "ask.json"; big.write_text(json.dumps({"input": "y" * 930})); h.cozy("run", f"{d}/module.wasm/echo", "--input", big, "--json", cwd=p.dir)
    vol.leave(.006); big.write_text(json.dumps({"input": "y" * 100000})); before = sizes(vol.at); began = time.time()
    q = h.popen("run", f"{d}/module.wasm/echo", "--input", big, "--json", cwd=p.dir); last = None
    while time.time() - began < 60:
        free = round(vol.free() * 1e6)
        if free != last: say(f"{kind} {time.time() - began:.0f} s: {free} KB free"); last = free
        time.sleep(.5)
    after = sizes(vol.at); say(kind, "grown, KB:", {k: (before.get(k, 0), v) for k, v in after.items() if v != before.get(k, 0)})
    for f in vol.at.glob("filler*"): f.unlink()
    a = time.time()
    say(kind, "free after:", round(vol.free() * 1000, 1), "MB"); last = None
    while time.time() - a < 90:
        r = next(iter(sorted(p.runs() or [], key=lambda r: -r["number"])), {}); now = (r.get("number"), r.get("status"), r.get("waiting"), str(r.get("reason"))[:200], "cozy run: " + str(q.poll()))
        if now != last: say(f"{kind}, {time.time() - a:.1f} s after:", now); last = now
        if q.poll() is not None: break
        time.sleep(.5)
    if q.poll() is None: q.terminate(); say("what cozy run said:", [x[-1500:] for x in q.communicate(timeout=10)]); say("log:", subprocess.run("tail -c 3000 " + str(h.dir) + "/.cozy/logs/*.log 2>/dev/null || find " + str(h.dir) + "/.cozy -name '*.log' | head", shell=True, capture_output=True, text=True).stdout[-3500:])
    check(f"{kind}: it went on {time.time() - a:.1f} s after there was room", q.poll() == 0, q.poll()); q.poll() is None and q.kill()
    p.lock() if kind == "encrypted" else None; vol.end()
h.kill(); finish()
