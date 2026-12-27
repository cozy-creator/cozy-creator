"""cl-1733: an encrypted project on a disk that is full, a run of it going and two renders waiting. Does `cozy lock` lock it, how long does it take, and what goes on once it's opened again? Then: is it opened while the disk is still full?"""
from pathlib import Path
exec((Path(__file__).with_name("web_saves.py")).read_text().split('\nfor kind in os.environ')[0])
def waits(p): return sorted(n["name"] for n in (p.cozy("get", "--json").json() or {}).get("nodes") or [] if n["name"] in ("boat", "gull") and n.get("latest") in ("queued", "running"))
def full(at):
    f = Path(at) / "filler"; subprocess.run(["sudo", "sh", "-c", f"dd if=/dev/zero of={f} bs=1M status=none; dd if=/dev/zero of={f}2 bs=4k status=none; sync"], capture_output=True); v = os.statvfs(at); return v.f_bavail * v.f_frsize
def free(at): subprocess.run(["sudo", "sh", "-c", f"rm -f {at}/filler {at}/filler2; sync"])
for turn in range(2):
    for side in [side for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
        if not os.path.exists(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]): continue
        tag = f"{side} {turn}"; h, disk, p, root = project(side, f"full{turn}", "encrypted"); at = T / "projects"; package(h) if not (T / "pkg/interface.json").exists() else None
        w = p.cozy("run", f"{T}/pkg/module.wasm/spin", "input=spin", "--detach", "--json"); number = re.search(r'"number":(\d+)', w.out); number = number and number[1]
        subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({n: {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": n}} for n in ("boat", "gull")}), text=True, capture_output=True); r = subprocess.Popen([h.binary, "render", "boat", "gull"], cwd=p.dir, env=h.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(40):
            if waits(p) == ["boat", "gull"]: break
            time.sleep(.5)
        r.kill(); check(f"{tag}: a run goes and two renders wait", waits(p) == ["boat", "gull"] and any(str(r.get("number")) == number and r.get("status") == "in_progress" for r in p.runs()), p.runs())
        left = full(at); c = 0
        for n in range(12):
            c, o = edit(h, p, f"full{n}")
            if c: break
        say(f"{tag}: {left} bytes free; edit {n}:", c, o[:260]); check(f"{tag}: the disk takes no edit", c != 0, o)
        t = time.time(); q = p.lock(); say(f"{tag}: cozy lock: exit {q.code} in {q.ms:.0f} ms: {(q.out + q.err)[-600:].strip()}")
        for _ in range(200):
            if (state := p.vault()).get("state") == "locked": break
            time.sleep(.5)
        check(f"{tag}: it locks at once", q.code == 0 and state.get("state") == "locked", (q.code, state.get("state"))); say(f"{tag}: {state.get('state')} {time.time() - t:.1f} s after it was asked")
        u = p.unlock(); say(f"{tag}: opened while it's full: exit {u.code}: {(u.out + u.err)[-500:].strip()}"); None
        if u.code == 0: say(f"{tag}: its boxes can be read:", '"n3"' in p.cozy("get", "--json").out, "waiting:", waits(p), "runs:", [(r.get("name"), r.get("status")) for r in p.runs()]); time.sleep(5); say(f"{tag}: 5 s later:", waits(p), [(r.get("name"), r.get("status")) for r in p.runs()])
        free(at); time.sleep(2)
        if u.code: u = p.unlock(); say(f"{tag}: opened with room:", u.code)
        for s in (0, 5, 10): time.sleep(s); say(f"{tag}: with room again, waiting:", waits(p), "runs:", [(r.get("name"), r.get("status")) for r in p.runs()])
        check(f"{tag}: nothing the lock ended goes on", waits(p) == [] and all(r.get("status") == "canceled" for r in p.runs()), (waits(p), p.runs())); c, o = edit(h, p, "after"); check(f"{tag}: an edit is saved", c == 0, o); h.kill(); disk.end()
chrome.close(); pw.stop(); finish()
