"""cl-1733: a run finishes while the project's disk refuses what is saved; then the project is locked. What is the run once it's opened again on the sound disk?"""
from pathlib import Path
exec((Path(__file__).with_name("web_saves.py")).read_text().split('\nfor kind in os.environ')[0])
for turn in range(3):
    for side in ("rc", "mine"):
        tag = f"{side} {turn}"; h, disk, p, root = project(side, f"ends{turn}", "encrypted"); log = root / "project.db-wal"; package(h) if not (T / "pkg/interface.json").exists() else None
        for n in range(8):
            c, o = edit(h, p, f"before{n}"); bad = under(p, log, False)
            if bad: break
        run = lambda: [(r.get("status"), (r.get("reason") or {}).get("message", "")) for r in p.runs()]
        w = p.cozy("run", f"{T}/pkg/module.wasm/nap", "input=nap", "--detach", "--json"); t = time.time(); time.sleep(2); say(f"{tag}: it goes:", run()); subprocess.run(["sync"]); bad = under(p, log, False); disk.set(bad)
        c, o = edit(h, p, "refused"); check(f"{tag}: the disk refuses", bool(bad) and c != 0, (bad, c, o)); time.sleep(20 - (time.time() - t)); busy = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {})
        say(f"{tag}: 20 s after it began:", run(), [(r["id"][-8:], r["state"]) for r in busy.get("runs") or []], logs(h, "ended couldn't|how a run ended|unwritten|couldn't be written")[-3:])
        t = time.time(); q = p.lock()
        for _ in range(150):
            if (state := p.vault()).get("state") == "locked": break
            time.sleep(.5)
        check(f"{tag}: it locks", q.code == 0 and state.get("state") == "locked", (q.code, (q.out + q.err)[-300:])); say(f"{tag}: locked {time.time() - t:.1f} s after it was asked"); disk.set([]); time.sleep(2)
        u = p.unlock(); check(f"{tag}: it opens again", u.code == 0, u)
        for s in (0, 3, 10): time.sleep(s); say(f"{tag}: the run is", run())
        out = p.cozy("run", "show", "1", "--json").out; say(f"{tag}: ", out[-420:]); h.kill(); disk.end()
chrome.close(); pw.stop(); finish()
