"""cl-1733: an encrypted project, a run of it going, and the disk refuses what the project saves. Does `cozy lock` lock it? Are its files out of reach, does the run stop, and what is the run once the project is opened again on the sound disk?"""
from pathlib import Path
exec((Path(__file__).with_name("web_saves.py")).read_text().split('\nfor kind in os.environ')[0])
for turn in range(int(os.environ.get("TURNS", 2))):
    for going, side in [(True, side) for side in ("rc", "mine") if Path(os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]).exists()]:
        tag = f"{side} {turn}"; h, disk, p, root = project(side, f"locks{turn}", "encrypted"); log = root / "project.db-wal"; package(h) if not (T / "pkg/interface.json").exists() else None; number = None
        c, o = edit(h, p, "before"); check(f"{tag}: an edit is saved on the sound disk", c == 0, o)
        if going: w = p.cozy("run", f"{T}/pkg/module.wasm/spin", "input=spin", "--detach", "--json"); number = re.search(r'"number":(\d+)', w.out); number = number and number[1]; time.sleep(2); check(f"{tag}: the run goes", number and any(str(r.get("number")) == number and r.get("status") == "in_progress" for r in p.runs()), (w, p.runs()))
        o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({n: {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": n}} for n in ("boat", "gull")}), text=True, capture_output=True); renders = subprocess.Popen([h.binary, "render", "boat", "gull"], cwd=p.dir, env=h.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def waits(): return sorted(n["name"] for n in (p.cozy("get", "--json").json() or {}).get("nodes") or [] if n["name"] in ("boat", "gull") and n.get("latest") in ("queued", "running"))
        for _ in range(40):
            if waits() == ["boat", "gull"]: break
            time.sleep(.5)
        check(f"{tag}: two renders wait", waits() == ["boat", "gull"], (o.stdout + o.stderr)[-300:]); renders.kill()
        for n in range(8):  # until the log has room behind its last save, which is what is refused
            c, o = edit(h, p, f"again{n}"); subprocess.run(["sync"]); seen = len(lost()); bad = under(p, log, False)
            if bad: break
        w = p.cozy("run", f"{T}/pkg/module.wasm/nap", "input=nap", "--detach", "--json"); nap = re.search(r'"number":(\d+)', w.out); nap = nap and nap[1]; napped = time.time(); time.sleep(2.5); bad = under(p, log, False); status = lambda n: [(r.get("status"), (r.get("reason") or {}).get("message", "")) for r in p.runs() if str(r.get("number")) == n]
        say(f"{tag}: the one that will finish:", nap, status(nap))
        check(f"{tag}: the log's place on the disk is found", bool(bad), bad); disk.set(bad)
        c, o = edit(h, p, "refused"); say(f"{tag}: an edit while the disk refuses:", c, o[:200]); check(f"{tag}: the disk refused it", len(lost()) > seen and c != 0, (c, o))
        time.sleep(max(0, 25 - (time.time() - napped))); say(f"{tag}: 25 s after it began, the disk refusing:", status(nap), [(r["id"][-8:], r["state"], r.get("function")) for r in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("runs") or []] if True else "")
        t = time.time(); q = p.lock(); say(f"{tag}: cozy lock: exit {q.code} in {q.ms:.0f} ms: {(q.out + q.err)[-500:].strip()}"); state = p.vault(); say(f"{tag}: the state after it:", {k: state.get(k) for k in ("state", "holding", "held_by", "next")})
        for _ in range(150):
            if (state := p.vault()).get("state") == "locked": break
            time.sleep(.5)
        check(f"{tag}: it locks", q.code == 0 and state.get("state") == "locked", (q.code, state.get("state"))); say(f"{tag}: {state.get('state')} {time.time() - t:.1f} s after it was asked; its files can be read there: {os.access(root / 'project.db', os.R_OK)}")
        pid = h.pid(); ticks = lambda: int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[11]); a = ticks(); time.sleep(1); say(f"{tag}: in a second Calcifer works {ticks() - a} ticks of 100"); u = p.unlock(); check(f"{tag}: it opens while the disk still refuses", u.code == 0, u); say(f"{tag}: opened, it says:", (u.out + u.err)[-300:].strip(), "; waiting:", waits(), [(r.get("name"), r.get("status")) for r in p.runs()]); time.sleep(5); say(f"{tag}: 5 s later:", waits(), [(r.get("name"), r.get("status")) for r in p.runs()], "its boxes can be read:", '"before"' in p.cozy("get", "--json").out); disk.set([]); time.sleep(3)
        u = p.unlock() if p.vault().get("state") == "locked" else u; check(f"{tag}: it opens again", u.code == 0, u); have = p.cozy("get", "--json").out; check(f"{tag}: what was saved is there", '"before"' in have, have[-300:])
        if going: end = [(r.get("status"), r.get("reason")) for r in p.runs() if str(r.get("number")) == number]; say(f"{tag}: the run is", end); None
        time.sleep(8); say(f"{tag}: the one that finished is", status(nap), p.cozy("run", "show", nap, "--json").out[-500:]); say(f"{tag}: the one that went on is", status(number)); left = waits(); check(f"{tag}: the two that waited don't go on", left == [], left); say(f"{tag}: runs:", [(r.get("name"), r.get("status")) for r in p.runs()])
        b = ticks(); time.sleep(2); say(f"{tag}: in two seconds after the unlock Calcifer works {ticks() - b} ticks of 200")
        for _ in range(60):
            now = [(r.get("status"), r.get("reason")) for r in p.runs() if str(r.get("number")) == number]
            if now and now[0][0] not in ("queued", "in_progress"): break
            time.sleep(1)
        say(f"{tag}: the run a minute later:", now, "|", p.cozy("run", "show", number, "--json").out[:700])
        q = p.cozy("run", "cancel", number, "--json", timeout=60); time.sleep(3); say(f"{tag}: canceled by hand:", q.code, (q.out + q.err)[-200:].strip(), [(r.get("status"), r.get("reason")) for r in p.runs() if str(r.get("number")) == number])
        c, o = edit(h, p, "after"); check(f"{tag}: an edit is saved", c == 0, o); h.kill(); disk.end()
chrome.close(); pw.stop(); finish()
