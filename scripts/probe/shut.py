"""cl-1631: the disk refuses a project's save, Linux drops it from memory, and Cozy starts again. Does the project open, is every edit there that was reported as saved, and what does the person read? Both builds, plain and encrypted."""
from pathlib import Path
exec((Path(__file__).with_name("disk_still_on.py")).read_text().split('\nh = Home("home-mine"')[0])
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); HOMES = {s: Home(f"home-{s}", os.environ[f"COZY_{s.upper()}"]) for s in SIDES}
for kind in os.environ.get("KINDS", "encrypted plain").split():
    for turn in range(int(os.environ.get("TURNS", 3))):
        for side in SIDES:
            plain = kind == "plain"; tag = f"{side}, {kind}, {turn}"; h = HOMES[side]; disk = Disk(f"s{side}{kind}{turn}"); h.start(); p = Project(h, f"{side}-{kind}-{turn}", plain); p.plain = plain; root = p.dir if plain else p.view(); log = root / "project.db-wal"; saved, refused, names = [], [], iter(range(10**6))
            def more(size=700): n = f"e{next(names)}"; c, said = edit(p, n, size); (refused if c else saved).append(n); return n, c, said if c else ""
            page = CHROME.new_page(viewport={"width": 1440, "height": 900}); page.goto(p.cozy("open", "--json").json()["url"]); time.sleep(2)
            for _ in range(6): more()
            hit, bad, url = 0, [], page.url
            for _ in range(40): # until the kernel says that a write was lost: something else may have written the place first
                subprocess.run(["sync"]); end, size = ending_of(log)
                if isinstance(end, str): say("  no log yet:", end); more(); continue
                begin = end // 4096
                if plain: stored, first, last = [log], begin * 4096, size
                else: want = 16 + size // 4096 * 4124 + (size % 4096 + 28 if size % 4096 else 0); stored = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]; first, last = ((16 + begin * 4124) // 4096 + 1) * 4096, want // 4096 * 4096
                bad = places(stored[0], first, last) if len(stored) == 1 else []
                if not bad: more(); continue
                before = lost(); disk.set(bad); met = [more() for _ in range(3)]; hit = len(lost()) - len(before)
                if hit: break
                disk.set([])
            drop(); disk.set([]); after = [more() for _ in range(3)]; page.screenshot(path=str(SHOTS / f"{side}-{kind}-{turn}-refused.png")); say("  the page says after the refused save:", re.sub(r"\s+", " ", page.evaluate("document.body.innerText"))[:500]); page.close()
            say(f"{tag}: the kernel says {hit} errors; while the disk refuses {met}; on the sound disk again {after}"); check(f"{tag}: the disk refused a write", hit > 0)
            o = None if plain else p.lock(); o and say(f"  lock: {o.code} {(o.out + o.err)[-500:]}"); o = h.cozy("restart", timeout=120); say("  cozy restart:", o.code)
            if not plain: o = p.unlock(); say(f"  unlock: {o.code} {(o.out + o.err)[-900:]}")
            o = p.cozy("get", "--json", timeout=60); opens = o.code == 0; there = [n["name"] for n in (o.json() or {}).get("nodes", [])] if opens else []; gone = [n for n in saved if n not in there]
            say(f"{tag}: opens {opens}; of {len(saved)} edits reported as saved {len(gone) if opens else '?'} are missing {gone[:9] if opens else ''}; {'' if opens else 'cozy get says: ' + (o.out + o.err)[-1200:]}"); say("  cozy status warnings:", str((p.cozy('status', '--json').json() or {}).get('warnings'))[:900]); c, said = edit(p, "last"); say("  a new edit:", c, said)
            page = CHROME.new_page(viewport={"width": 1440, "height": 900}); u = p.cozy("open", "--json", timeout=60); say("  cozy open:", u.code, (u.out + u.err)[-300:])
            page.goto((u.json() or {}).get("url") or url)
            if True: page.wait_for_timeout(7000); page.screenshot(path=str(SHOTS / f"{side}-{kind}-{turn}.png")); say("  the page says:", re.sub(r"\s+", " ", page.evaluate("document.body.innerText"))[:900])
            page.close(); check(f"{tag}: the project opens", opens); check(f"{tag}: nothing reported as saved is silently missing", not opens or not gone, gone[:5]); cut(h, p); disk.end()
finish()
