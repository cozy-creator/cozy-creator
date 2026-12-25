"""cl-1631: what a person sees while a project's disk refuses what it saves (device-mapper's `error` target under its log): the change they type, the bar, the project's warnings, what the CLI says; then on the sound disk; then the same once Linux let go of what was refused, and Cozy started again."""
from refuse import *
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
def ending(log):
    try: b = log.read_bytes()
    except OSError as e: return str(e)
    page = int.from_bytes(b[8:12], "big"); at = end = 32
    while at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24] and b[at:at + 4] != b"\0" * 4: at += 24 + page; end = at if b[at - 24 - page + 4:at - 20 - page] != b"\0" * 4 else end
    return end, len(b)
def under(p, log, plain):
    """The places on the disk of all that the log has behind its last save."""
    subprocess.run(["sync"]); end, size = ending(log); begin = end // 4096
    if plain: stored, first, last = [log], begin * 4096, size
    else: want = 16 + size // 4096 * 4124 + (size % 4096 + 28 if size % 4096 else 0); stored = [f for f in walk(p.dir / "project.vault.data", lambda f: f.stat().st_size == want)]; first, last = ((16 + begin * 4124) // 4096 + 1) * 4096, want // 4096 * 4096
    say(f"  the log has {size} bytes, its last save ends at {end}; stored as {len(stored)} file(s)"); return places(stored[0], first, last) if len(stored) == 1 else []
def edit(h, p, name): o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'{name}:\n  kind: text\n  text: "{name}"\n', text=True, capture_output=True, timeout=120); return o.returncode, "\n".join(l for l in (o.stdout + o.stderr).splitlines() if "COZY_" not in l)[-420:].strip()
def words(p): o = p.cozy("get", "n0", "--json"); return o.out + o.err

for kind in os.environ.get("KINDS", "plain encrypted").split():
    plain = kind == "plain"; h, disk, p, root = project("mine", "saves", kind); log = root / "project.db-wal"; errors, other = [], []; tag = kind
    page = chrome.new_page(viewport={"width": 1440, "height": 900}); page.on("console", lambda m: m.type == "error" and errors.append(m.text[:200])); page.on("pageerror", lambda e: errors.append("PAGE " + str(e)[:300])); page.on("response", lambda r: r.status >= 500 and other.append((r.status, r.request.method, r.url[-70:])))
    url = p.cozy("open", "--json").json()["url"]; page.goto(url); page.wait_for_timeout(5000); u = urlsplit(page.url); page.goto(f"{u.scheme}://{u.netloc}{u.path.rstrip('/')}/nodes/n0"); field = page.locator('section.focus-viewport[data-focused-asset="n0"] [contenteditable][data-field="text"]')
    def typed(text): field.click(); page.keyboard.press("ControlOrMeta+a"); page.keyboard.type(text)
    def pill(ms=60000, gone=False):
        try: page.get_by_text("Can't save").first.wait_for(state="hidden" if gone else "visible", timeout=ms); return True
        except Exception as e: say("  the bar:", str(e)[:160]); return False
    def bar(): return page.evaluate("() => [...document.querySelectorAll('.pill')].map((e) => e.innerText.trim())")
    def warnings(shot):
        try: page.locator(".project-warnings-btn").first.click(timeout=4000); page.wait_for_timeout(500); page.screenshot(path=str(SHOTS / shot)); said = page.locator(".project-warnings-panel").first.inner_text(); page.keyboard.press("Escape"); return said
        except Exception as e: page.screenshot(path=str(SHOTS / shot)); return ""
    typed("Before."); page.wait_for_timeout(2500); check(f"{tag}: typed on the sound disk, it's saved", "Before." in words(p), words(p)[-200:]); check(f"{tag}: no error so far", not errors and not other, (errors, other))
    subprocess.run(["sync"]); seen = len(lost()); bad = under(p, log, plain); check(f"{tag}: the log's place on the disk is found", bool(bad), bad); disk.set(bad)
    typed("While the disk refuses."); shown = pill(); page.wait_for_timeout(1500); page.screenshot(path=str(SHOTS / f"{kind}-1-refused.png")); said = bar(); say("  the bar says:", said); say("  the kernel:", lost()[seen:][:3])
    check(f"{tag}: the bar says that the disk refuses it", shown and any("disk refused" in s for s in said), said); w = warnings(f"{kind}-2-the-warnings.png"); say("  the warnings:", w); check(f"{tag}: the project's warning says what helps", "disk refused" in w and "Make room" in w, w)
    c, o = edit(h, p, "cli1"); say("  the CLI:", c, o); check(f"{tag}: the CLI says it too", c != 0 and "disk refused" in o, o); say("  status:", str((p.cozy("status", "--json").json() or {}).get("warnings"))[:500])
    disk.set([]); gone = pill(20000, True); page.wait_for_timeout(2500); page.screenshot(path=str(SHOTS / f"{kind}-3-sound-again.png")); w = warnings(f"{kind}-4-no-warnings.png"); say("  the bar says:", bar(), "the warnings:", w); check(f"{tag}: on the sound disk it saves by itself, and says nothing more", gone and "disk refused" not in w, (bar(), w))
    drop(); say("  the log as it's on the disk:", ending(log)); h.kill(); time.sleep(1); h.start(); plain or p.unlock(); check(f"{tag}: after Cozy was killed, what was typed is there", "While the disk refuses." in words(p), words(p)[-200:]); root = p.dir if plain else p.view(); log = root / "project.db-wal"
    page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(4000); page.goto(f"{page.url.split('?')[0].rstrip('/')}/nodes/n0"); typed("Before it goes from memory."); page.wait_for_timeout(2500); had = words(p); check(f"{tag}: typed again", "Before it goes" in had, had[-200:])
    bad = under(p, log, plain); disk.set(bad); typed("Gone from memory."); shown = pill(); drop(); page.wait_for_timeout(6000); disk.set([]); page.wait_for_timeout(9000); page.screenshot(path=str(SHOTS / f"{kind}-5-gone-from-memory.png")); said = bar(); say("  the bar says:", said, "the log:", ending(log)); w = warnings(f"{kind}-6-its-warnings.png"); say("  the warnings:", w)
    check(f"{tag}: what is gone isn't taken for saved, also on the sound disk", any("disk refused" in s for s in said) and "restart Cozy" in w, (said, w)); c, o = edit(h, p, "cli2"); say("  the CLI:", c, o); check(f"{tag}: nothing more is taken", c != 0, o)
    if not plain:
        torn, out = [], bytearray(); fd = os.open(log, os.O_RDONLY); n = os.fstat(fd).st_size
        for at in range(0, n, 4096):
            try: out += os.pread(fd, 4096, at)
            except OSError: torn.append(at); out += bytes(min(4096, n - at))
        os.close(fd); (SHOTS / "gone.db-wal").write_bytes(out); (SHOTS / "gone.db").write_bytes((root / "project.db").read_bytes()); (SHOTS / "gone.txt").write_text(repr(torn)); say("  the log as it is:", n, "torn", torn)
    plain or check(f"{tag}: it locks all the same", (q := p.lock()).code == 0 and '"locked"' in q.out, (q.code, (q.out + q.err)[-300:]))
    if not plain: page.wait_for_timeout(1500); page.screenshot(path=str(SHOTS / f"{kind}-6-locked.png")); told = page.inner_text("body"); check(f"{tag}: locked, the page says that the waiting change isn't saved, and shows nothing of it", "locked before this change was saved" in told and "Gone from memory" not in told, told[:600])
    o = h.cozy("restart", timeout=120); say("  cozy restart:", o.code, (o.out + o.err)[-300:]); u = None if plain else p.unlock(); u and say("  unlock:", u.code, (u.out + u.err)[-1500:]); gone = pill(60000, True); page.wait_for_timeout(4000); page.screenshot(path=str(SHOTS / f"{kind}-7-restarted.png")); now = words(p); say("  the bar says:", bar(), "n0:", now[-260:])
    check(f"{tag}: after a restart it saves again, " + ("and the page sent what was typed" if plain else "with what was saved before"), gone and ("Gone from memory." if plain else "Before it goes from memory.") in now, now[-200:]); c, o = edit(h, p, "cli3"); check(f"{tag}: and takes what comes", c == 0, o); say("  console:", [e for e in errors if "503" not in e][:6], "5xx:", {(s, m) for s, m, _ in other})
    check(f"{tag}: no other error in the page", not [e for e in errors if not re.search("50[0-9]|ERR_|Failed to fetch|EventSource", e)], errors[:6]); page.close(); h.kill(); disk.end()
chrome.close(); pw.stop(); finish()
