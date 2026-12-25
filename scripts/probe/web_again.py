"""cl-1631: Cozy ends and starts again while the project's disk still refuses what it saves, and is full. The page has a change that Calcifer answered with a refusal, though its log had it in memory: asked again, it mustn't hear that it's saved."""
from pathlib import Path
exec((Path(__file__).with_name("web_saves.py")).read_text().split('\nfor kind in os.environ')[0])
def full(disk, leaves):
    """All of the disk but so many bytes is taken."""
    f = disk.at / "filler"; st = os.statvfs(disk.at); must(sudo("fallocate", "-l", st.f_bavail * st.f_frsize - leaves, f)); st = os.statvfs(disk.at); say("  free on the disk:", st.f_bavail * st.f_frsize); return f
for side in SIDES:
    for kind in os.environ.get("KINDS", "plain encrypted").split():
        plain = kind == "plain"; h, disk, p, root = project(side, "again", kind); log = root / "project.db-wal"; tag = f"{side}, {kind}"
        page = chrome.new_page(viewport={"width": 1440, "height": 900}); page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(5000); u = urlsplit(page.url); page.goto(f"{u.scheme}://{u.netloc}{u.path.rstrip('/')}/nodes/n0"); field = page.locator('section.focus-viewport[data-focused-asset="n0"] [contenteditable][data-field="text"]')
        def typed(text): field.click(); page.keyboard.press("ControlOrMeta+a"); page.keyboard.type(text)
        def bar(): return page.evaluate("() => [...document.querySelectorAll('.pill')].map((e) => e.innerText.trim())")
        def warned(shot):
            try: page.locator(".project-warnings-btn").first.click(timeout=4000); page.wait_for_timeout(500); page.screenshot(path=str(SHOTS / shot)); said = page.locator(".project-warnings-panel").first.inner_text(); page.keyboard.press("Escape"); return said
            except Exception: page.screenshot(path=str(SHOTS / shot)); return ""
        typed("Before."); page.wait_for_timeout(2500); check(f"{tag}: typed on the sound disk, it's saved", "Before." in words(p), words(p)[-200:])
        subprocess.run(["sync"]); size = log.stat().st_size; disk.set(under(p, log, plain)); typed("While the disk refuses.")
        try: page.get_by_text("Can't save").first.wait_for(timeout=60000); shown = True
        except Exception: shown = False
        check(f"{tag}: the bar says that the disk refuses it", shown and any("disk refused" in s for s in bar()), bar())
        h.kill(); filler = full(disk, size // 2); time.sleep(1); h.start(); q = None if plain else p.unlock(); say("  the log had", size, "bytes; started again", q and (q.code, (q.out + q.err)[-200:])); page.wait_for_timeout(15000); page.screenshot(path=str(SHOTS / f"{side}-{kind}-a1.png")); said = bar(); w = warned(f"{side}-{kind}-a2.png"); say("  the bar says:", said, "the warnings:", w, "n0:", words(p)[-120:])
        check(f"{tag}: asked again after a restart, it isn't taken for saved", any("disk refused" in s for s in said), said); check(f"{tag}: and the project says why", "disk refused" in w, w)
        c, o = edit(h, p, "cli1"); say("  the CLI:", c, o); check(f"{tag}: the CLI hears it too", c != 0 and "disk refused" in o, (c, o))
        sudo("rm", filler); disk.set([]); o = h.cozy("restart", timeout=120); say("  cozy restart:", o.code, (o.out + o.err)[-200:]); plain or p.unlock()
        try: page.get_by_text("Can't save").first.wait_for(state="hidden", timeout=60000); gone = True
        except Exception: gone = False
        page.wait_for_timeout(4000); page.screenshot(path=str(SHOTS / f"{side}-{kind}-a3.png")); check(f"{tag}: started again on the sound disk, it is saved", gone and "While the disk refuses." in words(p) and "disk refused" not in warned(f"{side}-{kind}-a4.png"), (bar(), words(p)[-120:]))
        drop(); h.kill(); time.sleep(1); h.start(); plain or p.unlock(); check(f"{tag}: and on the disk", "While the disk refuses." in words(p), words(p)[-200:]); page.close(); h.kill(); disk.end()
chrome.close(); pw.stop(); finish()
