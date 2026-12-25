from lib import *
h = Home(); film, d = W/"projects/film", W/"media"; k = "h" if HOLD else "n"
names = "window.__i().names()"
with sync_playwright() as pw:
    g = Page(pw, h); g.open(film); g.casting(); g.wait(1500)
    fit = lambda: (g.p.mouse.move(5, 500), g.p.keyboard.press("f"), g.wait(1200))
    fit()
    def click(name): at = g.at(name); g.p.mouse.click(at["x"], at["y"])
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def esc(): g.p.keyboard.press("Escape"); g.wait(900)
    def drop(at, *files):
        """Files let go on the canvas, as the browser hands them over."""
        g.js("() => { document.getElementById('dropper')?.remove(); const i = document.createElement('input'); i.type = 'file'; i.multiple = true; i.id = 'dropper'; i.style.display = 'none'; document.body.append(i) }"); g.p.set_input_files("#dropper", [str(f) for f in files])
        g.js("""(at) => { const data = new DataTransfer(); for (const f of document.getElementById('dropper').files) data.items.add(f); const el = document.elementFromPoint(at.x, at.y);
          for (const type of ['dragenter', 'dragover', 'drop']) el.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, composed: true, clientX: at.x, clientY: at.y, dataTransfer: data })) }""", at)
    def step(name, act, shown, **o):
        try: return g.do(name, act, shown, **o)
        except Exception as e: say("!!", name, type(e).__name__, str(e)[:300]); g.shot("broke-" + name.replace(" ", "-")[:30])
    now = lambda: set(g.js(f"() => {names}"))
    # Cards.
    click(f"one_{1 if HOLD else 2}"); g.wait(400); one = f"one_{1 if HOLD else 2}"
    step("delete a card", lambda: g.p.keyboard.press("Delete"), f"!{names}.includes('{one}')", kind="keydown"); step("undo the delete", lambda: g.p.keyboard.press("Control+z"), f"{names}.includes('{one}') && window.__i().card('{one}')?.rendered?.media.ready", kind="keydown"); g.wait(2500)
    two = f"one_{7 if HOLD else 8}"; click(two); g.wait(400); was = len(now())
    step("duplicate a card", lambda: g.p.keyboard.press("Control+d"), f"{names}.length > {was}", kind="keydown", after=2500); g.shot(f"{k}-duplicated"); step("undo the duplicate", lambda: g.p.keyboard.press("Control+z"), f"{names}.length === {was}", kind="keydown", after=1500); g.wait(2500)
    def drag():
        at = g.at(two); g.p.mouse.move(at["x"], at["y"]); g.p.mouse.down(); g.p.mouse.move(at["x"] + 30, at["y"] + 12, steps=6); g.p.mouse.up()
    step("drag a card", drag, "true", after=1500); fit()
    # Files dropped.
    empty = g.js("() => { const c = window.__i().cards(); for (let y = 150; y < 900; y += 30) for (let x = 330; x < 1500; x += 30) if (!c.some((b) => x > b.bounds.x - 25 && x < b.bounds.x + b.bounds.width + 25 && y > b.bounds.y - 25 && y < b.bounds.y + b.bounds.height + 25)) return { x, y }; return { x: 800, y: 960 } }"); say("empty", empty)
    for i, f in enumerate(("drop4k.png", "drop12mp.jpg", "drop1k.png", "clip_7.mp4", "long.mp4")):
        was = len(now()); src = d/f
        if HOLD: src = W/f"held-{f}"; src.write_bytes((d/f).read_bytes() + b"\0")
        r = step(f"drop {f} on the canvas", lambda: drop(empty, src), f"{names}.length > {was}", kind="drop", after=1800); g.shot(f"{k}-dropped-{i}")
        step(f"its name given ({f})", lambda: g.p.keyboard.press("Enter"), "window.__i().cards().filter((c) => c.drawn).every((c) => !c.rendered || c.rendered.media.ready || !c.rendered.media.key)", kind="keydown", after=6000 if HOLD else 4000); g.shot(f"{k}-named-{i}"); fit()
    # A card open.
    g.wait(2000); step("open a card", lambda: dbl("set"), "document.querySelector('.buffered-image')?.dataset.displayedResolution === 'original'", kind="dblclick", after=1500); takes = "document.querySelectorAll('.take[data-take]').length"; roi = (420, 120, 1180, 760)
    was = g.js(f"() => {takes}"); sha = g.js("() => document.querySelector('.buffered-image').dataset.displayedSha"); src = W/f"{k}-take.png"; src.write_bytes((d/"drop1k2.png").read_bytes() + k.encode())
    step("drop a picture on the open card", lambda: drop(dict(x=800, y=450), src), f"document.querySelector('.buffered-image')?.dataset.displayedSha !== '{sha}' && document.querySelector('.buffered-image')?.dataset.displayedSha", kind="drop", after=2500, roi=roi); g.shot(f"{k}-take-dropped")
    was = g.js(f"() => {takes}"); step("discard a take", lambda: g.p.locator(".take-at .take-off").first.click(force=True), f"{takes} < {was}", kind="click", after=1500); step("undo in the open card", lambda: (g.p.locator("button[aria-label=Undo]").first.click()), f"{takes} === {was}", kind="click", after=2000)
    step("rename: name given", lambda: (g.p.keyboard.press("F2"), g.wait(300), g.p.keyboard.press("Control+a"), g.p.keyboard.type(f"renamed_{k}"), g.p.keyboard.press("Enter")), f"document.querySelector('.focus-name-text')?.innerText === 'renamed_{k}'", kind="keydown", after=2000)
    step("new draft take", lambda: g.p.locator("[data-new-take-btn]").first.click(), "document.querySelector('[data-take-draft]')", kind="click", after=1500); g.shot(f"{k}-draft"); esc()
    # What waits behind an upload: a big file dropped, then a box deleted.
    big = W/f"{k}-big.mp4"; big.write_bytes((d/"long.mp4").read_bytes() * 3 + k.encode()); say("big", big.stat().st_size / 1e6, "MB"); g.casting(False)
    drop(empty, big); g.wait(1200); g.p.keyboard.press("Enter"); t = time.time() * 1000; n = len(g.reqs); three = "one_10" if HOLD else "one_11"; g.p.mouse.move(5, 500); click(three); g.wait(300); g.p.keyboard.press("Delete"); g.wait(12000)
    for r in g.reqs[n:]:
        if r["m"] not in ("GET", "HEAD"): print("   after the drop", f"{r['at']-t:7.0f}", f"{r.get('ms', -1):6.0f} ms", r["m"], r["u"][:120], r["body"][:100])
    # Loaded again: does Undo still show at once?
    g.p.reload(); g.ready(); g.casting(); g.wait(1500); was = len(now()); step("undo after a reload", lambda: g.p.locator("button[aria-label=Undo]").first.click(), f"{names}.length !== {was}", kind="click", after=2000)
    say("saved on the server:", h.cozy("status", "--json", cwd=film).stdout[:300]); g.close()
