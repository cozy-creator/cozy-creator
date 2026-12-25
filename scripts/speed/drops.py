from lib import *
h = Home(); proj = W/"projects"/("dropsh" if HOLD else "drops"); d = W/"media"; k = "h" if HOLD else "n"; names = "window.__i().names()"
def fresh(f):  # its own bytes, so nothing is held from the turn before
    out = W/f"{k}-{f}"; out.write_bytes((d/f).read_bytes() + k.encode()); return out
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500); g.shot(f"{k}-start")
    def hand(at, *files):
        g.js("() => { document.getElementById('dropper')?.remove(); const i = document.createElement('input'); i.type = 'file'; i.multiple = true; i.id = 'dropper'; i.style.display = 'none'; document.body.append(i) }"); g.p.set_input_files("#dropper", [str(f) for f in files]); g.wait(300)
        return lambda: g.js("""(at) => { const data = new DataTransfer(); for (const f of document.getElementById('dropper').files) data.items.add(f); const el = document.elementFromPoint(at.x, at.y);
          for (const type of ['dragenter', 'dragover', 'drop']) el.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, composed: true, clientX: at.x, clientY: at.y, dataTransfer: data })) }""", at)
    def around(at, r=170): return (max(0, at["x"] - r), max(0, at["y"] - r), min(1600, at["x"] + r), min(1000, at["y"] + r))
    def spot():
        """Bare canvas, with room for a card."""
        return g.js("() => { const c = window.__i().cards(); for (let y = 200; y < 880; y += 20) for (let x = 420; x < 1450; x += 20) if (!c.some((b) => x + 190 > b.bounds.x && x - 190 < b.bounds.x + b.bounds.width && y + 190 > b.bounds.y && y - 60 < b.bounds.y + b.bounds.height)) return { x, y }; return null }")
    READY = "window.__i().cards().filter((c) => c.drawn).every((c) => !c.rendered || c.rendered.media.ready || !c.rendered.media.key)"
    for i in range(3): g.p.locator("button[aria-label='Zoom out']").first.click(); g.wait(500)
    for f in ("drop4k.png", "drop12mp.jpg", "clip_7.mp4"):
        at = spot(); say(f, "at", at)
        if not at: g.shot(f"{k}-no-room"); break
        was = g.js(f"() => {names}.length"); act = hand(at, fresh(f)); g.do(f"{f} dropped on the canvas", act, f"{names}.length > {was}", kind="drop", after=2500, roi=around(at)); g.shot(f"{k}-canvas-{f}")
        g.do(f"{f}: named with Enter", lambda: g.p.keyboard.press("Enter"), READY, kind="keydown", after=7000 if HOLD else 5000, roi=around(at), quiet=False); g.shot(f"{k}-canvas-{f}-named")
    # Eight pictures at once.
    at = spot(); was = g.js(f"() => {names}.length")
    if at:
        eight = [fresh(f"big_{i}.png") for i in range(8)]; act = hand(at, *eight); g.do("8 pictures at 4K dropped together", act, f"{names}.length > {was}", kind="drop", after=9000, quiet=True); g.shot(f"{k}-eight")
    g.p.keyboard.press("f"); g.wait(2500)
    # On a card: its next take.
    for f, card in (("drop1k.png", "pic"), ("drop4k.jpg", "pic2"), ("clip_9.mp4", "vid")):
        at = g.at(card); act = hand(at, fresh(f)); g.do(f"{f} dropped on a card on the canvas", act, "true", kind="drop", after=9000 if HOLD else 5000, roi=around(at, 90)); g.shot(f"{k}-card-{f}")
    at = g.at("old"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(3000); sha = g.js("() => document.querySelector('.buffered-image')?.dataset.displayedSha")
    act = hand(dict(x=660, y=560), fresh("drop1k2.png")); g.do("a picture dropped on the open card", act, f"document.querySelector('.buffered-image')?.dataset.displayedSha && document.querySelector('.buffered-image').dataset.displayedSha !== '{sha}'", kind="drop", after=2500, roi=(60, 130, 1270, 870)); g.shot(f"{k}-open-card"); g.p.keyboard.press("Escape"); g.wait(1500)
    # What's done after a big file is dropped: when it's saved.
    big = W/f"{k}-big.mp4"; big.write_bytes((d/"long.mp4").read_bytes() + k.encode()); say("big", round(big.stat().st_size / 1e6), "MB"); g.casting(False); at = spot(); hand(at or dict(x=1400, y=850), big)(); g.wait(900); g.p.keyboard.press("Enter"); g.wait(200); t = time.time() * 1000; n = len(g.reqs)
    at = g.at("draft_1"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(1500); print("after the big drop: Render pressed at", round(time.time() * 1000 - t)); g.p.locator("button[aria-label=Render]").first.click(); g.wait(1500); g.shot(f"{k}-render-behind-upload"); g.wait(30000 if HOLD else 20000); g.shot(f"{k}-render-after-upload")
    for r in g.reqs[n:]:
        if r["m"] not in ("GET", "HEAD") and not r["u"].endswith(("/vault", "/focus", "/held", "/estimate")): print("   after the big drop", f"{r['at']-t:7.0f}", f"{r.get('ms', -1):6.0f} ms", r["m"], r["u"][:130], r["body"][:80])
    g.close()
