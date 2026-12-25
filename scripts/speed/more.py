from lib import *
h = Home(); film = W/"projects/film"; proj = W/"projects"/("dropsh" if HOLD else "drops"); d = W/"media"; k = "h" if HOLD else "n"; names = "window.__i().names()"
def fresh(f): out = W/f"{k}-more-{f}"; out.write_bytes((d/f).read_bytes() + b"more" + k.encode()); return out
SEEN = "(v) => { Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => v }); Object.defineProperty(document, 'hidden', { configurable: true, get: () => v === 'hidden' }); if (v === 'visible') window.__m.inputs.push(['seen', performance.timeOrigin + performance.now()]); document.dispatchEvent(new Event('visibilitychange')) }"
with sync_playwright() as pw:
    g = Page(pw, h)
    def start(p): g.open(p); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500)
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def esc():
        for _ in range(6):
            g.p.keyboard.press("Escape"); g.wait(900)
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
        g.wait(700)
    def part(f):
        try: f()
        except Exception as e: say("!!", f.__name__, type(e).__name__, str(e)[:400]); g.shot(f"{k}-broke-{f.__name__}"); esc()
    def hand(at, *files):
        g.js("() => { document.getElementById('dropper')?.remove(); const i = document.createElement('input'); i.type = 'file'; i.multiple = true; i.id = 'dropper'; i.style.display = 'none'; document.body.append(i) }"); g.p.set_input_files("#dropper", [str(f) for f in files]); g.wait(300)
        return lambda: g.js("""(at) => { const data = new DataTransfer(); for (const f of document.getElementById('dropper').files) data.items.add(f); const el = document.elementFromPoint(at.x, at.y);
          for (const type of ['dragenter', 'dragover', 'drop']) el.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, composed: true, clientX: at.x, clientY: at.y, dataTransfer: data })) }""", at)
    start(proj)
    def reference_dropped():
        at = g.at("draft_0"); g.do("a picture dropped on a card with a prompt", hand(at, fresh("drop1k.png")), "true", kind="drop", after=9000 if HOLD else 6000); g.shot(f"{k}-reference")
        dbl("draft_0"); g.wait(2500); act = hand(dict(x=800, y=500), fresh("drop1k2.png")); print("under the pointer", g.js("() => { let e = document.elementFromPoint(800, 500), out = []; while (e && out.length < 12) { out.push(e.className || e.tagName); e = e.parentElement } return out }"))
        g.do("the same with the card open", act, "document.querySelectorAll('.focus-viewport img').length > 1", kind="drop", after=5000, ms=12000); g.shot(f"{k}-reference-open"); esc()
    def open_card_drop():
        dbl("pic"); g.wait(3000); print("under the pointer", g.js("() => { let e = document.elementFromPoint(660, 500), out = []; while (e && out.length < 14) { out.push(e.className || e.tagName); e = e.parentElement } return out }")); n = g.js("() => document.querySelectorAll('.take[data-take]').length")
        g.do("a picture dropped on the open card", hand(dict(x=660, y=500), fresh("drop4k.jpg")), f"document.querySelectorAll('.take[data-take]').length > {n}", kind="drop", after=6000, ms=9000); g.shot(f"{k}-open-card-drop"); esc()
    def lora():
        dbl("draft_3"); g.wait(3000); g.p.get_by_role("button", name="Models & LoRAs").first.click(timeout=8000); g.wait(2000); g.shot(f"{k}-picker"); g.p.locator(".model-picker-tabs button", has_text="LoRAs").first.click(timeout=8000); g.wait(8000); g.shot(f"{k}-loras")
        for i in range(2): g.do(f"a LoRA added {i+1}", lambda: g.p.locator(".model-picker-lora-option").first.click(timeout=8000), f"document.querySelectorAll('.model-picker-adapters li').length > {i}", kind="click", after=2500)
        g.shot(f"{k}-lora-added"); esc()
    def undo_after_reload():
        at = g.at("note"); g.p.mouse.click(at["x"], at["y"]); g.wait(400); g.p.keyboard.press("Delete"); g.wait(4000); g.p.reload(); g.ready(); g.wait(3000); g.casting(); g.wait(500); was = g.js(f"() => {names}.length")
        g.do("undo after a reload", lambda: g.p.locator("button[aria-label=Undo]").first.click(), f"{names}.length !== {was}", kind="click", after=3000); g.do("redo of it", lambda: g.p.locator("button[aria-label=Redo]").first.click(), f"{names}.length === {was}", kind="click", after=3000)
    def take_lands():
        src = W/f"{k}-landed.png"; src.write_bytes((d/"one_20.png").read_bytes() + k.encode()); at = g.at("old")
        def landed(): h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"old": {"kind": "image", "takes": [{"file": str(src)}]}})); g.js("() => window.__m.inputs.push(['landed', performance.timeOrigin + performance.now()])")
        g.do("a take lands from elsewhere, seen on the canvas", landed, "true", kind="landed", after=4000, roi=(at["x"] - 90, at["y"] - 90, at["x"] + 90, at["y"] + 90)); g.shot(f"{k}-landed")
    def tab_return():
        for i in range(2): g.js(SEEN, "hidden"); g.wait(1500); g.do(f"back to the browser's tab {i+1}", lambda: g.js(SEEN, "visible"), "document.querySelector('.canvas-root')?.offsetParent", kind="seen", after=2000, quiet=i > 0)
    def project_renamed():
        g.js("() => { history.pushState({}, '', location.pathname.replace(/^(\\/p\\/[^/]+).*/, '$1') + '/project-settings'); dispatchEvent(new PopStateEvent('popstate')) }"); g.wait(2500); g.shot(f"{k}-project-settings"); box = g.p.locator(".drawer input[type=text], .drawer input:not([type])").first; box.fill(f"Renamed {k}"); g.do("project renamed", lambda: box.press("Enter"), f"[...document.querySelectorAll('.ptab')].some((e) => e.innerText.includes('Renamed {k}'))", kind="keydown", after=2500, ms=8000); g.shot(f"{k}-project-renamed"); g.p.keyboard.press("Escape"); g.wait(900)
    def new_project():
        g.do("a new project asked for", lambda: g.p.locator("button.ptab.add").first.click(), "true", kind="click", after=3000, quiet=True); g.shot(f"{k}-new-project")
    for f in (reference_dropped, open_card_drop, undo_after_reload, take_lands, tab_return, lora, project_renamed): part(f)
    if not HOLD:
        start(film); g.warm(("hero", "clip"))
        def videos():
            V = "document.querySelector('.focus-viewport video')"; g.do("a video card opened (1080p, 58 MB a take)", lambda: dbl("clip"), f"{V}?.readyState >= 2", kind="dblclick", after=6000, quiet=True)
            for i in range(3): was = g.js(f"() => {V}?.currentSrc"); g.do(f"the next video take {i+1}", lambda: g.p.keyboard.press("ArrowRight"), f"{V} && {V}.currentSrc !== '{was}' && {V}.readyState >= 2", kind="keydown", after=2500, quiet=True, ms=6000)
            for i in range(2): was = g.js(f"() => {V}?.currentSrc"); g.do(f"back to one just seen {i+1}", lambda: g.p.keyboard.press("ArrowLeft"), f"{V} && {V}.currentSrc !== '{was}' && {V}.readyState >= 2", kind="keydown", after=2500, quiet=True, ms=6000)
            g.do("play pressed", lambda: g.p.keyboard.press("Space"), f"{V}?.currentTime > 0.05", kind="keydown", after=1500, quiet=True); g.shot("video"); esc()
        def compare():
            dbl("hero"); g.wait(4000); g.do("Compare opened (24 takes at 4K)", lambda: g.p.get_by_role("button", name="Compare").first.click(), "document.querySelectorAll('.compare-picture img').length > 1 && [...document.querySelectorAll('.compare-picture img')].every((i) => i.complete && i.naturalWidth)", kind="click", after=3000); g.shot("compare"); esc()
        def assets():
            g.do("the project's Assets opened (130 files)", lambda: g.js("() => { window.__m.inputs.push(['asked', performance.timeOrigin + performance.now()]); history.pushState({}, '', location.pathname.replace(/^(\\/p\\/[^/]+).*/, '$1') + '/assets'); dispatchEvent(new PopStateEvent('popstate')) }"), "document.querySelectorAll('.drawer img').length > 5 && [...document.querySelectorAll('.drawer img')].every((i) => i.complete)", kind="asked", after=3000); g.shot("assets"); g.p.keyboard.press("Escape"); g.wait(900)
        def quick_steps():
            dbl("hero"); g.wait(3000); el = g.p.locator(".take[data-take]").nth(12); el.scroll_into_view_if_needed(); g.wait(300); el.click(); g.wait(4000)
            for gap in (150, 400):
                def go():
                    for _ in range(5): g.p.keyboard.press("ArrowRight" if gap == 150 else "ArrowLeft"); g.p.wait_for_timeout(gap)
                g.do(f"5 takes at 4K, {gap} ms apart", go, "true", after=3000, quiet=True, roi=(60, 200, 1270, 870)); g.wait(2000)
            esc()
        for f in (videos, compare, assets, quick_steps): part(f)
        def back():
            tab = lambda name: g.p.locator(".ptab", has_text=name).first.click()
            h.cozy("open", "--json", cwd=W/"projects/small"); g.wait(2500)
            for i in range(2):
                g.do("to a small project", lambda: tab("small"), "window.__i()?.names().includes('s_1') && window.__i().cards().filter((c) => c.drawn).every((c) => c.rendered?.media.ready)", kind="click", after=1500, quiet=True)
                g.do("back to the one with 109 cards", lambda: tab("film"), "window.__i()?.names().includes('hero') && window.__i().cards().some((c) => c.drawn)", kind="click", after=2500, quiet=True); print("    every picture there:", g.js("() => window.__i().resources().loading"))
        part(back)
    g.close()
