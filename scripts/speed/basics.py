from lib import *
h = Home(); film, small = W/"projects/film", W/"projects/small"
SHA = "document.querySelector('.buffered-image')?.dataset.displayedSha"
RES = "document.querySelector('.buffered-image')?.dataset.displayedResolution"
PICS = "(() => { const i = window.__i(); if (!i || !i.names().length) return false; const c = i.cards().filter((c) => c.drawn && c.rendered); return c.length > 0 && c.every((c) => c.rendered.media.ready || !c.rendered.media.key) && i.resources().loading === 0 })()"
with sync_playwright() as pw:
    g = Page(pw, h, webgl=bool(os.environ.get("WEBGL")))
    # 1. The project opened in a new tab, nothing cached.
    url = json.loads(h.cozy("open", "--json", cwd=film).stdout.strip().splitlines()[-1])["url"]; g.casting()
    for turn in ("cold", "again"):
        n = len(g.reqs); t = time.time() * 1000; g.p.goto(url, wait_until="commit"); first = g.until("window.__i()?.cards().some((c) => c.drawn)", 60000); whole = g.until(PICS, 60000)
        marks = g.js("() => ({ paint: performance.getEntriesByType('paint').map((e) => [e.name, Math.round(e.startTime)]), origin: performance.timeOrigin })")
        rs = g.reqs[n:]; o = marks["origin"]
        print("RESULT", json.dumps(dict(action=f"open project ({turn})", cards=first and round(first-o), pictures=whole and round(whole-o), paint=marks["paint"], requests=len(rs), kb=round(sum(r.get("bytes", 0) for r in rs)/1000), code_kb=round(sum(r.get("bytes", 0) for r in rs if r["u"].startswith("assets/"))/1000), long=[(round(a-o), round(b)) for a, b in g.js("() => window.__m.long")], open=g.js("() => window.__i().resources().open"), graphics=g.js("() => window.__i().resources().graphics"))), flush=True)
        for r in rs[:60]: print("   ", f"{r['at']-o:7.0f}", f"{r.get('ms', -1):6.0f} ms", f"{r.get('bytes', 0)/1000:8.1f} kB", r["m"], r["u"][:140], r.get("status"), "cached" if r.get("cached") else "")
        g.shot(f"open-{turn}")
    g.ready(); w, hh = 1600, 1000
    # 2. Moving about.
    def pan():
        g.p.mouse.move(800, 940); g.p.keyboard.down("Space"); g.p.mouse.down()
        for i in range(60): g.p.mouse.move(800 - i * 8, 940 - i * 5); g.p.wait_for_timeout(16)
        g.p.mouse.up(); g.p.keyboard.up("Space")
    def wheel(by, n=20):
        g.p.mouse.move(800, 500); g.p.keyboard.down("Control")
        for _ in range(n): g.p.mouse.wheel(0, by); g.p.wait_for_timeout(16)
        g.p.keyboard.up("Control")
    g.do("pan 60 moves", pan, "true", after=1500); g.do("zoom in 20 steps", lambda: wheel(-60), "true", after=2500); g.shot("zoomed-in"); g.do("zoom out 20 steps", lambda: wheel(60), "true", after=2500); g.do("zoom in again", lambda: wheel(-60), "true", after=2500, quiet=True); g.do("zoom out again", lambda: wheel(60), "true", after=2500, quiet=True)
    g.p.mouse.move(5, 500)
    fit = lambda: (g.p.keyboard.press("f"), g.wait(1200))
    fit(); g.shot("fit"); g.do("hover across 60 moves", lambda: [(g.p.mouse.move(300 + i * 15, 300 + i * 6), g.p.wait_for_timeout(16)) for i in range(60)], "true", after=500, quiet=True)
    # 3. A card opened, its takes walked through.
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    roi = (420, 120, 1180, 760)
    g.do("open the card with 24 takes at 4K", lambda: dbl("hero"), f"{RES} === 'original'", after=2500, kind="dblclick", roi=roi); g.shot("card-open")
    for i in range(6):
        was = g.js(f"() => {SHA}"); g.do(f"take back {i+1}", lambda: g.p.keyboard.press("ArrowLeft"), f"{SHA} !== '{was}' && {RES} === 'original'", after=1200, kind="keydown", roi=roi, quiet=i > 2)
    for i in range(3):
        was = g.js(f"() => {SHA}"); g.do(f"take forth {i+1}", lambda: g.p.keyboard.press("ArrowRight"), f"{SHA} !== '{was}' && {RES} === 'original'", after=1200, kind="keydown", roi=roi, quiet=i > 1)
    was = g.js(f"() => {SHA}")
    def fast():
        for _ in range(8): g.p.keyboard.press("ArrowLeft"); g.p.wait_for_timeout(90)
    g.do("8 takes back, 90 ms apart", fast, f"{RES} === 'original' && !document.querySelector('.buffered-image').dataset.loading", after=2500, kind="keydown", roi=roi)
    def rail(k): el = g.p.locator(".take[data-take]").nth(k); el.scroll_into_view_if_needed(); el.click()
    was = g.js(f"() => {SHA}"); g.do("a far take clicked in the list", lambda: rail(1), f"{SHA} !== '{was}' && {RES} === 'original'", after=2000, kind="click", roi=roi)
    g.do("back to the canvas", lambda: g.p.keyboard.press("Escape"), "!document.querySelector('.focus-viewport')", after=1200, kind="keydown"); g.do("the same card opened again", lambda: dbl("hero"), f"{RES} === 'original'", after=2000, kind="dblclick", roi=roi); g.p.keyboard.press("Escape"); g.wait(1200)
    g.do("open a card with one picture", lambda: dbl("one_4"), f"{RES} === 'original'", after=1000, kind="dblclick", roi=roi); g.p.keyboard.press("Escape"); g.wait(1200)
    g.do("open a video card", lambda: dbl("clip"), "document.querySelector('.focus-viewport video')?.readyState >= 2 || document.querySelector('.focus-viewport .media img')?.complete", after=2500, kind="dblclick", roi=roi); g.shot("video-open")
    print("video html", g.js("() => document.querySelector('.focus-viewport .media')?.outerHTML.slice(0, 1500)"))
    g.p.keyboard.press("Escape"); g.wait(1200)
    # 4. Words typed in a prompt.
    g.do("open a draft card", lambda: dbl("draft_3"), "document.querySelector('.focus-viewport [contenteditable]')", after=1500, kind="dblclick"); g.shot("draft-open")
    box = g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport [contenteditable]:not([contenteditable=false])").first; box.click(); g.p.keyboard.press("End"); g.wait(500)
    g.do("40 letters typed, 60 ms apart", lambda: g.p.keyboard.type(" a cat walks along the wall, blue hour ok", delay=60), "true", after=2500)
    g.do("one letter", lambda: g.p.keyboard.press("x"), "true", after=60, kind="keydown", quiet=True)
    g.p.keyboard.press("Escape"); g.wait(1200)
    # 5. Panels.
    for path in ("runs", "machines", "models", "packages", "settings", "projects", "new"):
        g.do(f"panel {path}", lambda: (g.p.evaluate("(p) => { history.pushState({}, '', location.pathname.replace(/^(\\/p\\/[^/]+).*/, '$1') + '/' + p); dispatchEvent(new PopStateEvent('popstate')) }", path)), "document.querySelector('.drawer')", after=1200, quiet=path not in ("runs", "machines")); g.p.keyboard.press("Escape"); g.wait(500)
    # 6. To another project and back.
    h.cozy("open", "--json", cwd=small); g.wait(1500); g.shot("tabs"); print("tabs", g.js("() => [...document.querySelectorAll('.ptab')].map((e) => e.innerText)"))
    tab = lambda name: g.p.locator(".ptab", has_text=name).first.click()
    g.do("to the other project", lambda: tab("small"), "window.__i()?.names().includes('s_1') && " + PICS, after=1000, kind="click"); g.do("back to the first", lambda: tab("film"), "window.__i()?.names().includes('hero') && " + PICS, after=1500, kind="click"); g.do("to the other again", lambda: tab("small"), "window.__i()?.names().includes('s_1') && " + PICS, after=1000, kind="click"); g.do("back again", lambda: tab("film"), "window.__i()?.names().includes('hero') && " + PICS, after=1500, kind="click")
    # 7. The browser's tab left and come back to.
    seen = "(v) => { Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => v }); Object.defineProperty(document, 'hidden', { configurable: true, get: () => v === 'hidden' }); document.dispatchEvent(new Event('visibilitychange')) }"
    g.js(seen, "hidden"); g.wait(1500); g.shot("hidden"); g.do("back to the browser's tab", lambda: g.js(seen, "visible"), "getComputedStyle(document.querySelector('.canvas-root').parentElement).display !== 'none' && document.querySelector('.canvas-root').offsetParent !== null && " + PICS, after=1500)
    say("resources", g.js("() => window.__i().resources()")); g.close()
