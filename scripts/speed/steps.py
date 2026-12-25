from lib import *
h = Home(); SHA = "document.querySelector('.buffered-image')?.dataset.displayedSha"; RES = "document.querySelector('.buffered-image')?.dataset.displayedResolution"; roi = (60, 200, 1270, 870)
with sync_playwright() as pw:
    g = Page(pw, h); g.open(W/"projects/film"); g.wait(1500); g.p.keyboard.press("f"); g.wait(1500); g.warm(("hero", "set")); g.casting()
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def rail(k): el = g.p.locator(".take[data-take]").nth(k); el.scroll_into_view_if_needed(); g.wait(400); el.click()
    for card, middle in (("set", 6), ("hero", 12)):
        g.do(f"{card}: opened, thumbnails made", lambda: dbl(card), f"{RES} === 'original'", after=2500, kind="dblclick", roi=roi, quiet=card == "set")
        rail(middle); g.wait(5000)
        def step(name, key, **o):
            was = g.js(f"() => {SHA}"); return g.do(f"{card}: {name}", lambda: g.p.keyboard.press(key), f"{SHA} !== '{was}' && {RES} === 'original'", after=2500, kind="keydown", roi=roi, quiet=True, **o)
        for i in range(2): g.traced(lambda: step(f"a take back, its file decoded ahead {i+1}", "ArrowDown"))
        for i in range(2): g.traced(lambda: step(f"back to one just seen {i+1}", "ArrowUp"))
        for i in range(2): step(f"left/right {i+1}", "ArrowLeft"); step(f"right again {i+1}", "ArrowRight")
        def quick():
            for _ in range(5): g.p.keyboard.press("ArrowRight"); g.p.wait_for_timeout(150)
        g.traced(lambda: g.do(f"{card}: 5 takes, 150 ms apart", quick, "true", after=3500, kind="keydown", roi=roi, quiet=True))
        was = g.js(f"() => {SHA}"); g.traced(lambda: g.do(f"{card}: a far take clicked", lambda: rail(0), f"{SHA} !== '{was}' && {RES} === 'original'", after=3000, kind="click", roi=roi, quiet=True)); g.shot(f"steps-{card}")
        # The same pictures, held as decoded pixels in the page's memory instead of <img> elements: what a step costs then.
        files = [r["u"] for r in g.reqs if "/files/" in r["u"] and r["u"].endswith(".png")][-4:]; print("files", len(files))
        g.js("""async (files) => { const all = window.__two = { img: [], bmp: [] }; const box = document.createElement('div'); box.id = 'two'; Object.assign(box.style, { position: 'fixed', left: '60px', top: '200px', width: '1210px', height: '670px', zIndex: 99999, background: '#000' }); document.body.append(box);
          for (const f of files) { const blob = await (await fetch('/' + f)).blob(); const i = new Image(); i.decoding = 'async'; i.src = URL.createObjectURL(blob); i.style.cssText = 'width:100%;height:100%;object-fit:contain'; await i.decode(); all.img.push(i);
            const c = document.createElement('canvas'), b = await createImageBitmap(blob); c.width = b.width; c.height = b.height; c.style.cssText = i.style.cssText; c.getContext('bitmaprenderer').transferFromImageBitmap(b); all.bmp.push(c) } }""", files)
        g.wait(3000)
        for kind in ("img", "bmp"):
            for turn in range(2):
                for k in range(len(files)): g.do(f"{card}: prototype {kind}, round {turn+1}, picture {k+1}", lambda: g.js("([kind, k]) => { window.__m.inputs.push(['keydown', performance.timeOrigin + performance.now()]); document.getElementById('two').replaceChildren(window.__two[kind][k]) }", [kind, k]), "true", after=1300, kind="keydown", roi=roi, quiet=True)
        g.js("() => { document.getElementById('two').remove(); delete window.__two }"); g.p.keyboard.press("Escape"); g.wait(1500)
    g.close()
