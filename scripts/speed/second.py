# Video takes, tabs, quick picture steps, a LoRA, the browser's tab: by real mouse and keyboard, PAGE is which page.
from lib import *
PLAIN = os.environ.get("ALL") == "plain"; tag = os.environ["PAGE"] + os.environ.get("AGAIN", ""); h = Home(); film = W/"projects/film"; small = W/"projects/small"; roi = (60, 200, 1270, 870)
SHA = "document.querySelector('.buffered-image')?.dataset.displayedSha"; RES = "document.querySelector('.buffered-image')?.dataset.displayedResolution"; V = "document.querySelector('.focus-viewport video')"; FAILS = []
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", tag, what, *more, flush=True)
    if not ok: FAILS.append(what)
# Takes as big as a render's: 1080p, 5 s, 24 fps, about 10 MB, their index first.
v = W/"clips"
if not v.exists():
    v.mkdir()
    for i in range(6): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"mandelbrot=s=1920x1080:r=24:start_scale={0.6+i*0.3}", "-t", "5", "-vf", f"hue=h={i*60},noise=alls=3:allf=t", "-c:v", "libx264", "-preset", "fast", "-b:v", "16M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(v/f"{i}.mp4")], check=True)
    h.cozy("apply", "-f", "-", cwd=small, stdin=json.dumps({"shots": {"kind": "video", "takes": [{"file": str(v/f"{i}.mp4")} for i in range(6)]}, **{f"draft_{p}": {"kind": "image", "flux.3-klein/image": {"prompt": f"a studio portrait for {p}"}} for p in ("base", "mine", "old", "base2", "mine2", "old2")}})); time.sleep(12)
with sync_playwright() as pw:
    g = Page(pw, h, profile=W/f"profile-{tag}")
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def esc():
        for _ in range(6):
            g.p.keyboard.press("Escape"); g.wait(900)
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
        g.wait(500)
    def part(f):
        if os.environ.get("ONLY") and f.__name__ not in os.environ["ONLY"].split("+"): return
        say("--", f.__name__)
        try: f()
        except Exception as e: check(f.__name__ + " ran", False, type(e).__name__, str(e)[:500]); g.shot(f"{tag}-broke-{f.__name__}"); esc()
    WATCH = """() => { window.__steps = { keys: [], seen: [] }; const s = window.__steps; let last = ''; const key = (e) => s.keys.push(performance.now()); addEventListener('keydown', key, true); const look = () => { if (window.__steps !== s) return removeEventListener('keydown', key, true)
      const v = document.querySelector('.focus-viewport video'), b = document.querySelector('.buffered-image'), now = b ? `${b.dataset.displayedSha} ${b.dataset.displayedResolution}` : `${v?.getAttribute('src')} ${v?.dataset.drawn !== undefined ? 'player' : document.querySelector('.first-frame canvas') ? 'first frame' : 'empty'}`; if (now !== last) s.seen.push([performance.now(), last = now]); requestAnimationFrame(look) }; look() }"""
    def steps(what, keys, apart):
        """What stands in the frame after each key, and when it came."""
        g.js(WATCH); g.wait(100)
        for k in keys: g.p.keyboard.press(k); g.p.wait_for_timeout(apart)
        g.wait(3000); w = g.js("() => { const s = window.__steps; window.__steps = null; return s }"); ids = {}
        out = [f"key {i+1}: " + (", ".join(f"{ids.setdefault(x.rsplit(' ', 1)[0] if 'first' not in x else x[:-12], len(ids))} {x.split(' ', 1)[1]} {t - k:.0f} ms" for t, x in w["seen"][1:] if k <= t < (w["keys"][i+1] if i + 1 < len(w["keys"]) else 1e12)) or "nothing new") for i, k in enumerate(w["keys"])]
        print(f"STEPS {tag} {what}: " + " | ".join(out), flush=True); return out
    def videos():
        dbl("shots"); g.until(f"{V}?.readyState >= 2", 15000); g.wait(5000); g.shot(f"{tag}-video-open")
        def go(name, key, after=3500):
            n = len(g.reqs); g.do(f"{tag}: {name}", lambda: g.p.keyboard.press(key), "true", kind="keydown", after=after, quiet=True, roi=roi)
        for i in range(3): go(f"video: a take back {i+1}", "ArrowRight")
        for i in range(3): go(f"video: a take forth {i+1}", "ArrowLeft")
        for i in range(2): go(f"video: back to one just seen {i+1}", "ArrowRight", 1500)
        steps("videos, at rest", ["ArrowLeft", "ArrowLeft", "ArrowRight", "ArrowRight"], 2500); steps("videos, quickly", ["ArrowLeft"] * 3, 200); steps("videos, quickly back", ["ArrowRight"] * 3, 200)
        # What's shown before the player has drawn is the same picture as after.
        def look(): im = Image.open(io.BytesIO(g.p.screenshot(clip=dict(x=300, y=250, width=700, height=450)))).convert("RGB"); return np.asarray(im, np.int16)
        g.wait(3000); g.js("() => { window.__shown = []; const look = () => { const v = document.querySelector('.focus-viewport video'), c = document.querySelector('.first-frame canvas'); window.__shown.push([Math.round(performance.now()), Boolean(v?.dataset.drawn !== undefined), Boolean(c), c && getComputedStyle(c).visibility]); if (window.__shown.length < 200) requestAnimationFrame(look) }; look() }")
        g.p.keyboard.press("ArrowRight"); early = look(); g.wait(2500); late = look(); print(f"    {tag}: early and late differ by", round(float(np.abs(early - late).mean()), 2), "at most", int(np.abs(early - late).max())); s = g.js("() => window.__shown"); print("    frames without either:", sum(1 for f in s if not f[1] and not f[2]), "of", len(s))
        if tag.startswith("mine"): check("a step to the next video shows its own first frame at once, the same as the player's", float(np.abs(early - late).mean()) < 3, round(float(np.abs(early - late).mean()), 2))
        g.p.locator("button[aria-label=Play]").first.click(); g.wait(1200); check("it plays", g.js(f"() => {V}?.currentTime > 0.3")); g.p.keyboard.press("ArrowRight"); g.wait(1500); check("a step while it plays shows the other take, at rest", g.js(f"() => {V}?.paused && {V}?.currentTime === 0")); g.shot(f"{tag}-video-stepped"); esc()
    def pictures():
        g.warm(("hero",)); dbl("hero"); g.until(f"{RES} === 'original'", 15000); g.wait(3000); rail(12); g.wait(5000)
        def quick():
            for _ in range(5): g.p.keyboard.press("ArrowLeft"); g.p.wait_for_timeout(150)
        for i in range(2): g.do(f"{tag}: 5 takes at 4K, 150 ms apart {i+1}", quick, "true", after=3500, kind="keydown", roi=roi, quiet=True); check("the one stepped to is shown whole", g.js(f"() => {RES}") == "original")
        steps("4K pictures, 150 ms apart", ["ArrowLeft"] * 5, 150); steps("4K pictures back, 150 ms apart", ["ArrowRight"] * 5, 150); steps("4K pictures, a key held", ["ArrowLeft"] * 8, 40); steps("4K pictures, at rest", ["ArrowRight"] * 3, 2000); rail(12); g.wait(4000)
        g.do(f"{tag}: a far take clicked", lambda: rail(0), "true", after=3000, kind="click", roi=roi, quiet=True); g.shot(f"{tag}-far"); check("and the far one", g.js(f"() => {RES}") == "original")
        for i in range(3): g.do(f"{tag}: one step {i+1}", lambda: g.p.keyboard.press("ArrowDown"), "true", after=2500, kind="keydown", roi=roi, quiet=True)
        esc(); g.do(f"{tag}: the same card opened again", lambda: dbl("hero"), f"{RES} === 'original'", after=2000, kind="dblclick", roi=roi, quiet=True); esc()
    def far():
        """A take far from the one shown, clicked: when its small picture stands there, and when its own file does. By the page's own marks, and by the screen's."""
        # The camera still goes back from the card just closed: a click aimed meanwhile misses.
        g.warm(("hero",)); g.wait(2500); dbl("hero"); g.until(f"{RES} === 'original'", 15000); g.wait(3000); rows = []
        for k in (12, 0, 16, 4, 20, 8, 13, 1, 17, 5):
            g.p.locator(".take[data-take]").nth(k).scroll_into_view_if_needed(); g.wait(2500)
            g.js("""() => { const s = window.__far = { at: 0, seen: [] }, b = document.querySelector('.buffered-image'); addEventListener('click', () => { s.at ||= performance.now() }, { capture: true, once: true });
              new MutationObserver(() => s.seen.push([performance.now(), b.dataset.displayedSha, b.dataset.displayedResolution])).observe(b, { attributes: true, attributeFilter: ['data-displayed-sha', 'data-displayed-resolution'] }) }""")
            f = len(g.frames); last = g.frames[-1] if g.frames else None; g.p.locator(".take[data-take]").nth(k).click(); g.wait(2500); w = g.js("() => window.__far"); t0 = g.js("(t) => performance.timeOrigin + t", w["at"])
            when = lambda res: next((round(t - w["at"]) for t, _, r in w["seen"] if r == res), None); px = pixels(last, g.frames[f:], t0, roi); rows.append((when("thumbnail"), when("original"), *px)); check("a far take ends on its own file", g.js(f"() => {RES}") == "original")
        mid = lambda i: sorted(r[i] for r in rows if r[i] is not None)[len([r for r in rows if r[i] is not None]) // 2] if any(r[i] is not None for r in rows) else None
        print(f"FAR {tag} thumbnail/original marked, first/last on the screen:", rows, "middle", [mid(i) for i in range(4)], flush=True); esc()
    def rail(k): el = g.p.locator(".take[data-take]").nth(k); el.scroll_into_view_if_needed(); g.wait(400); el.click()
    def tabs():
        P = "window.__i().cards().every((c) => !c.visible || !c.rendered?.media || c.rendered.media.ready !== false)"; tab = lambda name: g.p.locator(".ptab", has_text=name).first.click()
        for i in range(2):
            g.do(f"{tag}: to the other project {i+1}", lambda: tab("small"), "window.__i()?.names().includes('s_1') && " + P, after=1500, kind="click", quiet=True); g.do(f"{tag}: back to the first {i+1}", lambda: tab("film"), "window.__i()?.names().includes('hero') && " + P, after=2500, kind="click", quiet=True)
        g.shot(f"{tag}-back")
    def assets():
        g.do(f"{tag}: the Assets list opened", lambda: g.js("() => { history.pushState({}, '', location.pathname.replace(/^(\\/p\\/[^/]+).*/, '$1') + '/assets'); dispatchEvent(new PopStateEvent('popstate')); window.__m.inputs.push(['click', performance.timeOrigin + performance.now()]) }"), "true", after=4000, kind="click", quiet=True); g.shot(f"{tag}-assets"); esc()
    def away():
        seen = "(v) => { Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => v }); Object.defineProperty(document, 'hidden', { configurable: true, get: () => v === 'hidden' }); document.dispatchEvent(new Event('visibilitychange')); window.__m.inputs.push(['click', performance.timeOrigin + performance.now()]) }"
        for i in range(2):
            g.js(seen, "hidden"); g.wait(1500)
            if not i: g.shot(f"{tag}-hidden"); check("only an encrypted project is covered while the tab is away", g.js("() => !document.querySelector('.canvas-root')?.offsetParent") != PLAIN)
            g.do(f"{tag}: back to the browser's tab {i+1}", lambda: g.js(seen, "visible"), "document.querySelector('.canvas-root').offsetParent !== null", after=1500, kind="click", quiet=True)
        g.shot(f"{tag}-seen-again")
        g.p.set_viewport_size(dict(width=1300, height=800)); g.wait(1200); g.shot(f"{tag}-smaller"); g.p.set_viewport_size(dict(width=1600, height=1000)); g.wait(1200)
    def lora():
        me = f"draft_{tag}"; dbl(me); g.wait(2500); g.p.locator("button[aria-label^='Models and LoRAs']").first.click(timeout=8000); g.wait(2500); g.p.locator(".model-picker button", has_text="Full model").first.click(timeout=8000); g.wait(1500); g.p.locator(".model-picker-tabs button", has_text="LoRAs").first.click(timeout=8000); g.wait(6000); n = len(g.reqs)
        for i in range(2): g.do(f"{tag}: a LoRA added {i+1}", lambda: g.p.locator(".model-picker-lora-option").first.click(timeout=8000), f"document.querySelectorAll('.model-picker-adapters li').length > {i}", kind="click", after=2500, quiet=True)
        asked = [r["u"].split("?")[0][-70:] for r in g.reqs[n:] if "/models/" in r["u"]]; print("    details asked", len(asked), "for", len(set(asked)))
        words = g.js("() => window.__i().textOf ? null : document.querySelector('.focus-viewport [contenteditable]')?.innerText"); get = lambda: json.dumps(json.loads(h.cozy("get", me, "--json", cwd=small).stdout or "{}")); one = get(); check("the LoRAs are on the card at Calcifer", one.count('"ref"') >= 2, one.count('"ref"')); print("    prompt grew by", len(words or "") - len(f"a studio portrait for {tag}"))
        esc(); g.p.mouse.click(1500, 900); g.p.keyboard.press("Control+z"); g.wait(2500); two = get(); check("one Undo takes the last LoRA off, its words with it", two.count('"ref"') == one.count('"ref"') - 1 and len(two) < len(one), one.count('"ref"'), two.count('"ref"'))
    def landed():
        """A take that comes from elsewhere while its card is open: a step to it shows its first frame at once too."""
        new = v/f"new-{tag}.mp4"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"mandelbrot=s=1920x1080:r=24:start_scale={1.1 + sum(map(ord, tag)) % 40 / 100}", "-t", "3", "-vf", f"hue=h={sum(map(ord, tag)) % 360},noise=alls=3:allf=t", "-c:v", "libx264", "-preset", "fast", "-b:v", "16M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(new)], check=True)
        count = lambda: g.js("() => document.querySelectorAll('.take[data-take]').length"); dbl("shots"); g.until(f"{V}?.readyState >= 2", 15000); rail(0); g.wait(5000); many = count()
        here = (g.p, g.cdp); g.p = g.ctx.new_page(); g.p.add_init_script(INIT); g.cdp = g.ctx.new_cdp_session(g.p); g.p.goto(here[0].url.split("/nodes/")[0]); g.ready(); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500); g.drop(g.at("shots"), str(new)); g.wait(9000); g.p.close(); g.p, g.cdp = here; g.p.bring_to_front(); g.until(f"document.querySelectorAll('.take[data-take]').length > {many}", 30000); g.wait(5000); check("it's in the list", count() == many + 1, many, count())
        out = steps("a take that landed", ["ArrowRight"], 2500); check("a step to a take that landed beside the open one shows its first frame at once", "first frame" in out[0] and "empty" not in out[0], out); g.shot(f"{tag}-landed"); esc()
    def early():
        """A LoRA picked and its card closed before its model's card has come: its word comes all the same."""
        me = f"early_{tag}"; h.cozy("apply", "-f", "-", cwd=small, stdin=json.dumps({me: {"kind": "image", "flux.3-klein/image": {"prompt": "a quiet harbour"}}})); g.p.reload(); g.ready(); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(2000)
        dbl(me); g.wait(2500); g.p.locator("button[aria-label^='Models and LoRAs']").first.click(timeout=8000); g.wait(2500); g.p.locator(".model-picker button", has_text="Full model").first.click(timeout=8000); g.wait(1500); g.p.locator(".model-picker-tabs button", has_text="LoRAs").first.click(timeout=8000); g.wait(6000)
        # The first in the list has no word to bring; the next has one.
        g.p.locator(".model-picker-lora-option").first.click(timeout=8000); g.wait(4000)
        late = []; url = lambda u: "/models/" in u; g.p.route(url, late.append); g.p.locator(".model-picker-lora-option").first.click(timeout=8000); g.wait(400); esc(); closed = not g.js("() => !!document.querySelector('.focus-viewport')")
        print("    held back", len(late)); g.p.unroute(url)
        for one in late:
            try: one.continue_()
            except Exception as e: print("    gone already", str(e)[:120])
        g.wait(6000); got = h.cozy("get", me, "--json", cwd=small).stdout; check("a LoRA picked and its card closed at once: it's on, and its word comes", closed and bool(late) and '"ref"' in got and "a quiet harbour" in got and '"a quiet harbour"' not in got, closed, len(late), [l for l in got.splitlines() if "harbour" in l][:2])
    def restarted():
        """Calcifer starts anew while another project is on the screen: the pictures of this one are asked for again, as it may have been locked."""
        g.p.locator(".ptab", has_text="small").first.click(); g.wait(4000); subprocess.run(["pkill", "-9", "-f", str(W/"cozy")]); g.wait(1500); print("opened", h.cozy("open", "--port", "18818", "--json").returncode); o = h.cozy("vault", "unlock", "--passphrase-file", W/"film.pass", cwd=film); print("unlock", o.returncode, o.stderr[-200:], h.cozy("vault", "unlock", "--passphrase-file", W/"small.pass", cwd=small).returncode); g.wait(8000)
        n = len(g.reqs); g.p.locator(".ptab", has_text="film").first.click(); g.wait(8000); again = [r for r in g.reqs[n:] if "/thumbs/" in r["u"] and r.get("status") == 200]; g.shot(f"{tag}-restarted"); check("after a restart its pictures are asked for again", len(again) > 40, len(again))
    def locked():
        def held(): return g.js("async () => ({ caches: await caches.keys(), idb: (await indexedDB.databases()).map((d) => d.name), local: Object.entries({ ...localStorage }).filter(([k, v]) => v.length > 20000).map(([k]) => k) })")
        k = held(); check("the browser's own stores hold no pictures", not k["caches"] and not k["idb"] and not k["local"], k); disk = [(p.name, p.stat().st_size) for p in (W/f"profile-{tag}").rglob("*") if "blob_storage" in str(p) and p.is_file()]; check("nor do its files on the disk", not disk, disk[:4])
        n = len(g.reqs); o = h.cozy("lock", cwd=film); g.wait(3000); g.shot(f"{tag}-locked"); check("locked, the page shows nothing of it", o.returncode == 0 and "hero" not in g.js("() => document.body.innerText"))
        o = h.cozy("vault", "unlock", "--passphrase-file", W/"film.pass", cwd=film); print("unlock", o.returncode); g.wait(6000); again = [r for r in g.reqs[n:] if "/thumbs/" in r["u"] and r.get("status") == 200]; print("pictures asked for after the unlock", len(again)); check("unlocked, its pictures are asked for again: none was kept through the lock", len(again) > 20 or tag.startswith("base"), len(again)); g.shot(f"{tag}-unlocked")
    g.open(small); g.wait(2500); g.p.keyboard.press("f"); g.wait(1200); g.casting(); part(videos); part(landed); part(lora); part(early)
    g.open(film); g.wait(2500); g.p.keyboard.press("f"); g.wait(2500); g.casting()
    for f in (far, pictures, tabs, assets, away, *(() if PLAIN else (locked, restarted))): part(f)
    bad = [(r["u"][:90], r["status"]) for r in g.reqs if r.get("status", 0) >= 500]; print("5xx", bad); print("console", g.bad[:12]); print("FAILS", tag, len(FAILS), FAILS, flush=True); g.close()
