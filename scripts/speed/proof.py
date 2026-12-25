# What must hold of a dropped file, by real mouse and keyboard, in a plain and an encrypted project. KIND=plain|sealed.
from lib import *
import re, signal
h = Home(); kind = os.environ["KIND"]; proj = W/"projects"/("plainp" if kind == "plain" else "sealed"); d = W/"media"; names = "window.__i().names()"; profile = W/f"profile-{kind}"
FAILS = []
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", kind, what, *more, flush=True)
    if not ok: FAILS.append(what)
def fresh(f, n): out = W/f"{kind}-{n}-{f}"; out.write_bytes((d/f).read_bytes() + (kind + n).encode()); return out
URLS = "(() => { const make = URL.createObjectURL, end = URL.revokeObjectURL; window.__urls = new Set(); URL.createObjectURL = (b) => { const u = make.call(URL, b); window.__urls.add(u); return u }; URL.revokeObjectURL = (u) => { window.__urls.delete(u); return end.call(URL, u) } })()"
HOLDS = "(() => { const send = window.fetch; window.fetch = async (what, how = {}) => { const url = String(what.url ?? what), method = how.method ?? what.method ?? 'GET', signal = how.signal ?? what.signal; if (window.__held && !['GET', 'HEAD'].includes(method) && /project-files\\/|assets\\/[^/]+\\/crop/.test(url)) await Promise.race([window.__held.promise, new Promise((_, no) => signal?.addEventListener('abort', () => no(signal.reason)))]); const answer = await send(what, how); if (window.__late && url.split('?')[0].endsWith(window.__late.of)) { window.__late.came++; await window.__late.promise } return answer } })()"
with sync_playwright() as pw:
    g = Page(pw, h, profile=profile); g.p.add_init_script(URLS); g.p.add_init_script(HOLDS); g.p.on("dialog", lambda x: (print("DIALOG", x.type, flush=True), x.accept()))
    PUTS = "**/project-files/**"; WAY = {"full": False}
    def hold():
        """The uploads don't go out until let_go(). The page's own requests are held, inside it: a route would slow or lose a big file's pieces."""
        g.js("() => { if (!window.__held) window.__held = Promise.withResolvers() }")
    def full(): WAY["full"] = True; g.p.route(PUTS, lambda r: r.fulfill(status=507, content_type="application/json", body=json.dumps(dict(error=dict(kind="capacity", code="disk_full", message="The disk is full")))) if r.request.method == "PUT" else r.continue_())
    def let_go():
        g.js("() => { window.__held?.resolve(); window.__held = undefined }")
        if WAY["full"]: g.wait(500); g.p.unroute(PUTS); WAY["full"] = False
    def late(of): g.js("(of) => { window.__late = Object.assign(Promise.withResolvers(), { of, came: 0 }) }", of)
    def on_time(): g.js("() => { window.__late?.resolve(); window.__late = undefined }")
    def soon(f, ms=15000):
        """Whether `f` holds within `ms`."""
        end = time.time() + ms / 1000
        while time.time() < end:
            if f(): return True
            g.wait(200)
        return bool(f())
    def called(old, new): at = g.at(old, "title"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(500); g.p.keyboard.press("Control+a"); g.p.keyboard.type(new); g.p.keyboard.press("Enter")
    def start(): g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500); [(g.p.locator("button[aria-label='Zoom out']").first.click(), g.wait(500)) for _ in range(2)]
    def server(): return g.js("async () => { const id = location.pathname.split('/')[2]; const r = await fetch(`/v1/projects/${id}`); return r.json() }")
    def asset(name): return next((a for a in server()["assets"] if a["name"] == name), None)
    def esc():
        for _ in range(6):
            g.p.keyboard.press("Escape"); g.wait(900)
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
        g.wait(500)
    def card(name): return g.js("(n) => window.__i().cards().find((c) => c.name === n) ?? null", name)
    def bounds(name): b = card(name)["bounds"]; return tuple(round(b[k]) for k in ("x", "y", "width", "height"))
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2200)
    def ns(): return g.js(f"() => {names}")
    def text(sel="body"): return g.js("(s) => document.querySelector(s)?.innerText ?? ''", sel)
    def writes(n): return [(r["m"], r["u"].split("?")[0].split("/", 3)[-1][-60:], r["body"][:120]) for r in g.reqs[n:] if r["m"] not in ("GET", "HEAD") and not r["u"].split("?")[0].endswith(("/vault", "/focus", "/held", "/estimate", "/read"))]
    def part(f):
        say("--", f.__name__); 
        try: f()
        except Exception as e: check(f.__name__ + " ran", False, type(e).__name__, str(e)[:500]); g.shot(f"{kind}-broke-{f.__name__}")
        let_go(); esc(); g.wait(500)

    def on_canvas():
        hold(); at = g.spot(); n = len(g.reqs); g.drop(at, fresh("drop4k.png", "a")); g.wait(900); g.shot(f"{kind}-1-dropped")
        new = [x for x in ns() if "drop4k" in x]; check("the dropped picture's card is there while its file is still going", len(new) == 1, new); was = bounds(new[0])
        g.p.keyboard.press("Control+a"); g.p.keyboard.type("hero"); g.wait(300); g.shot(f"{kind}-1-naming"); g.p.keyboard.press("Enter"); g.wait(500); check("it's called what was typed", "hero" in ns(), ns()); check("nothing was saved before its bytes were", not any("imports" in w[1] for w in writes(n)), writes(n))
        let_go(); g.wait(4000); a = asset("hero"); check("Calcifer has it under that name", bool(a and a.get("sha256")), a and {k: a.get(k) for k in ("name", "versions", "field", "width", "height")}); check("its card never moved or changed size", bounds("hero") == was, was, bounds("hero")); g.shot(f"{kind}-1-saved")
    def renamed_later():
        g.p.reload(); g.ready(); g.wait(2500); check("after a reload it's there, drawn from Calcifer", card("hero") is not None and card("hero")["rendered"]["media"]["ready"], card("hero") and card("hero")["rendered"]["media"]); g.shot(f"{kind}-1-reloaded")
    def escaped():
        n = len(g.reqs); before = ns(); g.drop(g.spot(), fresh("drop1k.png", "b")); g.wait(700); check("a second card came", len(ns()) == len(before) + 1); g.p.keyboard.press("Escape"); g.wait(1200)
        check("Esc in its name takes the dropped file back", sorted(ns()) == sorted(before), set(ns()) - set(before)); g.wait(2500); check("and nothing of it is saved", not any("imports" in w[1] for w in writes(n)), writes(n))
    def renamed_going():
        hold(); g.drop(g.spot(), fresh("set_4.png", "r")); g.wait(800); g.p.keyboard.press("Enter"); g.wait(400); name = next(x for x in ns() if "set_4" in x); dbl(name); g.shot(f"{kind}-2-open-while-going"); check("the card opens on its picture while its file is still going", g.js("() => { const i = document.querySelector('.focus-viewport .buffered-image img, .focus-viewport .buffered-image canvas'); return Boolean(i && i.getBoundingClientRect().width > 100) }")); esc()
        at = g.at(name, "title"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(500); g.p.keyboard.press("Control+a"); g.p.keyboard.type("later"); g.p.keyboard.press("Enter"); g.wait(600); check("it's renamed at once", "later" in ns(), ns()); many = len(ns()); seen = []
        let_go()
        for _ in range(40): seen.append(len(ns())); g.wait(100)
        check("and at Calcifer once it's there, with never a second card for it", asset("later") is not None and asset(name) is None and set(seen) == {many}, set(seen)); g.shot(f"{kind}-2-renamed")
    def renamed_meanwhile():
        """Renamed at the worst moments: Calcifer has made the card, and its answer, or the card as it was read then, comes after the new name."""
        for of, f, new in (("/imports", "set_5.png", "early"), ("/read", "set_6.png", "after")):
            late(of); g.drop(g.spot(), fresh(f, "q")); g.wait(700); g.p.keyboard.press("Enter"); came = soon(lambda: g.js("() => window.__late.came > 0")); g.wait(700); name = next(x for x in ns() if f[:5] in x); many = len(ns()); called(name, new); g.wait(2500); seen = [len(ns())]; on_time()
            for _ in range(40): seen.append(len(ns())); g.wait(100)
            check(f"renamed while the answer of {of} was late, it's one card", came and set(seen) == {many} and new in ns() and name not in ns(), came, many, set(seen), ns()); check("and one at Calcifer", soon(lambda: asset(new) is not None and asset(name) is None))
        late("/read"); g.drop(g.spot(), fresh("set_7.png", "q")); g.wait(700); g.p.keyboard.press("Enter"); soon(lambda: g.js("() => window.__late.came > 0")); g.wait(700); name = next(x for x in ns() if "set_7" in x); at = g.at(name); g.p.mouse.click(at["x"], at["y"]); g.p.keyboard.press("Delete"); g.wait(2500); on_time(); g.wait(3000); check("deleted while it was being read, it stays away", name not in ns() and asset(name) is None, ns()); g.shot(f"{kind}-2-renamed-meanwhile")
    def onto_card():
        hold(); g.drop(g.at("pic"), fresh("drop1k.png", "c")); g.wait(1200); g.shot(f"{kind}-2-take-on-its-way"); dbl("pic"); g.shot(f"{kind}-2-take-open"); check("its row has two takes, the new one shown", g.js("() => document.querySelectorAll('.take[data-take]').length") == 2, text(".focus-viewport")[:200])
        let_go(); g.wait(3500); g.shot(f"{kind}-2-take-saved"); a = asset("pic"); check("Calcifer has both", a["versions"] == 2, a["versions"])
    def onto_open():
        dbl("pic2"); g.drop(dict(x=660, y=500), fresh("drop4k.jpg", "d")); g.wait(700); g.shot(f"{kind}-3-open-dropped"); check("a picture dropped on the open card is its next take", g.js("() => document.querySelectorAll('.take[data-take]').length") == 2); g.wait(4000); g.shot(f"{kind}-3-open-saved"); a = asset("pic2"); check("Calcifer has it", a["versions"] == 2, a["versions"]); check("still open", g.js("() => !!document.querySelector('.focus-viewport')"))
    def cropped():
        """A crop, by the same way of showing what isn't stored yet: of a stored picture, then of one dropped a moment ago."""
        crop("pic2", "3-crop"); had = set(ns()); g.drop(g.spot(), fresh("drop4k.jpg", "crop")); g.wait(900); g.p.keyboard.press("Enter"); made = next(iter(set(ns()) - had)); soon(lambda: (asset(made) or {}).get("sha256")); crop(made, "3-cropd")
        g.p.reload(); g.ready(); g.wait(2500); g.shot(f"{kind}-3-crop-reloaded")
    def crop(name, shot):
        dbl(name); takes = "() => document.querySelectorAll('.take[data-take]').length"; many = g.js(takes); hold(); g.p.locator(".focus-viewport button", has_text="Crop").first.click(); g.wait(1200); box = g.p.locator("[aria-label*='rop selection'], [aria-label*='frame selection']").first.bounding_box(); print("crop", box); g.p.mouse.move(box["x"] + 1, box["y"] + 1); g.p.mouse.down(); g.p.mouse.move(box["x"] + box["width"] * .4, box["y"] + box["height"] * .3, steps=8); g.p.mouse.up(); g.wait(300); g.shot(f"{kind}-{shot}"); g.p.keyboard.press("Enter"); g.wait(900); g.shot(f"{kind}-{shot}-held")
        drawn = "() => [...document.querySelectorAll('.focus-viewport .buffered-image img, .focus-viewport .buffered-image canvas')].map((i) => { const b = i.getBoundingClientRect(), f = i.closest('.buffered-image').getBoundingClientRect(); return [Math.round(b.width), Math.round(f.width), i.naturalWidth || i.width] })"
        now = g.js(takes); served = asset(name)["versions"]; check("the cut is a take at once, before Calcifer answers", now == max(many, 1) + 1 and served == max(many, 1), (many, now, served), g.js(drawn)); esc(); g.wait(500); g.shot(f"{kind}-{shot}-canvas-held"); let_go(); soon(lambda: asset(name)["versions"] == served + 1); g.wait(1500); check("and Calcifer has it", asset(name)["versions"] == served + 1, asset(name)["versions"]); dbl(name); g.wait(1500); g.shot(f"{kind}-{shot}-saved"); check("as one take", g.js(takes) == now, g.js(takes), g.js(drawn))
        esc(); g.wait(500); g.shot(f"{kind}-{shot}-canvas")
    def onto_open_prompt():
        dbl("draft_3"); g.drop(dict(x=660, y=400), fresh("drop1k.png", "e")); g.wait(900); g.shot(f"{kind}-3-open-reference"); g.wait(4000); f = json.dumps(asset("draft_3")["fields"]); check("a picture dropped on the open card with a prompt is its reference", "drop1k" in f, f[:300])
    def onto_prompt():
        hold(); n = len(g.reqs); g.drop(g.at("draft_0"), fresh("drop1k.png", "f"), fresh("drop1k2.png", "f")); g.wait(1500); g.shot(f"{kind}-4-references"); dbl("draft_0"); g.shot(f"{kind}-4-references-open"); g.p.locator("button[aria-label=Render]").first.click(); g.wait(1200); check("a render that uses the files waits for them", not any("drop1k" in w[2] or "render" in w[1] for w in writes(n)), writes(n))
        let_go(); g.wait(6000); w = [x[1].rsplit("/", 1)[-1] for x in writes(n)]; print("order", w); f = json.dumps(asset("draft_0")["fields"]); check("Calcifer has both files as its references", f.count("drop1k") >= 2, f[:300]); g.shot(f"{kind}-4-saved")
    def busy():
        """What the computer does meanwhile, every five seconds."""
        def written(): return sum(int(l.split()[9]) for l in open("/proc/diskstats") if re.search(r" (sd[a-z]|nvme\d+n\d+|dm-\d+) ", l)) // 2048
        was = written()
        while True:
            time.sleep(5); now = written(); out = subprocess.run("ps -eo pcpu,rss,etimes,args --sort=-pcpu | head -5 | tail -4 | cut -c1-110; ls -t " + str(W) + "/home | head -5 | tr '\\n' ' '; du -sm " + str(W) + "/home | cut -f1", shell=True, capture_output=True, text=True).stdout; print("BUSY", round(os.getloadavg()[0], 1), "written", now - was, "MB |", " | ".join(out.split("\n")), flush=True); was = now
    def while_going():
        """A big file on its way: everything else goes on."""
        if os.environ.get("BUSY"): import threading; threading.Thread(target=busy, daemon=True).start()
        hold(); at = g.spot(); g.drop(at, fresh("long.mp4", "g")); g.wait(1500); g.shot(f"{kind}-5-video"); g.p.keyboard.press("Enter"); g.wait(400); n = len(g.reqs)
        dbl("draft_1"); box = g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea").first; box.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" at dusk"); g.wait(900); esc()
        at = g.at("note"); g.p.mouse.move(at["x"], at["y"]); g.p.mouse.down(); g.p.mouse.move(at["x"] + 40, at["y"] + 160, steps=8); g.p.mouse.up(); g.wait(900); g.p.mouse.click(*[g.at("draft_2")[k] for k in ("x", "y")]); g.wait(300); g.p.keyboard.press("Delete"); g.wait(1200); check("a deleted card goes", "draft_2" not in ns()); g.p.keyboard.press("Control+z"); g.wait(1500); check("Undo brings it back, not the video away", "draft_2" in ns() and any("long" in x for x in ns()), ns())
        soon(lambda: any("undo" in x[1] for x in writes(n))); w = writes(n); print("sent meanwhile", [x[:2] for x in w]); check("the words, the move, the delete and the undo were all sent meanwhile", "at dusk" in json.dumps(asset("draft_1")["fields"]) and asset("draft_2") is not None and any("undo" in x[1] for x in w)); check("and the video wasn't", not any("imports" in x[1] for x in w))
        small = len(g.reqs); g.shot(f"{kind}-5-meanwhile"); check("the page says something is being saved", "Saving" in text(), [l for l in text().splitlines() if "Sav" in l][:3]); let_go(); t = time.time(); fr = "() => window.__i().resources().frames"; f0 = g.js(fr); soon(lambda: any("long" in a["name"] and a.get("sha256") for a in server()["assets"]), 240000); print("landed after", round(time.time() - t, 1), "s, the canvas drew", g.js(fr) - f0, "frames"); print("pieces", [(round(r["at"] - g.reqs[n]["at"]), round(r.get("ms", -1)), r["m"], r["u"].split("?")[0][-12:], r.get("status")) for r in g.reqs[n:] if "project-files" in r["u"]][:90]); v = next((a for a in server()["assets"] if "long" in a["name"]), None); check("then the video lands", bool(v and v.get("sha256")), v and v["name"]); g.shot(f"{kind}-5-landed")
        dbl(v["name"]); g.wait(1500); g.p.locator("button[aria-label=Play]").first.click(); g.wait(1500); check("and plays", g.js("() => document.querySelector('.focus-viewport video')?.currentTime > 0.3")); g.shot(f"{kind}-5-plays")
    def undone():
        hold(); before = ns(); n = len(g.reqs); g.drop(g.spot(), fresh("drop12mp.jpg", "h")); g.wait(800); g.p.keyboard.press("Enter"); g.wait(500); g.p.keyboard.press("Control+z"); g.wait(1200); check("Undo takes a file back that's still going", sorted(ns()) == sorted(before), set(ns()) ^ set(before)); let_go(); g.wait(2500); check("nothing of it was saved, and nothing else undone", not any("imports" in w[1] or "undo" in w[1] for w in writes(n)), writes(n))
        hold(); g.drop(g.at("old"), fresh("drop1k.png", "h")); g.wait(900); g.p.keyboard.press("Control+z"); g.wait(1200); dbl("old"); check("and a take that's still going", g.js("() => document.querySelectorAll('.take[data-take]').length") <= 1); esc(); let_go(); g.wait(2500); check("whose card is as it was", asset("old")["versions"] == 1, asset("old")["versions"])
    def refused():
        before = ns(); full(); g.drop(g.at("draft_1"), fresh("drop1k.png", "i")); g.wait(2500); g.shot(f"{kind}-6-failed"); check("a file that can't be saved leaves no card", sorted(ns()) == sorted(before), set(ns()) ^ set(before)); check("and says so", "ran out of disk space" in text(), [l for l in text().splitlines() if "disk" in l][:3]); let_go(); g.wait(1500); f = json.dumps(asset("draft_1")["fields"]); check("the card it was dropped on keeps its words, without the file", "at dusk" in f and "drop1k" not in f, f[:300])
        full(); g.drop(g.at("old"), fresh("drop1k.png", "i2")); g.wait(2500); g.shot(f"{kind}-6-take-failed"); check("a take that can't be saved goes", asset("old")["versions"] == 1 and "ran out of disk space" in text())
    def reloaded():
        hold(); before = ns(); g.drop(g.spot(), fresh("drop4k.jpg", "j")); g.wait(800); g.p.keyboard.press("Enter"); g.wait(300); at = g.at("draft_1"); g.p.mouse.click(at["x"], at["y"]); g.p.keyboard.press("Delete"); g.wait(1500); g.p.reload(); g.ready(); g.wait(2500); check("a reload meanwhile leaves no card without its file, and keeps what was done since", sorted(ns()) == sorted(x for x in before if x != "draft_1"), set(ns()) ^ set(before)); g.shot(f"{kind}-7-reloaded")
    def restarted():
        g.drop(g.spot(), fresh("long.mp4", "k")); g.wait(700); g.p.keyboard.press("Enter"); g.wait(1500); subprocess.run(["pkill", "-9", "-f", str(W/"cozy")]); g.wait(1500); print("opened", h.cozy("open", "--port", "18818", "--json", cwd=proj if kind == "plain" else W/"projects"/"small").stdout[-200:])
        if kind == "sealed": g.wait(3000); g.shot(f"{kind}-8-locked-by-the-restart"); say("page says", text()[:300].replace("\n", " | ")); o = h.cozy("vault", "unlock", "--passphrase-file", W/"sealed.pass", cwd=proj); print("unlock", o.returncode, (o.stdout + o.stderr)[-200:])
        g.wait(40000); g.shot(f"{kind}-8-restarted"); say("page says", text()[:300].replace("\n", " | ")); lands = [x for x in ns() if "long" in x]; a = server().get("assets", []); check("Calcifer killed and started again meanwhile: the file gets there", any("k-long" in x["name"] for x in a), lands, [x["name"] for x in a if "long" in x["name"]])
    def pasted():
        g.ctx.grant_permissions(["clipboard-read", "clipboard-write"]); before = ns(); g.js("async (b) => { const bytes = Uint8Array.from(atob(b), (c) => c.charCodeAt(0)); await navigator.clipboard.write([new ClipboardItem({ 'image/png': new Blob([bytes], { type: 'image/png' }) })]) }", base64.b64encode((d/"drop1k.png").read_bytes()).decode()); g.p.mouse.click(*g.spot().values()); g.p.keyboard.press("Control+v"); g.wait(3500); new = set(ns()) - set(before); check("a pasted picture is a card", len(new) == 1, new); g.shot(f"{kind}-9-pasted"); g.p.keyboard.press("Control+z"); g.wait(2500); check("and Undo takes it away", sorted(ns()) == sorted(before), set(ns()) ^ set(before))
    def remembered():
        dbl("vid"); g.wait(2500); before = ns(); print("video", g.js("() => [...document.querySelectorAll('.focus-viewport video')].map((v) => [v.readyState, v.seeking, v.videoWidth, v.currentTime, v.networkState, v.paused])")); g.p.locator("button[aria-label=Play]").first.click(); g.wait(700); g.p.locator("button[aria-label=Pause]").first.click(); g.wait(600); print("video", g.js("() => [...document.querySelectorAll('.focus-viewport video')].map((v) => [v.readyState, v.seeking, v.videoWidth, v.currentTime, v.networkState, v.paused])")); g.p.keyboard.press("b"); soon(lambda: "Remembered" in text(), 60000); new = set(ns()) - set(before); g.shot(f"{kind}-9-remembered"); check("a remembered view is a card, and says so", len(new) == 1 and "Remembered" in text(), new)
    def on_timeline():
        g.p.mouse.click(*g.spot().values()); before = ns(); g.p.get_by_text("Video Timeline", exact=True).first.click(); g.wait(2500); g.shot(f"{kind}-9-edit"); new = set(ns()) - set(before)
        if not new: return check("an Edit card was made", False, text()[:300])
        name = new.pop(); dbl(name) if not g.js("() => !!document.querySelector('.focus-viewport')") else None; box = g.p.locator(".timeline, .tl, [class*=tl-track]").first.bounding_box(); print("timeline", box); hold(); g.drop(dict(x=box["x"] + box["width"] / 2, y=box["y"] + box["height"] / 2), fresh("clip_3.mp4", "l"), fresh("clip_4.mp4", "l")); g.wait(3500); g.shot(f"{kind}-9-timeline"); check("they're on it before they're stored", g.js("() => document.querySelectorAll('.tl-clip:not(.offline) .tl-tile img').length") >= 2); g.p.locator("button[aria-label=Play]").first.click(); g.wait(1500); print("plays", g.js("() => [...document.querySelectorAll('.tl-video video')].map((v) => [v.currentTime, v.src.slice(0, 5), v.videoWidth])")); g.shot(f"{kind}-9-timeline-plays"); g.p.locator("button[aria-label=Pause]").first.click(); let_go(); soon(lambda: "clip_4" in json.dumps(asset(name)), 120000); g.shot(f"{kind}-9-timeline-saved"); t = json.dumps(asset(name).get("timeline")); check("two videos dropped on a timeline are its clips, in order", t.count('"clip": ') == 2 and "missing" not in t and t.index("clip_3") < t.index("clip_4"), t[:400])
    def first_file():
        """A file dropped where there's no project yet."""
        g.p.locator("button.ptab.add").first.click(); g.wait(1500); g.p.get_by_role("button", name="Cancel", exact=True).first.click(); g.wait(1500); g.shot(f"{kind}-11-no-project"); print("page", g.p.url.split("/", 3)[-1]); g.drop(dict(x=800, y=450), fresh("drop1k2.png", "n")); g.wait(1500); g.shot(f"{kind}-11-first-file"); print("page", g.p.url.split("/", 3)[-1], text()[:600].replace("\n", " | ")); check("its card is there before the project is", len(ns()) == 1, ns())
        for field in ("Passphrase", "Confirm passphrase"): g.p.get_by_label(field, exact=True).fill("scratch-passphrase-2")
        g.p.get_by_role("button", name="Create project").click(); g.p.get_by_text("I saved this somewhere").first.wait_for(timeout=30000); g.shot(f"{kind}-11-recovery"); g.p.get_by_text("I saved this somewhere").first.click(); g.p.get_by_role("button", name="Done", exact=True).click(); g.wait(6000); g.shot(f"{kind}-11-first-file-made"); check("the project made, the file is its first card", len(ns()) == 1 and "drop1k2" in ns()[0], ns(), g.p.url.split("/", 3)[-1]); g.p.locator("input.nm-field").first.click(); g.p.keyboard.press("Enter"); check("named, Calcifer has it", soon(lambda: any(x.get("sha256") for x in server().get("assets", []))), [x["name"] for x in server().get("assets", [])]); g.shot(f"{kind}-11-first-file-named")
    def locked():
        """Locked with a file on its way: nothing of it is left in the page, and nothing was ever written by the browser."""
        hold(); g.drop(g.spot(), fresh("drop4k.png", "m")); g.wait(900); urls = g.js("() => [...window.__urls]"); check("the page draws dropped files from their own addresses", len(urls) >= 1, len(urls)); kept = "async () => ({ local: Object.entries({ ...localStorage }).filter(([k, v]) => /page:|blob:|data:/.test(k + v)), session: Object.entries({ ...sessionStorage }).filter(([k, v]) => /drop|page:|blob:/.test(k + v)), caches: await caches.keys(), idb: (await indexedDB.databases()).map((d) => d.name) })"
        k = g.js(kept); check("the browser's own stores hold nothing of them", not any(k.values()), k); blobs = [(p.name, p.stat().st_size) for p in profile.rglob("*") if "blob_storage" in str(p) and p.is_file()]; check("nor do its files on the disk", not blobs, blobs[:5])
        if kind == "plain": let_go(); return
        o = h.cozy("lock", cwd=proj); say("lock", o.returncode, (o.stdout + o.stderr)[-300:]); g.wait(3000); g.shot(f"{kind}-10-locked"); left = g.js("() => [...window.__urls]"); check("locked, every address is given back", not left, left[:3]); gone = g.js("async (urls) => Promise.all(urls.map((u) => new Promise((done) => { const i = new Image(); i.onload = () => done('drawn'); i.onerror = () => done('gone'); i.src = u })))", urls); check("and draws nothing any more", all(x == "gone" for x in gone), gone); check("the page names none of it", "drop4k" not in text() and "hero" not in text(), text()[:300])
    start()
    for f in (on_canvas, renamed_later, escaped, renamed_going, renamed_meanwhile, onto_card, onto_open, cropped, onto_open_prompt, onto_prompt, while_going, undone, refused, reloaded, pasted, remembered, on_timeline, restarted, locked, first_file):
        if not os.environ.get("ONLY") or f.__name__ in os.environ["ONLY"].split("+"): part(f)
    bad = [(r["u"][:90], r["status"]) for r in g.reqs if r.get("status", 0) >= 500]; print("5xx", bad); print("4xx", [(r["m"], r["u"][:110], r["status"]) for r in g.reqs if 400 <= r.get("status", 0) < 500]); print("console", g.bad); print("FAILS", kind, len(FAILS), FAILS, flush=True); g.close()
