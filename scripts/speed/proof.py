# What must hold of a dropped file, by real mouse and keyboard, in a plain and an encrypted project. KIND=plain|sealed.
from lib import *
import mmap, re, signal
from pathlib import Path
h = Home(); kind = os.environ["KIND"]; proj = W/"projects"/("plainp" if kind == "plain" else "sealed"); d = W/"media"; names = "window.__i().names()"; profile = W/f"profile-{kind}"
FAILS = []
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", kind, what, *[str(m)[:1600] for m in more], flush=True)
    if not ok: FAILS.append(what); pending("then")
PAGES_REQS = []
def pending(when):
    """The requests without an answer, and the slow ones of the last minutes: what the page is waiting for."""
    now = time.time()
    for g in PAGES_REQS: print("WAITING", when, [(r["m"], r["u"].split("?")[0][-44:], round(now - r["at"] / 1000, 1), "answered" if r.get("status") else "") for r in g.reqs if "ms" not in r and r["at"] / 1000 > now - 400][-14:], "SLOW", [(r["m"], r["u"].split("?")[0][-44:], round(r["ms"] / 1000, 1), round(now - r["at"] / 1000)) for r in g.reqs if r.get("ms", 0) > 2500 and r["at"] / 1000 > now - 200][-14:], flush=True)
def fresh(f, n): out = W/f"{kind}-{n}-{f}"; out.write_bytes((d/f).read_bytes() + (kind + n).encode()); return out
URLS = "(() => { const make = URL.createObjectURL, end = URL.revokeObjectURL; window.__urls = new Set(); URL.createObjectURL = (b) => { const u = make.call(URL, b); window.__urls.add(u); return u }; URL.revokeObjectURL = (u) => { window.__urls.delete(u); return end.call(URL, u) } })()"
HOLDS = "(() => { const send = window.fetch; window.fetch = async (what, how = {}) => { const url = String(what.url ?? what), method = how.method ?? what.method ?? 'GET', signal = how.signal ?? what.signal; if (window.__held && !['GET', 'HEAD'].includes(method) && /project-files\\/|assets\\/[^/]+\\/crop/.test(url)) await Promise.race([window.__held.promise, new Promise((_, no) => signal?.addEventListener('abort', () => no(signal.reason)))]); const answer = await send(what, how); if (window.__late && url.split('?')[0].endsWith(window.__late.of)) { window.__late.came++; await window.__late.promise } return answer } })()"
# A chat that worked on the project, as Calcifer would say it: here no model runs. `window.__talk`: by card, what its row says besides.
TALKS = "(() => { const talk = " + json.dumps({
    "asker": dict(prefixes=[dict(number=1, prefix="", id="a1", asked=dict(text="Render shot, please."), calls=[dict(id="c0", name="read_box", own=True, did="Looked at shot")])], versions=1, last_number=1, work=[dict(answer="a1", asks=dict(call="c1", what="render shot", takes=dict(shot=1)))]),
    "stopped": dict(prefixes=[dict(number=1, prefix="", id="b1", asked=dict(text="Look at my boxes."), calls=[dict(id="c0", name="read_box", own=True, did="Looked at shot")], ended="It stopped here.")], versions=1, last_number=1)}) + "; const send = window.fetch; window.fetch = async (what, how = {}) => { const answer = await send(what, how), url = String(what.url ?? what).split('?')[0], method = how.method ?? what.method ?? 'GET'; if (/\\/v1\\/events/.test(url) && method === 'GET' && answer.body) { const read = new TextDecoder(), write = new TextEncoder(); let rest = ''; const row = (line) => { if (!line.startsWith('data:') || !line.includes('\"rows\"')) return line; const event = JSON.parse(line.slice(5)); for (const one of event.rows ?? []) Object.assign(one, talk[one.name]); return 'data: ' + JSON.stringify(event) }; return new Response(answer.body.pipeThrough(new TransformStream({ transform(chunk, to) { rest += read.decode(chunk, { stream: true }); const end = rest.lastIndexOf('\\n') + 1, whole = rest.slice(0, end); rest = rest.slice(end); to.enqueue(write.encode(whole.split('\\n').map(row).join('\\n'))) } })), { status: answer.status, headers: answer.headers }) } if (!answer.ok || !((method === 'GET' && /\\/v1\\/projects\\/[^/]+$/.test(url)) || /\\/v1\\/projects\\/[^/]+\\/read$/.test(url))) return answer; const state = await answer.clone().json()" + "; for (const row of [...(state.assets ?? []), ...(state.found ?? [])]) Object.assign(row, talk[row.name]); return new Response(JSON.stringify(state), { status: answer.status, headers: answer.headers }) } })()"
with sync_playwright() as pw:
    g = Page(pw, h, profile=profile); PAGES_REQS.append(g); g.p.add_init_script(URLS); g.p.add_init_script(HOLDS); g.p.add_init_script(TALKS); ASKED = []; g.p.on("dialog", lambda x: (ASKED.append(x.type), print("DIALOG", x.type, flush=True), x.accept()))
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
    def field():
        """The name field, open and taking the keys: a person types once they see it."""
        began = time.time(); there = soon(lambda: g.js("() => document.activeElement?.matches('input.nm-field')"), 10000); say("the name field came after", round((time.time() - began) * 1000), "ms" if there else "ms, not there"); g.wait(300)
    def called(old, new): at = g.at(old, "title"); g.p.mouse.dblclick(at["x"], at["y"]); field(); g.p.keyboard.press("Control+a"); g.p.keyboard.type(new); g.p.keyboard.press("Enter")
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
    def found(name):
        """Where a card is, as a person finds it: one out of view, or half behind the bar, is brought into view first."""
        for _ in range(4):
            x, y, w, tall = bounds(name)
            if x + w / 2 > 300 and x + w / 2 < 1520 and y + tall / 2 > 150 and y + tall / 2 < 820: break
            g.p.mouse.move(900, 500); g.p.mouse.wheel(x + w / 2 - 900, y + tall / 2 - 450); g.wait(1200)
        return g.at(name)
    def dbl(name): at = found(name); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2200)
    def ns(): return g.js(f"() => {names}")
    def text(sel="body"): return g.js("(s) => (document.querySelector(s)?.innerText ?? '').replace(/cozy1-[0-9a-f-]+/g, 'cozy1-…')", sel)
    def writes(n): return [(r["m"], r["u"].split("?")[0].split("/", 3)[-1][-60:], r["body"]) for r in g.reqs[n:] if r["m"] not in ("GET", "HEAD") and not r["u"].split("?")[0].endswith(("/vault", "/focus", "/held", "/estimate", "/read"))]
    def part(f):
        say("--", f.__name__); 
        try: f()
        except Exception as e: check(f.__name__ + " ran", False, type(e).__name__, str(e)[:500]); g.shot(f"{kind}-broke-{f.__name__}")
        let_go(); esc(); g.wait(500)
        pending(f.__name__); print("HOME", f.__name__, subprocess.run(f"du -sm {W}/home | cut -f1", shell=True, capture_output=True, text=True).stdout.strip(), "MB, load", os.getloadavg()[0], flush=True)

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
        at = g.at(name, "title"); g.p.mouse.dblclick(at["x"], at["y"]); field(); g.p.keyboard.press("Control+a"); g.p.keyboard.type("later"); g.p.keyboard.press("Enter"); g.wait(600); check("it's renamed at once", "later" in ns(), ns()); many = len(ns()); seen = []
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
    def opened_after():
        """A picture dropped on a card and saved: which take the card shows, on the canvas, opened, and closed again."""
        g.drop(found("pic"), fresh("drop1k.png", "o")); g.wait(6000); g.shot(f"{kind}-16-after-drop"); dbl("pic"); g.wait(1500); g.shot(f"{kind}-16-opened"); print("OPENED", text(".focus-viewport")[:80].replace("\n", " ")); esc(); g.wait(1500); g.shot(f"{kind}-16-closed")
        g.p.locator("button.ptab.add").first.click(); g.wait(1500); g.p.get_by_role("button", name="Cancel", exact=True).first.click(); g.wait(1500); g.shot(f"{kind}-16-no-project")
        LOOK = """() => [...document.querySelectorAll('canvas')].map((c) => { const x = c.getContext('2d'), d = x?.getImageData(0, 0, c.width, c.height).data; let n = 0; if (d) for (let i = 3; i < d.length; i += 40) if (d[i]) n++; const i = c.closest('.canvas-root, .board, .stage')?.canvasInspection ?? c.parentElement?.canvasInspection; return { cls: c.className, parent: c.parentElement?.className, size: [c.width, c.height], drawn: n, frames: i?.frames?.(), graphics: i?.graphics?.() } })"""
        print("CANVASES", g.js(LOOK)); print("NODES", g.js("() => ({ cards: document.querySelectorAll('[data-asset]').length, stages: [...document.querySelectorAll('.canvas-pane')].map((c) => c.parentElement.outerHTML.slice(0, 300)), url: location.pathname })"))
        g.p.mouse.move(900, 500); g.p.mouse.wheel(0, 40); g.wait(800); print("AFTER A WHEEL", g.js(LOOK)); g.shot(f"{kind}-16-no-project-wheel")
    def onto_card():
        hold(); g.drop(found("pic"), fresh("drop1k.png", "c")); g.wait(1200); g.shot(f"{kind}-2-take-on-its-way"); dbl("pic"); g.shot(f"{kind}-2-take-open"); check("its row has two takes", g.js("() => document.querySelectorAll('.take[data-take]').length") == 2, text(".focus-viewport")[:200])
        let_go(); g.wait(3500); g.shot(f"{kind}-2-take-saved"); a = asset("pic"); check("Calcifer has both", a["versions"] == 2, a["versions"])
    def onto_open():
        dbl("pic2"); g.drop(dict(x=660, y=500), fresh("drop4k.jpg", "d")); g.wait(700); g.shot(f"{kind}-3-open-dropped"); check("a picture dropped on the open card is its next take", g.js("() => document.querySelectorAll('.take[data-take]').length") == 2); g.wait(4000); g.shot(f"{kind}-3-open-saved"); a = asset("pic2"); check("Calcifer has it", a["versions"] == 2, a["versions"]); check("still open", g.js("() => !!document.querySelector('.focus-viewport')"))
    def cropped():
        """A crop, by the same way of showing what isn't stored yet: of a stored picture, then of one dropped a moment ago."""
        crop("pic2", "3-crop"); had = set(ns()); g.drop(g.spot(), fresh("drop4k.jpg", "u")); g.wait(900); g.p.keyboard.press("Enter"); made = next(iter(set(ns()) - had)); soon(lambda: (asset(made) or {}).get("sha256")); crop(made, "3-cropd")
        g.p.reload(); g.ready(); g.wait(2500); g.shot(f"{kind}-3-crop-reloaded")
    def crop(name, shot):
        dbl(name); takes = "() => document.querySelectorAll('.take[data-take]').length"; many = g.js(takes); hold(); g.p.locator(".focus-viewport button", has_text="Crop").first.click(); g.wait(1200); box = g.p.locator("[aria-label*='rop selection'], [aria-label*='frame selection']").first.bounding_box(); print("crop", box); g.p.mouse.move(box["x"] + 1, box["y"] + 1); g.p.mouse.down(); g.p.mouse.move(box["x"] + box["width"] * .4, box["y"] + box["height"] * .3, steps=8); g.p.mouse.up(); g.wait(300); g.shot(f"{kind}-{shot}"); g.p.keyboard.press("Enter"); g.wait(900); g.shot(f"{kind}-{shot}-held")
        drawn = "() => [...document.querySelectorAll('.focus-viewport .buffered-image img, .focus-viewport .buffered-image canvas')].map((i) => { const b = i.getBoundingClientRect(), f = i.closest('.buffered-image').getBoundingClientRect(); return [Math.round(b.width), Math.round(f.width), i.naturalWidth || i.width] })"
        now = g.js(takes); served = asset(name)["versions"]; check("the cut is a take at once, before Calcifer answers", now == max(many, 1) + 1 and served == max(many, 1), (many, now, served), g.js(drawn)); esc(); g.wait(500); g.shot(f"{kind}-{shot}-canvas-held"); let_go(); soon(lambda: asset(name)["versions"] == served + 1); g.wait(1500); check("and Calcifer has it", asset(name)["versions"] == served + 1, asset(name)["versions"]); dbl(name); g.wait(1500); g.shot(f"{kind}-{shot}-saved"); check("as one take", g.js(takes) == now, g.js(takes), g.js(drawn))
        esc(); g.wait(500); g.shot(f"{kind}-{shot}-canvas")
    def onto_open_prompt():
        dbl("draft_3"); g.drop(dict(x=660, y=400), fresh("drop1k.png", "e")); g.wait(900); g.shot(f"{kind}-3-open-reference"); g.wait(4000); f = json.dumps(asset("draft_3")["fields"]); check("a picture dropped on the open card with a prompt is its reference", "drop1k" in f, f[:300])
    def onto_prompt():
        hold(); n = len(g.reqs); g.drop(found("draft_0"), fresh("drop1k.png", "f"), fresh("drop1k2.png", "f")); g.wait(1500); g.shot(f"{kind}-4-references"); dbl("draft_0"); g.shot(f"{kind}-4-references-open"); g.p.locator("button[aria-label=Render]").first.click(); g.wait(1200); check("a render that uses the files waits for them", not any("drop1k" in w[2] or w[1].endswith("runs") for w in writes(n)), writes(n))
        let_go(); g.wait(6000); w = [x[1].rsplit("/", 1)[-1] for x in writes(n)]; print("order", w); check("the prompt isn't rewritten before it names both", "enhance" not in w or w.index("enhance") > [i for i, x in enumerate(writes(n)) if x[1].endswith("assets/draft_0") and "drop1k2" in x[2]][0], w); f = json.dumps(asset("draft_0")["fields"]); check("Calcifer has both files as its references", f.count("drop1k") >= 2, f[:300]); g.shot(f"{kind}-4-saved")
    def busy():
        """What the computer does meanwhile, every five seconds."""
        def written(): return sum(int(l.split()[9]) for l in open("/proc/diskstats") if re.search(r" (sd[a-z]|nvme\d+n\d+|dm-\d+) ", l)) // 2048
        was = written()
        while True:
            time.sleep(5); now = written(); out = subprocess.run("ps -eo pcpu,rss,etimes,args --sort=-pcpu | head -5 | tail -4 | cut -c1-110; ls -t " + str(W) + "/home | head -5 | tr '\\n' ' '; du -sm " + str(W) + "/home | cut -f1; find " + str(W) + "/home -type f -size +50M -printf '%s %P\\n' | sort -rn | head -4", shell=True, capture_output=True, text=True).stdout; print("BUSY", round(os.getloadavg()[0], 1), "written", now - was, "MB |", " | ".join(out.split("\n")), flush=True); was = now
    def while_going():
        """A big file on its way: everything else goes on."""
        if os.environ.get("BUSY"): import threading; threading.Thread(target=busy, daemon=True).start()
        hold(); at = g.spot(); g.drop(at, fresh("long.mp4", "g")); g.wait(1500); g.shot(f"{kind}-5-video"); g.p.keyboard.press("Enter"); g.wait(400); n = len(g.reqs)
        dbl("draft_1"); box = g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea").first; box.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" at dusk"); g.wait(900); esc()
        at = g.at("note"); g.p.mouse.move(at["x"], at["y"]); g.p.mouse.down(); g.p.mouse.move(at["x"] + 40, at["y"] + 160, steps=8); g.p.mouse.up(); g.wait(900); g.p.mouse.click(*[g.at("draft_2")[k] for k in ("x", "y")]); g.wait(300); g.p.keyboard.press("Delete"); g.wait(1200); check("a deleted card goes", "draft_2" not in ns()); g.p.keyboard.press("Control+z"); g.wait(1500); check("Undo brings it back, not the video away", "draft_2" in ns() and any("long" in x for x in ns()), ns())
        soon(lambda: any("undo" in x[1] for x in writes(n))); w = writes(n); print("sent meanwhile", [x[:2] for x in w]); check("the words, the move, the delete and the undo were all sent meanwhile", "at dusk" in json.dumps(asset("draft_1")["fields"]) and asset("draft_2") is not None and any("undo" in x[1] for x in w)); check("and the video wasn't", not any("imports" in x[1] for x in w))
        small = len(g.reqs); g.shot(f"{kind}-5-meanwhile"); check("the page says something is being saved", "Saving" in text(), [l for l in text().splitlines() if "Sav" in l][:3]); let_go(); t = time.time(); fr = "() => window.__i().resources().frames"; f0 = g.js(fr); soon(lambda: any("long" in a["name"] and a.get("sha256") for a in server()["assets"]), 240000); print("landed after", round(time.time() - t, 1), "s, the canvas drew", g.js(fr) - f0, "frames"); print("pieces", [(round(r["at"] - g.reqs[n]["at"]), round(r.get("ms", -1)), r["m"], r["u"].split("?")[0][-12:], r.get("status")) for r in g.reqs[n:] if "project-files" in r["u"]][:90]); v = next((a for a in server()["assets"] if "long" in a["name"]), None); check("then the video lands", bool(v and v.get("sha256")), v and v["name"]); g.shot(f"{kind}-5-landed")
        dbl(v["name"]); g.wait(1500); g.p.locator("button[aria-label=Play]").first.click(); g.wait(1500); check("and plays", g.js("() => document.querySelector('.focus-viewport video')?.currentTime > 0.3")); g.shot(f"{kind}-5-plays")
    def make(**cards):
        h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({name: {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": said}} if isinstance(said, str) else said for name, said in cards.items()})); check("made by the command line, they're on the page", soon(lambda: all(name in ns() for name in cards)), list(cards)); g.p.keyboard.press("Escape"); g.p.keyboard.press("f"); g.wait(1500)
        for _ in range(6):
            if all(260 < x and 60 < y and x + w < 1580 and y + tall < 900 for x, y, w, tall in map(bounds, cards)): break
            b = bounds(next(iter(cards))); g.p.mouse.move(900, 500); g.p.mouse.wheel(b[0] + b[2] / 2 - 900, b[1] + b[3] / 2 - 480); g.wait(900)
    def said(name): return ((asset(name) or {}).get("fields") or {}).get("prompt", "")
    def types(name, words):
        """In the card's words, those of its next take where it's being rendered."""
        dbl(name); at = g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea")
        if not g.js("() => !!document.querySelector('.focus-viewport')"): g.p.keyboard.press("Control+End"); g.p.keyboard.type(words); g.wait(900); return esc()
        if not at.count(): g.p.get_by_text("New Take").first.click(); g.wait(900)
        at.first.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(words); g.wait(900); esc()
    def render(name): dbl(name); g.p.locator("button[aria-label=Render]").first.click(); g.wait(900); esc()
    def named(): soon(lambda: g.p.locator("input.nm-field").count() > 0, 20000); g.p.keyboard.press("Enter"); g.wait(400)
    def unnamed():
        """Render pressed on another card while a dropped file's name field is still open, and before a dropped video's card is even there."""
        for card_, file, words in (("moor", "drop1k.png", "gorge"), ("moss", "long.mp4", None)):
            make(**{card_: f"a {card_}"}); at = found(card_); spot = g.spot(); n = len(g.reqs); had = set(ns()); g.drop(spot, fresh(file, "un"))
            if words: soon(lambda: g.p.locator("input.nm-field").count() > 0, 20000); g.p.keyboard.press("Control+a"); g.p.keyboard.type(words); g.wait(300); g.shot(f"{kind}-24-naming")
            g.p.mouse.dblclick(at["x"], at["y"]); b = g.p.locator("button[aria-label=Render]").first; b.wait_for(timeout=20000)
            if not words: soon(lambda: set(ns()) - had, 20000)
            b.click(); g.wait(900); g.shot(f"{kind}-24-{card_}"); check(f"a render pressed while the name of {file} is still open goes, once the file is there", soon(lambda: len(rendered(n)) == 1, 60000) and order(n, ("imports", ""), ("runs", card_)), [(w[0], w[1][-20:], w[2][:80]) for w in writes(n)]); esc(); new = set(ns()) - had; check("and the file is called what the field said", len(new) == 1 and (not words or f"{words}" in new), new); cancel(card_)
    def rendered(n): return [x[2] for x in writes(n) if x[1].endswith("runs")]
    def words_first():
        """Words never wait for a file: they're saved at once, and the file's name with them once it's there."""
        make(harbour="a quiet harbour", twin_1="<pic2> in the snow", twin_2="<pic2> at night"); hold(); n = len(g.reqs); g.drop(found("harbour"), fresh("drop1k.png", "w")); g.wait(1200); types("harbour", " with boats"); check("what's typed beside a file on its way is saved at once, without its name", soon(lambda: "with boats" in said("harbour")) and "drop1k" not in said("harbour"), said("harbour")); g.shot(f"{kind}-12-words-first")
        dbl("harbour"); check("and the card shows both", "with boats" in text(".focus-viewport") and "drop1k" in text(".focus-viewport"), text(".focus-viewport")[:200]); g.shot(f"{kind}-12-words-first-open"); esc()
        g.p.keyboard.press("Control+z"); check("Undo takes those words back at Calcifer too, meanwhile", soon(lambda: "with boats" not in said("harbour")), said("harbour")); g.p.keyboard.press("Control+Shift+z"); check("and Redo says them again", soon(lambda: "with boats" in said("harbour")), said("harbour"))
        g.drop(found("twin_1"), fresh("drop1k2.png", "w")); g.wait(900); types("twin_2", " in May"); check("another card's words are saved meanwhile", soon(lambda: "in May" in said("twin_2")), said("twin_2")); render("twin_2"); g.wait(1500); check("its render waits for the files, though it uses neither", not rendered(n) and not any("imports" in w[1] for w in writes(n)), rendered(n)); g.shot(f"{kind}-12-render-waits"); dbl("twin_2"); g.shot(f"{kind}-12-render-waits-open"); esc(); types("twin_1", " after all"); g.wait(1500); check("what's typed after it goes after it", "after all" not in said("twin_1"), said("twin_1"))
        let_go(); check("then the cards name the files", soon(lambda: "drop1k" in said("harbour") and "drop1k2" in said("twin_1") and "after all" in said("twin_1"), 90000)); w = [(x[1].rsplit("/", 1)[-1], x[2]) for x in writes(n)]; run = next((i for i, x in enumerate(w) if x[0] == "runs"), -1); check("the render went once, after both files, and before what was typed since", len(rendered(n)) == 1 and run > max(i for i, x in enumerate(w) if x[0] == "imports") and any("after all" in x[1] or "twin_1" == x[0] for x in w[run:]), [x[0] for x in w]); g.wait(1500); check("once each, beside the words", said("harbour").count("<") == 1 and "with boats" in said("harbour") and said("twin_1").count("<") == 2, said("harbour"), said("twin_1")); g.shot(f"{kind}-12-words-first-saved")
    def render_refused():
        """A render never goes without the file it was asked with."""
        make(door="a red door"); before = ns(); n = len(g.reqs); hold(); full(); g.drop(found("door"), fresh("drop1k.png", "x")); g.wait(900); render("door"); check("the render waits for its file", not rendered(n)); let_go(); soon(lambda: "wasn't saved" in text(), 60000); g.wait(1500); g.shot(f"{kind}-13-render-refused"); check("the file refused, nothing is rendered", not rendered(n), rendered(n)); check("the page says so", "ran out of disk space" in text() or "wasn't saved" in text(), text()[-400:].replace("\n", " | ")); check("and the card has its words, no file", said("door") == "a red door" and sorted(ns()) == sorted(before), said("door"), set(ns()) ^ set(before)); render("door"); check("asked again, it renders", soon(lambda: len(rendered(n)) == 1), rendered(n))
    def other_name():
        """Another card takes the file's name before the file is there; and the page reads the card before it hears what it's called."""
        make(gate="a gate"); had = set(ns()); f = fresh("drop1k.png", "y"); sha = __import__("hashlib").sha256(f.read_bytes()).hexdigest(); hold(); n = len(g.reqs); g.drop(found("gate"), f); g.wait(900); name = next(iter(set(ns()) - had)); render("gate")
        h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({name: {"kind": "image", "takes": [{"file": str(d/"set_8.png")}]}})); g.wait(2500); many = len(ns()); late("/imports"); let_go(); came = soon(lambda: g.js("() => window.__late.came > 0")); g.wait(3000); seen = [len(ns())]; on_time()
        for _ in range(50): seen.append(len(ns())); g.wait(100)
        words = said("gate"); of = re.search("<([^>]+)>", words); a = asset(of[1]) if of else None; check("the card names the file as Calcifer called it", bool(a) and of[1] != name and sha in str(a.get("sha256")), name, words, a and a.get("sha256")); check("the render went after that", len(rendered(n)) == 1 and [w[1].rsplit("/", 1)[-1] for w in writes(n)].index("imports") < next(i for i, w in enumerate(writes(n)) if w[1].endswith("runs")), [w[1] for w in writes(n)]); check("both cards are there, once each", came and name in ns() and of and of[1] in ns() and len(ns()) == many + 1 and max(seen) <= many + 1, many, sorted(set(seen)), ns()); g.shot(f"{kind}-14-other-name")
    def order(n, *steps):
        """Whether these went to Calcifer one after another: (the address's end, something in the body)."""
        w = writes(n); at = -1
        for end, words in steps:
            at = next((i for i, x in enumerate(w) if i > at and x[1].endswith(end) and words in x[2]), None)
            if at is None: return False
        return True
    def dropped(*files, on=None):
        """Files let go on card `on`, or on the canvas; the cards they made."""
        had = set(ns()); g.drop(found(on) if on else g.spot(), *files); g.wait(900)
        if not on: g.p.keyboard.press("Enter"); g.wait(400)
        return [x for x in ns() if x not in had]
    def cancel(name): dbl(name); g.shot(f"{kind}-17-cancel-{name}"); g.p.locator(".focus-viewport button[aria-label^=Cancel]").first.click(); g.wait(900); esc()
    def canceled():
        """A cancel waits for no upload, and a render canceled while it waits for one is never sent."""
        make(kite="a kite", tram="a tram"); n = len(g.reqs); render("kite"); check("a render is asked", soon(lambda: len(rendered(n)) == 1), rendered(n)); g.wait(2500); hold(); dropped(fresh("drop1k.png", "ca")); n = len(g.reqs); render("tram"); check("the next one waits for a file on its way", not rendered(n)); cancel("kite"); check("the first is canceled at Calcifer meanwhile", soon(lambda: any(w[1].endswith("cancel") for w in writes(n)), 5000) and not any("imports" in w[1] for w in writes(n)), writes(n))
        m = len(g.reqs); cancel("tram"); g.wait(800); g.shot(f"{kind}-17-canceled"); check("the waiting one is gone from its card", not g.js("(n) => JSON.stringify(window.__i().cards().find((c) => c.name === n)).includes('ueued')", "tram"), str(card("tram"))[:300]); let_go(); check("the file lands", soon(lambda: any("-ca-" in a["name"] and a.get("sha256") for a in server()["assets"]))); g.wait(2500); check("and the canceled render was never sent", not rendered(n), rendered(n), [w[1] for w in writes(m)])
    def in_text():
        """A file named in a text that the rendered card names."""
        make(cast={"kind": "text", "text": "the man"}, alley="a street, <cast>"); hold(); n = len(g.reqs); new = dropped(fresh("drop1k.png", "tx")); types("cast", f" <{new[0]}>"); g.shot(f"{kind}-18-text"); words = lambda: json.dumps((asset("cast") or {}).get("fields")); check("the text is saved without the file's name", soon(lambda: any(w[1].endswith("assets/cast") for w in writes(n)), 4000) and new[0] not in words(), words()); render("alley"); check("the render waits", not rendered(n)); let_go(); check("and goes after the text says the file", soon(lambda: len(rendered(n)) == 1) and order(n, ("imports", ""), ("assets/cast", new[0]), ("runs", "alley")) and new[0] in words(), words(), [w[1:] for w in writes(n)])
    def renamed_after():
        """The dropped file's card renamed after Render was pressed; and another card the same words name, renamed too."""
        make(pier="<pic2> at a pier"); hold(); n = len(g.reqs); new = dropped(fresh("drop1k.png", "ra"), on="pier"); render("pier"); found(new[0]); called(new[0], f"gull{kind}"); g.wait(900); check("the page calls it so at once", f"gull{kind}" in ns(), ns()); let_go(); check("the render goes once it's called that, and the words say so", soon(lambda: len(rendered(n)) == 1) and order(n, ("imports", ""), ("rename", "gull"), ("assets/pier", "gull"), ("runs", "pier")), [w[1:] for w in writes(n)]); check("and Calcifer has it so", said("pier") == f"<pic2> at a pier <gull{kind}>" and asset(f"gull{kind}") is not None and asset(new[0]) is None, said("pier")); g.shot(f"{kind}-19-renamed")
        hold(); new = dropped(fresh("drop1k2.png", "ra"), on="pier"); found("pic2"); called("pic2", f"sea{kind}"); check("another card is renamed meanwhile", soon(lambda: asset(f"sea{kind}") is not None), ns()); let_go(); check("the words name both as they're called now", soon(lambda: said("pier").count("<") == 3), said("pier")) and None; g.wait(1500); check("once each", said("pier") == f"<sea{kind}> at a pier <gull{kind}> <{new[0]}>", said("pier"))
    def two_of_a_name():
        """Two files of one name dropped together, while something else at Calcifer takes that name."""
        make(quay="a quay"); two = []
        for i, f in enumerate(("drop1k.png", "drop1k2.png")): p = W/f"{kind}-{i}"/f"{kind}-twice.png"; p.parent.mkdir(exist_ok=True); p.write_bytes((d/f).read_bytes() + (kind + "twice").encode()); two.append(p)
        shas = [__import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in two]; hold(); n = len(g.reqs); new = dropped(*two, on="quay"); print("called", new); render("quay"); h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({f"{kind}-twice": {"kind": "image", "takes": [{"file": str(d/"set_9.png")}]}})); g.wait(2500); let_go(); check("it renders once both are there", soon(lambda: len(rendered(n)) == 1, 60000), rendered(n)); words = re.findall("<([^>]+)>", said("quay")); check("its words name each file by its own name, the first one first", len(words) == 2 and [str((asset(w) or {}).get("sha256")).split(":")[-1] for w in words] == shas, said("quay"), [(a["name"], str(a.get("sha256"))[-64:][:8]) for a in server()["assets"] if "twice" in a["name"]], [x[:8] for x in shas]); check("before the render went", order(n, ("assets/quay", words[-1] if words else "?"), ("runs", "quay")), [w[1:] for w in writes(n)]); g.shot(f"{kind}-20-two")
    def asked_chat():
        """A question to a chat with a picture still on its way: refused, it's back where it was written; else it goes with the picture as Calcifer called it."""
        make(talk={"kind": "text", "qwen3.5/write": {"prompt": ""}}); box = g.p.locator(".chat-composer [contenteditable]:not([contenteditable=false])").first; typed = lambda: g.js("() => document.querySelector('.chat-composer [contenteditable]')?.innerText ?? ''").strip(); n = len(g.reqs); hold(); full(); dbl("talk"); g.shot(f"{kind}-21-chat"); had = set(ns()); g.drop(dict(x=800, y=500), fresh("drop1k.png", "ch")); g.wait(1200); box.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" what is this?"); g.wait(500); g.shot(f"{kind}-21-written"); print("typed", typed(), set(ns()) - had); g.p.keyboard.press("Enter"); g.wait(1200); check("the question is asked, and waits for its picture", not typed() and "what is this?" in text(".focus-viewport") and not rendered(n), typed(), rendered(n)); g.shot(f"{kind}-21-waits"); box.click(); g.p.keyboard.type("and the light?"); g.wait(500); let_go()
        check("its picture refused, it's back where it was written, before what was typed since", soon(lambda: typed().startswith("what is this?") and typed().endswith("and the light?")), typed()); g.wait(1200); g.shot(f"{kind}-21-back"); check("nothing was asked, and the page says why", not rendered(n) and "wasn't saved" in text(), rendered(n), text()[-300:].replace("\n", " | ")); check("it's kept with the project", soon(lambda: "what is this?" in said("talk")), said("talk"))
        box.click(); g.p.keyboard.press("Control+a"); g.p.keyboard.press("Delete"); g.wait(500); hold(); had = set(ns()); g.drop(dict(x=800, y=500), fresh("drop1k2.png", "ch")); g.wait(1200); new = next(iter(set(ns()) - had)); box.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" and this?"); g.wait(500); g.p.keyboard.press("Enter"); g.wait(900); h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({new: {"kind": "image", "takes": [{"file": str(d/"set_10.png")}]}})); g.wait(2500); check("it waits", not rendered(n)); let_go(); check("asked once, with the picture", soon(lambda: len(rendered(n)) == 1), rendered(n)); asks = "".join(r["body"] for r in g.reqs[n:] if r["u"].split("?")[0].endswith("/runs") and r["m"] == "POST"); of = re.findall("<([^>]+)>", asks); sha = __import__("hashlib").sha256((W/f"{kind}-ch-drop1k2.png").read_bytes()).hexdigest(); check("by the name Calcifer gave it", len(of) == 1 and of[0] != new and sha in str((asset(of[0]) or {}).get("sha256")), new, asks); g.wait(1500); g.shot(f"{kind}-21-asked")
        if g.p.locator(".chat-send[aria-label=Stop]").count(): g.p.locator(".chat-send[aria-label=Stop]").first.click(); g.wait(900)
    def chat_works():
        """What a chat asks to render, and going on, wait for a file on its way like any Render; Stop takes them back; "Don't" waits for nothing."""
        make(shot="a lamp", asker={"kind": "text", "qwen3.5/write": {"prompt": ""}}, stopped={"kind": "text", "qwen3.5/write": {"prompt": ""}}); g.p.reload(); g.ready(); g.wait(2500)
        g.p.route("**/work", lambda r: r.fulfill(status=200, content_type="application/json", body="[]")); works = lambda n: [w[2] for w in writes(n) if w[1].endswith("/work")]; button = lambda name: g.p.locator(".focus-viewport .chat").get_by_role("button", name=name, exact=True)
        for card_, press, says in (("asker", "Render", '"agree"'), ("stopped", "Go on", '"go_on"')):
            hold(); n = len(g.reqs); new = dropped(fresh("drop1k.png", "yes" + card_), on="shot"); dbl(card_); g.shot(f"{kind}-25-{card_}"); button(press).first.click(); g.wait(1500); g.shot(f"{kind}-25-{card_}-waits"); check(f"{press} in a chat waits for the file on its way, and says so", not works(n) and "Waiting" in text(".focus-viewport"), works(n), text(".focus-viewport")[-300:].replace("\n", " | "))
            let_go(); check("then it goes, after the file and the words that name it", soon(lambda: works(n), 60000) and order(n, ("imports", ""), ("assets/shot", new[0] if new else "yes" + card_), ("/work", says)), [(w[0], w[1][-20:], w[2][:120]) for w in writes(n)]); g.wait(1200); g.shot(f"{kind}-25-{card_}-went"); check("once", len(works(n)) == 1, works(n)); esc()
            hold(); n = len(g.reqs); dropped(fresh("drop1k.png", "no" + card_)); dbl(card_); button(press).first.click(); g.wait(700); button("Stop").first.click(); g.wait(900); check(f"Stop takes {press} back at once", any(w[1].endswith("cancel") for w in writes(n)) and "Waiting" not in text(".focus-viewport"), writes(n), text(".focus-viewport")[-300:].replace("\n", " | ")); g.shot(f"{kind}-25-{card_}-stopped")
            if card_ == "asker": button("Don't").first.click(); check("a no goes at once", soon(lambda: len(works(n)) == 1 and '"refuse"' in works(n)[0], 5000), works(n))
            m = len(g.reqs); let_go(); soon(lambda: any(w[1].endswith("imports") for w in writes(m)), 60000); g.wait(2500); check("and it's never sent", not works(m), works(m)); esc()
        g.p.unroute("**/work"); dbl("asker"); g.p.keyboard.type("and a hat"); g.wait(1500); away = lambda r: r.continue_() if r.request.method == "GET" else r.abort("connectionrefused"); g.p.route("**/v1/**", away); n = len(g.reqs); button("Render").first.click(); g.wait(2000); check("a yes while Calcifer can't be reached is tried, and waits", works(n) and "Waiting" in text(".focus-viewport"), works(n)); g.shot(f"{kind}-25-away-waits")
        button("Stop").first.click(); g.wait(1500); check("Stop, there beside words in the message field, takes it back", "Waiting" not in text(".focus-viewport"), text(".focus-viewport")[-300:].replace("\n", " | ")); g.shot(f"{kind}-25-away-stopped"); m = len(g.reqs); g.p.unroute("**/v1/**"); check("Calcifer back, the cancel reaches it", soon(lambda: any(r["u"].split("?")[0].endswith("cancel") and r.get("status") == 200 for r in g.reqs[m:]), 90000), writes(m)); g.wait(9000); check("and the yes never does", not works(m), works(m)); esc()
    def early():
        """Calcifer refuses a file because the project is locked, before the page has heard of the lock."""
        if kind == "plain": return
        g.p.route(PUTS, lambda r: r.fulfill(status=409, content_type="application/json", body=json.dumps(dict(error=dict(kind="conflict", code="project_locked", message="This project is locked")))) if r.request.method == "PUT" else r.continue_()); before = ns(); g.drop(g.spot(), fresh("drop4k.png", "ea")); named(); check("a file refused as the project is locked has no card", soon(lambda: sorted(ns()) == sorted(before)), set(ns()) ^ set(before)); g.wait(1000); g.shot(f"{kind}-26-refused")
        o = h.cozy("lock", cwd=proj)
        for _ in range(12):
            if o.returncode != 6: break
            g.wait(5000); o = h.cozy("lock", cwd=proj)  # Calcifer still reads an earlier file: "retry after it finishes"
        say("lock", o.returncode, (o.stdout + o.stderr)[-300:]); check("then the page hears of the lock", soon(lambda: "This project is locked" in text())); g.p.unroute(PUTS); o = h.cozy("vault", "unlock", "--passphrase-file", W/"sealed.pass", cwd=proj); print("unlock", o.returncode); told = missed(); g.shot(f"{kind}-26-says"); check("unlocked, the page says that the file is to be added again", told == 1, told); g.ready(); g.wait(3000)
    def asks_first():
        """Words typed behind a waiting render: the browser asks before they're lost, and nothing of them is in its storage in an encrypted project."""
        make(mill="a mill"); hold(); dropped(fresh("drop1k.png", "af")); render("mill"); types("mill", " in thick fog"); g.wait(1500); check("words typed behind a waiting render wait with it", "fog" not in said("mill"), said("mill")); kept = g.js("async () => JSON.stringify([{ ...localStorage }, { ...sessionStorage }, await caches.keys(), (await indexedDB.databases()).map((d) => d.name)])"); check("the browser's storage has them only in a plain project", ("fog" in kept) == (kind == "plain"), kept[:300]); ASKED.clear(); g.p.reload(); g.ready(); g.wait(2500); check("reloaded, the browser asks first", ASKED == ["beforeunload"], ASKED); check("and the words are there: the page sent them as it went", soon(lambda: "fog" in said("mill")), said("mill")); check("and nothing was rendered", (asset("mill") or {}).get("versions") == 0 and not (asset("mill") or {}).get("takes"), {k: (asset("mill") or {}).get(k) for k in ("versions", "takes", "making")}); g.shot(f"{kind}-22-reloaded")
    def how_long():
        """How long a render waits, from its press to its way to Calcifer: with nothing on its way, and right after a file was dropped."""
        tag = os.environ.get("PAGE", "x") + os.environ.get("AGAIN", ""); film = W/"media"/"gb.mp4"
        if not film.exists(): subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "3", "-i", str(d/"long.mp4"), "-t", "22", "-c", "copy", str(film)], check=True)
        g.js("() => { const was = HTMLCanvasElement.prototype.toDataURL; HTMLCanvasElement.prototype.toDataURL = function (...a) { window.__still = Date.now(); return was.apply(this, a) } }")
        make(**{f"{tag}_{x}": f"a {x}" for x in ("lane", "lake", "lamp", "lark")}); print("files", {p: round((d/p).stat().st_size / 1e6, 1) for p in ("drop4k.png", "long.mp4", "gb.mp4")})
        for name, f in (("lane", None), ("lake", "drop4k.png"), ("lamp", "long.mp4"), ("lark", "gb.mp4")):
            name = f"{tag}_{name}"; at = found(name); g.wait(1500); spot = g.spot(); n = len(g.reqs)
            if f: file = fresh(f, tag); t0 = time.time() * 1000; g.drop(spot, file); named()
            else: t0 = time.time() * 1000
            g.p.mouse.dblclick(at["x"], at["y"]); b = g.p.locator("button[aria-label=Render]").first; b.wait_for(timeout=20000); b.click(); t = time.time() * 1000; g.wait(1200); g.shot(f"{kind}-23-{name}-open"); esc(); g.shot(f"{kind}-23-{name}-canvas"); soon(lambda: rendered(n), 240000); r = next((r for r in g.reqs[n:] if r["m"] == "POST" and r["u"].split("?")[0].endswith("/runs")), None); done = next((r for r in g.reqs[n:] if r["m"] == "POST" and r["u"].split("?")[0].endswith("/imports")), None)
            still = g.js("() => window.__still"); print("PICTURE", tag, f, still and round(still - t0), "ms after the drop")
            print("WAITED", tag, kind, f or "nothing", "pressed", round(t - t0), "ms after the drop; sent", r and round(r["at"] - t), "ms after the press; the file was there", done and round(done["at"] + done.get("ms", 0) - t0), "ms after the drop; its bytes went", [(round(x[0]["at"] - t0), round(x[-1]["at"] + x[-1].get("ms", 0) - t0), len(x)) for x in [[r for r in g.reqs[n:] if r["m"] == "PUT" and "project-files" in r["u"]]] if x], flush=True); g.wait(2500); cancel(name); g.wait(2500)
            if f: (W/f"{kind}-{tag}-{f}").unlink()
    def reloaded_mention():
        make(boat="a blue boat"); before = ns(); hold(); g.drop(found("boat"), fresh("drop1k.png", "z")); g.wait(900); types("boat", " at noon"); g.p.reload(); g.ready(); g.wait(2500); check("reloaded meanwhile, the card has its words and doesn't name the file that never came", said("boat").strip() == "a blue boat at noon", said("boat")); check("and there's no card for it", sorted(ns()) == sorted(before), set(ns()) ^ set(before)); g.shot(f"{kind}-15-reloaded-mention")
    def left_draft():
        """A draft that names a file still on its way, left for a new one; then the same with a reload in the middle."""
        make(barn="a red barn", shed="a grey shed")
        def kept(name): return [(t["active"], json.dumps(t["fields"])) for t in ((asset(name) or {}).get("drafts") or {}).get("takes", [])]
        for name, tag in (("barn", "v"), ("shed", "w")):
            words = said(name); hold(); g.drop(found(name), fresh("drop1k.png", tag)); g.wait(900); dbl(name); g.p.locator("[data-new-take-btn]").first.click(); g.wait(700); g.p.keyboard.press("Control+a"); g.p.keyboard.type("another one"); g.wait(1500); g.shot(f"{kind}-5-draft-{name}")
            check("a draft left while its file is going is kept, without the file's name", soon(lambda: any(not active and words in f for active, f in kept(name))) and not any("drop1k" in f for _, f in kept(name)), kept(name)); print("page", g.js("() => [...document.querySelectorAll('[data-take-draft]')].map((b) => b.title)"))
            if name == "barn": let_go(); check("and with it once it's there", soon(lambda: any(not active and words in f and f"-{tag}-drop1k" in f for active, f in kept(name))), kept(name)); g.wait(1500)
            else: g.p.reload(); g.ready(); g.wait(3000); check("after a reload meanwhile it has its words, and nothing names the file that never came", any(words in f for _, f in kept(name)) and "drop1k" not in json.dumps(asset(name)), kept(name), said(name)); check("the open one too", said(name).strip() == "another one", said(name))
            g.shot(f"{kind}-5-draft-{name}-after"); print("page", g.js("() => [...document.querySelectorAll('[data-take-draft]')].map((b) => b.title)")); esc()
    def undone():
        hold(); before = ns(); n = len(g.reqs); g.drop(g.spot(), fresh("drop12mp.jpg", "h")); g.wait(800); g.p.keyboard.press("Enter"); g.wait(500); g.p.keyboard.press("Control+z"); g.wait(1200); check("Undo takes a file back that's still going", sorted(ns()) == sorted(before), set(ns()) ^ set(before)); let_go(); g.wait(2500); check("nothing of it was saved, and nothing else undone", not any("imports" in w[1] or "undo" in w[1] for w in writes(n)), writes(n))
        hold(); g.drop(found("old"), fresh("drop1k.png", "h")); g.wait(900); g.p.keyboard.press("Control+z"); g.wait(1200); dbl("old"); check("and a take that's still going", g.js("() => document.querySelectorAll('.take[data-take]').length") <= 1); esc(); let_go(); g.wait(2500); check("whose card is as it was", asset("old")["versions"] == 1, asset("old")["versions"])
    def refused():
        before = ns(); full(); g.drop(found("draft_1"), fresh("drop1k.png", "i")); g.wait(2500); g.shot(f"{kind}-6-failed"); check("a file that can't be saved leaves no card", sorted(ns()) == sorted(before), set(ns()) ^ set(before)); check("and says so", "ran out of disk space" in text(), [l for l in text().splitlines() if "disk" in l][:3]); let_go(); g.wait(1500); f = json.dumps(asset("draft_1")["fields"]); check("the card it was dropped on keeps its words, without the file", "at dusk" in f and "drop1k" not in f, f[:300])
        full(); g.drop(found("old"), fresh("drop1k.png", "i2")); g.wait(2500); g.shot(f"{kind}-6-take-failed"); check("a take that can't be saved goes", asset("old")["versions"] == 1 and "ran out of disk space" in text())
    def reloaded():
        hold(); before = ns(); g.drop(g.spot(), fresh("drop4k.jpg", "j")); g.wait(800); g.p.keyboard.press("Enter"); g.wait(300); at = g.at("draft_1"); g.p.mouse.click(at["x"], at["y"]); g.p.keyboard.press("Delete"); g.wait(1500); g.p.reload(); g.ready(); g.wait(2500); check("a reload meanwhile leaves no card without its file, and keeps what was done since", sorted(ns()) == sorted(x for x in before if x != "draft_1"), set(ns()) ^ set(before)); g.shot(f"{kind}-7-reloaded")
    def traces(marks):
        """The files on this computer's disk that hold any of these bytes in the clear, the person's own aside."""
        roots = [W, Path.home(), Path("/tmp"), Path("/dev/shm"), Path("/var/tmp")]; seen = set(); found = set()
        for root in roots:
            for at, dirs, files in os.walk(root, onerror=lambda e: None):
                dirs[:] = [x for x in dirs if not os.path.ismount(os.path.join(at, x)) and os.path.join(at, x) not in (str(d), str(W/"venv"))]
                for f in files:
                    path = os.path.join(at, f)
                    if path in seen or not os.path.isfile(path) or os.path.islink(path) or (at == str(W) and re.search(r"-(long|big\w*)\.mp4$", f)): continue
                    seen.add(path)
                    try:
                        with open(path, "rb") as h_:
                            if os.fstat(h_.fileno()).st_size < 64: continue
                            with mmap.mmap(h_.fileno(), 0, access=mmap.ACCESS_READ) as m:
                                if any(m.find(x) >= 0 for x in marks): found.add(path)
                    except (OSError, ValueError): pass
        return found, len(seen)
    def names_often():
        """A card opened, closed and renamed, over and over on a busy computer: is its name field there, and does it take the keys?"""
        burn = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4)]; late = []; lost = 0
        g.js("() => { window.__up = 0; window.__took = null; addEventListener('mouseup', () => { window.__up = performance.now() }, true); addEventListener('focusin', (e) => { if (e.target.matches?.('input.nm-field')) window.__took ??= performance.now() - window.__up }, true) }")
        try:
            for i in range(25):
                dbl("old"); esc(); at = g.at("old", "title"); g.js("() => { window.__took = null }"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2000); took = g.js("() => window.__took"); has = g.js("() => [!!document.querySelector('input.nm-field'), !!document.activeElement?.matches('input.nm-field'), document.activeElement?.className, !!document.querySelector('input.nm-field')?.closest('[inert]')]"); late.append(took and round(took))
                if has != [True, True, has[2], False]: lost += 1; print("no field", i, took, has); g.shot(f"{kind}-names-{i}")
                g.p.keyboard.press("Escape"); g.wait(300)
        finally: [x.kill() for x in burn]
        print("NAMES", os.environ.get("PAGE"), "ms until the field has the keys", late, "not there", lost)
    def missed():
        """How many files the page says the project never got."""
        said = []; soon(lambda: said.extend(re.findall(r"(A|\d+) files? w\S+ saved", text())) or said, 20000); return {"A": 1}.get(said[0], int(said[0]) if said[0] != "A" else 1) if said else 0
    def restarted():
        """Calcifer killed while a video is going, and a picture dropped on a card waits."""
        source = (d/"long.mp4").read_bytes(); marks = [source[at:at + 48] for at in (200_000, 4_000_000, 20_000_000, 100_000_000)]; old, _ = traces(marks) if kind == "sealed" else (set(), 0)
        if kind == "sealed": print("before, in the clear", sorted(old)[:9]); make(cup={"kind": "image", "takes": [{"file": str(d/"set_2.png")}]}); g.wait(2500)
        takes = lambda: [(asset("cup") or {}).get(x) for x in ("last_number", "sha256", "fields")]
        was = takes() if kind == "sealed" else None
        n = len(g.reqs); puts = lambda: [r for r in g.reqs[n:] if r["m"] == "PUT" and "project-files" in r["u"]]; g.drop(g.spot(), fresh("long.mp4", "k")); named(); soon(lambda: len(puts()) >= 4, 60000)
        if kind == "sealed": hold(); g.drop(found("cup"), fresh("drop1k.png", "late")); g.wait(700)
        print("parts sent", len(puts())); check("the file is in the middle of its way", 4 <= len(puts()) < 60, len(puts())); subprocess.run(["pkill", "-9", "-f", str(W/"cozy")]); g.wait(1500); print("opened", h.cozy("open", "--port", "18818", "--json", cwd=proj if kind == "plain" else None).stdout[-200:])
        if kind == "sealed":
            g.wait(3000); g.shot(f"{kind}-8-locked-by-the-restart"); say("page says", text()[:300].replace("\n", " | ")); now, n = traces(marks); check("locked by the restart, nothing of the file is on the disk in the clear", not now - old, n, sorted(now - old)[:9])
            check("the page says the project is locked", soon(lambda: "This project is locked" in text(), 60000), text()[:300], subprocess.run(["pgrep", "-af", "cozy"], capture_output=True, text=True).stdout[-600:]); g.shot(f"{kind}-8-page-locked"); check("and has given back every address of a file", not g.js("() => [...window.__urls]"), g.js("() => [...window.__urls]")[:3]); let_go()
            o = h.cozy("vault", "unlock", "--passphrase-file", W/"sealed.pass", cwd=proj); print("unlock", o.returncode, (o.stdout + o.stderr)[-200:]); told = missed(); g.shot(f"{kind}-8-unlocked-says"); g.ready(); left = [(p.name, p.stat().st_size) for v in [json.loads(h.cozy("vault", "status", "--json", cwd=proj).stdout or "{}").get("view")] if v for p in Path(v).rglob("*") if p.is_file() and ("partial" in p.name or p.stat().st_size > 5_000_000)][:12]; print("kept of a cut upload, encrypted", left)
        soon(lambda: any("k-long" in x["name"] and x.get("sha256") for x in server().get("assets", [])), 300000 if kind == "plain" else 15000); g.wait(3000); g.shot(f"{kind}-8-restarted"); say("page says", text()[:300].replace("\n", " | ")); lands = [x for x in ns() if "long" in x]; a = server().get("assets", []); there = [x["name"] for x in a if "k-long" in x["name"]]; print("the file is there", there); check("Calcifer killed and started again meanwhile: the file gets there; a project that locked has it whole or not at all", (there or kind == "sealed") and [x for x in lands if "k-long" in x] == there, lands, there)
        if kind == "sealed":
            landed = len(there) + takes()[0] - was[0]; check("unlocked, the page says how many files are to be added again", told == 2 - landed, told, there, takes()); check("a card that was to get one is as it was", takes()[1:] == was[1:] and "page:" not in json.dumps(card("cup")), was, takes()); dbl("cup"); g.wait(1500); g.shot(f"{kind}-8-card-unlocked"); check("and shows its own picture, done", g.js("() => { const i = [...document.querySelectorAll('.focus-viewport .buffered-image img')]; return i.length > 0 && i.every((x) => x.complete && x.naturalWidth > 0) && !document.querySelector('.focus-viewport [class*=spin]') }"), text(".focus-viewport")[:200], g.js("() => [...document.querySelectorAll('.focus-viewport .buffered-image *')].map((x) => x.outerHTML.slice(0, 160))")); esc()
            g.drop(g.spot(), fresh("long.mp4", "k")); named(); check("dropped again, it's saved", soon(lambda: any("k-long" in x["name"] and x.get("sha256") for x in server().get("assets", [])), 120000)); g.wait(2000)
    def pasted():
        g.ctx.grant_permissions(["clipboard-read", "clipboard-write"]); before = ns(); urls = set(g.js("() => [...window.__urls]")); g.js("async (b) => { const bytes = Uint8Array.from(atob(b), (c) => c.charCodeAt(0)); await navigator.clipboard.write([new ClipboardItem({ 'image/png': new Blob([bytes], { type: 'image/png' }) })]) }", base64.b64encode((d/"drop1k.png").read_bytes()).decode()); g.p.mouse.click(*g.spot().values()); g.p.keyboard.press("Control+v"); seen = []
        for _ in range(50): seen.append(json.dumps([(c["rendered"] or {}).get("media") for c in map(card, set(ns()) - set(before)) if c])); g.wait(80)
        print("drawn", list(dict.fromkeys(seen))); new = set(ns()) - set(before); check("a pasted picture is a card", len(new) == 1, new); g.shot(f"{kind}-9-pasted"); name = next(iter(new)); check("saved, the page keeps no copy of it", soon(lambda: (asset(name) or {}).get("sha256")) and not set(g.js("() => [...window.__urls]")) - urls); dbl(name); big = g.js("() => Math.max(0, ...[...document.querySelectorAll('.focus-viewport .buffered-image img, .focus-viewport .buffered-image canvas')].map((i) => i.naturalWidth || i.width))"); check("and it's drawn from its own file", big >= 1000, big); g.shot(f"{kind}-9-pasted-open"); esc(); g.p.keyboard.press("Control+z"); g.wait(2500); check("and Undo takes it away", sorted(ns()) == sorted(before), set(ns()) ^ set(before))
    def remembered():
        dbl("vid"); g.wait(2500); before = ns(); print("video", g.js("() => [...document.querySelectorAll('.focus-viewport video')].map((v) => [v.readyState, v.seeking, v.videoWidth, v.currentTime, v.networkState, v.paused])")); g.p.locator("button[aria-label=Play]").first.click(); g.wait(700); g.p.locator("button[aria-label=Pause]").first.click(); g.wait(600); print("video", g.js("() => [...document.querySelectorAll('.focus-viewport video')].map((v) => [v.readyState, v.seeking, v.videoWidth, v.currentTime, v.networkState, v.paused])")); g.p.keyboard.press("b"); soon(lambda: "Remembered" in text(), 60000); new = set(ns()) - set(before); g.shot(f"{kind}-9-remembered"); check("a remembered view is a card, and says so", len(new) == 1 and "Remembered" in text(), new)
    def on_timeline():
        g.p.mouse.click(*g.spot().values()); before = ns(); g.p.get_by_text("Video Timeline", exact=True).first.click(); g.wait(2500); g.shot(f"{kind}-9-edit"); new = set(ns()) - set(before)
        if not new: return check("an Edit card was made", False, text()[:300])
        name = new.pop(); dbl(name) if not g.js("() => !!document.querySelector('.focus-viewport')") else None; box = g.p.locator(".timeline, .tl, [class*=tl-track]").first.bounding_box(); print("timeline", box); hold(); g.drop(dict(x=box["x"] + box["width"] / 2, y=box["y"] + box["height"] / 2), fresh("clip_3.mp4", "l"), fresh("clip_4.mp4", "l")); g.wait(3500); g.shot(f"{kind}-9-timeline"); check("they're on it before they're stored", g.js("() => document.querySelectorAll('.tl-clip:not(.offline) .tl-tile img').length") >= 2); g.p.locator("button[aria-label=Play]").first.click(); g.wait(1500); print("plays", g.js("() => [...document.querySelectorAll('.tl-video video')].map((v) => [v.currentTime, v.src.slice(0, 5), v.videoWidth])")); g.shot(f"{kind}-9-timeline-plays"); g.p.locator("button[aria-label=Pause]").first.click(); t0 = time.time(); n = len(g.reqs); let_go(); clips = []; look = "() => [document.querySelectorAll('.tl-clip').length, [...document.querySelectorAll('.tl-clip')].map((c) => c.title.slice(0, 60)).join(), document.querySelector('.focus-viewport')?.innerText.slice(0, 60).replaceAll('\\n', ' '), window.__i().idleNow()]"; soon(lambda: clips.append((round(time.time() - t0, 1), g.js(look))) or "clip_4" in json.dumps(asset(name)), 120000); [(clips.append((round(time.time() - t0, 1), g.js(look))), g.wait(100)) for _ in range(40)]; print("clips", [c for i, c in enumerate(clips) if not i or c[1] != clips[i - 1][1]]); print("sent", [(round(r["at"] / 1000 - t0, 1), r["m"], r["u"].split("?")[0][-40:], r["body"][:200]) for r in g.reqs[n:] if r["m"] not in ("GET", "HEAD") and "project-files" not in r["u"]]); check("and stay on it as they're stored", min(c[1][0] for c in clips) >= 2); check("each as long as it is", all(c[1][1].count("00:00:05:00") == 2 for c in clips), {c[1][1] for c in clips}); g.shot(f"{kind}-9-timeline-saved"); t = json.dumps(asset(name).get("timeline")); check("two videos dropped on a timeline are its clips, in order", t.count('"clip": ') == 2 and "missing" not in t and t.index("clip_3") < t.index("clip_4"), t[:400])
        def joins(n): return [r for r in g.reqs[n:] if r["m"] == "POST" and r["u"].split("?")[0].endswith("/runs")]
        g.wait(3000); check("one drop is joined once", len(joins(n)) == 1, len(joins(n)))
        hold(); n = len(g.reqs); g.drop(dict(x=box["x"] + box["width"] * 0.9, y=box["y"] + box["height"] / 2), fresh("clip_3.mp4", "l2")); g.wait(2500); esc(); check("closed with a clip on its way, nothing's joined without it", not joins(n)); let_go(); check("it's joined once the clip is there", soon(lambda: joins(n) and "l2-clip_3" in json.dumps(asset(name).get("timeline")), 60000)); g.wait(4000); check("once", len(joins(n)) == 1, len(joins(n))); g.shot(f"{kind}-9-timeline-left")
    def first_file():
        """A file dropped where there's no project yet."""
        g.p.locator("button.ptab.add").first.click(); g.wait(1500); g.p.get_by_role("button", name="Cancel", exact=True).first.click(); g.wait(1500); g.shot(f"{kind}-11-no-project"); print("page", g.p.url.split("/", 3)[-1]); g.drop(dict(x=800, y=450), fresh("drop1k2.png", "n")); g.wait(1500); g.shot(f"{kind}-11-first-file"); print("page", g.p.url.split("/", 3)[-1], text()[:600].replace("\n", " | ")); check("its card is there before the project is", len(ns()) == 1, ns())
        for field in ("Passphrase", "Confirm passphrase"): g.p.get_by_label(field, exact=True).fill("scratch-passphrase-2")
        g.p.get_by_role("button", name="Create project").click(); g.p.get_by_text("I saved this somewhere").first.wait_for(timeout=30000); g.p.get_by_text("I saved this somewhere").first.click(); g.p.get_by_role("button", name="Done", exact=True).click(); g.wait(6000); g.shot(f"{kind}-11-first-file-made"); check("the project made, the file is its first card", len(ns()) == 1 and "drop1k2" in ns()[0], ns(), g.p.url.split("/", 3)[-1]); g.p.locator("input.nm-field").first.click(); g.p.keyboard.press("Enter"); check("named, Calcifer has it", soon(lambda: any(x.get("sha256") for x in server().get("assets", []))), [x["name"] for x in server().get("assets", [])]); g.shot(f"{kind}-11-first-file-named")
    def locked():
        """Locked with a file on its way: nothing of it is left in the page, and nothing was ever written by the browser."""
        hold(); g.drop(g.spot(), fresh("drop4k.png", "m")); named(); g.wait(900); urls = g.js("() => [...window.__urls]"); check("the page draws dropped files from their own addresses", len(urls) >= 1, len(urls)); kept = "async () => ({ local: Object.entries({ ...localStorage }).filter(([k, v]) => /page:|blob:|data:/.test(k + v)), session: Object.entries({ ...sessionStorage }).filter(([k, v]) => /drop|page:|blob:/.test(k + v)), caches: await caches.keys(), idb: (await indexedDB.databases()).map((d) => d.name) })"
        k = g.js(kept); check("the browser's own stores hold nothing of them", not any(k.values()), k); blobs = [(p.name, p.stat().st_size) for p in profile.rglob("*") if "blob_storage" in str(p) and p.is_file()]; check("nor do its files on the disk", not blobs, blobs[:5])
        if kind == "plain": let_go(); return
        make(lamp="a lamp"); g.drop(found("lamp"), fresh("drop1k.png", "lock")); g.wait(900); render("lamp"); types("lamp", " by the window"); check("words typed after a render that waits for its file wait with it", said("lamp") == "a lamp", said("lamp"))
        o = h.cozy("lock", cwd=proj); say("lock", o.returncode, (o.stdout + o.stderr)[-300:]); g.wait(3000); g.shot(f"{kind}-10-locked"); left = g.js("() => [...window.__urls]"); check("locked, every address is given back", not left, left[:3]); n = len(g.bad); gone = g.js("async (urls) => Promise.all(urls.map((u) => new Promise((done) => { const i = new Image(); i.onload = () => done('drawn'); i.onerror = () => done('gone'); i.src = u })))", urls); g.wait(300); del g.bad[n:]; check("and draws nothing any more", all(x == "gone" for x in gone), gone); check("the page names none of it", "drop4k" not in text() and "hero" not in text(), text()[:300]); let_go()
        o = h.cozy("vault", "unlock", "--passphrase-file", W/"sealed.pass", cwd=proj); print("unlock", o.returncode); told = missed(); g.shot(f"{kind}-10-says"); check("unlocked, the page says that two files are to be added again", told == 2, told); g.ready(); g.wait(3000); check("unlocked, the card has the words typed before the lock, and names no file that never came", said("lamp").strip() == "a lamp by the window", said("lamp")); check("which has no card", not any("drop4k" in x and "-m-" in x or "-lock-" in x for x in ns()), ns()); g.shot(f"{kind}-10-unlocked")
    start()
    for f in (*((opened_after, how_long, names_often) if os.environ.get("ONLY") else ()), on_canvas, renamed_later, escaped, renamed_going, renamed_meanwhile, onto_card, onto_open, cropped, onto_open_prompt, while_going, words_first, render_refused, other_name, canceled, in_text, renamed_after, two_of_a_name, asked_chat, chat_works, asks_first, unnamed, reloaded_mention, left_draft, undone, refused, reloaded, pasted, remembered, on_timeline, restarted, early, onto_prompt, locked, first_file):
        if not os.environ.get("ONLY") or f.__name__ in os.environ["ONLY"].split("+"): part(f)
    bad = [(r["u"][:90], r["status"]) for r in g.reqs if r.get("status", 0) >= 500]; print("5xx", bad); print("4xx", [(r["m"], r["u"][:110], r["status"]) for r in g.reqs if 400 <= r.get("status", 0) < 500]); print("console", g.bad); print("FAILS", kind, len(FAILS), FAILS, flush=True); g.close()
sys.exit(bool(FAILS))
