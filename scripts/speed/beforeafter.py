# The page's own times for a dropped file, by real mouse: PAGE is which page, HOLD=1 a busy Calcifer.
from lib import *
h = Home(); tag = os.environ["PAGE"] + ("h" if HOLD else "") + os.environ.get("AGAIN", ""); proj = W/"projects"/f"d-{tag}"; d = W/"media"; names = "window.__i().names()"
def fresh(f, n=""): out = W/f"{tag}{n}-{f}"; out.write_bytes((d/f).read_bytes() + (tag + n).encode()); return out
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500)
    for _ in range(3): g.p.locator("button[aria-label='Zoom out']").first.click(); g.wait(500)
    around = lambda at, r=170: (max(0, at["x"] - r), max(0, at["y"] - r), min(1600, at["x"] + r), min(1000, at["y"] + r))
    long = 9000 if HOLD else 5000
    # When the page drew it, as the page says; the screen's own frames (first, last pixels) are a software renderer's here, some 400 ms each.
    m = "(c) => JSON.stringify([c?.rendered?.media.sha, c?.rendered?.media.key, c?.rendered?.media.local])"; one_card = "(n) => window.__i().cards().find((c) => c.name === n)"
    def drawn(card): was = g.js(f"(n) => ({m})(({one_card})(n))", card); return f"(() => {{ const c = ({one_card})({json.dumps(card)}); return Boolean(c?.rendered?.media.ready) && ({m})(c) !== {json.dumps(was)} }})()"
    def new(many=1): was = g.js(f"() => {names}"); return f"window.__i().cards().filter((c) => !{json.dumps(was)}.includes(c.name) && c.rendered?.media.ready).length >= {many}"
    def said(card): was = g.js(f"(n) => ({one_card})(n).rendered.words", card); return f"(({one_card})({json.dumps(card)}))?.rendered?.words !== {json.dumps(was)}"
    def part(f):
        try: f()
        except Exception as e: say("!!", f.__name__, type(e).__name__, str(e)[:400]); g.shot(f"{tag}-broke-{f.__name__}"); g.p.keyboard.press("Escape"); g.wait(900)
    def takes():
        for f, card in (("drop1k.png", "pic"), ("drop4k.jpg", "pic2"), ("clip_9.mp4", "vid")):
            at = g.at(card); g.do(f"{tag}: {f} dropped on a card, its next take", lambda: g.drop(at, fresh(f)), drawn(card), kind="drop", after=long, roi=around(at, 60), quiet=True); g.shot(f"{tag}-take-{f}")
    def reference(): at = g.at("draft_0"); g.do(f"{tag}: a picture dropped on a card with a prompt", lambda: g.drop(at, fresh("drop1k2.png")), said("draft_0"), kind="drop", after=long, roi=around(at, 60), quiet=True); g.shot(f"{tag}-reference")
    def movie():
        at = g.spot(); g.do(f"{tag}: a video dropped on the canvas", lambda: (g.drop(at, fresh("clip_8.mp4")), g.p.keyboard.press("Enter")), new(), kind="drop", after=long, roi=around(at), quiet=True); g.shot(f"{tag}-video")
    def eight():
        at = g.spot(); g.do(f"{tag}: 8 pictures at 4K dropped together", lambda: g.drop(at, *[fresh(f"big_{i}.png") for i in range(8)]), new(8), kind="drop", after=long + 3000, quiet=True); g.shot(f"{tag}-eight"); g.p.keyboard.press("f"); g.wait(2000)
    def one():
        for f in ("drop4k.png", "drop12mp.jpg"):
            at = g.spot(); g.do(f"{tag}: {f} dropped on the canvas", lambda: g.drop(at, fresh(f)), new(), kind="drop", after=3000, roi=around(at), quiet=True); g.p.keyboard.press("Enter"); g.wait(2500)
    def big():
        f = fresh("long.mp4"); say("big", round(f.stat().st_size / 1e6), "MB"); g.casting(False); at = g.spot(); g.drop(at or dict(x=1400, y=850), f); g.wait(900); g.p.keyboard.press("Enter"); g.wait(300); g.shot(f"{tag}-big")
        at = g.at("draft_1"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(1500); n = len(g.reqs); t = time.time() * 1000; g.p.locator("button[aria-label=Render]").first.click(); g.wait(1500); g.shot(f"{tag}-render"); g.wait(45000 if HOLD else 25000)
        for r in g.reqs[n:]:
            if r["m"] not in ("GET", "HEAD") and not r["u"].split("?")[0].endswith(("/vault", "/focus", "/held", "/estimate", "/read")) and "files/" not in r["u"]: print(f"BIG {tag}: {r['at']-t:7.0f} ms after Render was pressed, {r.get('ms', -1):6.0f} ms", r["m"], r["u"][:110], r.get("status"), flush=True)
    # ROUNDS: only the pictures, that many times each, as a single drop's time varies by some hundred ms on a runner.
    def rounds():
        for i in range(int(os.environ["ROUNDS"])):
            for f in ("drop12mp.jpg", "drop4k.png"):
                at = g.spot(); g.do(f"{tag}: {f} dropped on the canvas", lambda: g.drop(at, fresh(f, f"r{i}")), new(), kind="drop", after=3000, roi=around(at), quiet=True); g.p.keyboard.press("Enter"); g.wait(1500); g.p.keyboard.press("f"); g.wait(1500)
            at = g.at("pic"); g.do(f"{tag}: drop1k.png dropped on a card, its next take", lambda: g.drop(at, fresh("drop1k.png", f"r{i}")), drawn("pic"), kind="drop", after=3000, roi=around(at, 60), quiet=True)
    for f in ((rounds,) if os.environ.get("ROUNDS") else (takes, reference, movie, one, eight, big)): part(f)
    say("5xx:", [(r["u"], r["status"]) for r in g.reqs if r.get("status", 0) >= 500][:5]); g.close()
