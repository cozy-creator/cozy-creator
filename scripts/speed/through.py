# cl-1602: does an old picture of the canvas stay behind the box open in Focus? 24 rounds of open, Render, Escape; each look against the median of all.
from lib import *
h = Home(); tag = os.environ["PAGE"]; proj = W/"projects/plainp"; looks = {"open": [], "asked": []}
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500)
    def look(at): im = Image.open(io.BytesIO(g.p.screenshot())).convert("L"); looks[at].append((np.asarray(im.resize((im.width // 2, im.height // 2), Image.BILINEAR), np.int16), im))
    for n in range(24):
        at = g.at("draft_1"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(1800); look("open")
        g.p.locator(".focus-viewport button", has_text="Models").first.click(); g.wait(900); look("asked"); g.p.keyboard.press("Escape"); g.wait(400)
        for _ in range(5):
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
            g.p.keyboard.press("Escape"); g.wait(900)
    for at, all_ in looks.items():
        mid = np.median(np.stack([a for a, _ in all_]), 0); far = [round(float((np.abs(a - mid) > 24).mean() * 100), 1) for a, _ in all_]; print("THROUGH", tag, at, sum(f > 1 for f in far), "of", len(far), "rounds differ:", far, flush=True)
        for k in (0, int(np.argmax(far))): buf = io.BytesIO(); all_[k][1].resize((900, 563)).save(buf, "JPEG", quality=70); print("IMG", f"{tag}-through-{at}-{k}", base64.b64encode(buf.getvalue()).decode(), flush=True)
    g.close()
