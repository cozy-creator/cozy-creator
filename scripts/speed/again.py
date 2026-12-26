# Several files dropped on one card, by real mouse: whether each new take is the one its card shows, on the screen itself. A picture of each step.
from lib import *
h = Home(); tag = os.environ["PAGE"]; proj = W/"projects"/os.environ.get("PROJ", f"d-{tag}"); tag += os.environ.get("PROJ", ""); d = W/"media"; FAILS = []; steps = []
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", tag, what, *[str(m)[:700] for m in more], flush=True)
    if not ok: FAILS.append(what)
def fresh(f, n): out = W/f"{tag}-{n}-{f}"; out.write_bytes((d/f).read_bytes() + f"{tag}{n}".encode()); return out
with sync_playwright() as pw:
    g = Page(pw, h, cast=False); g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500)
    def seen(card):
        "What's on the screen in the card's picture."
        b = g.js("(n) => window.__i().card(n).body", card); im = Image.open(io.BytesIO(g.p.screenshot(type="png"))).convert("RGB")
        x, y = max(0, int(b["x"])), max(0, int(b["y"])); return im.crop((x, y, max(x + 2, int(b["x"] + b["width"])), max(y + 2, int(b["y"] + b["height"]))))
    def differs(a, b): b = b.resize(a.size); x, y = a.tobytes(), b.tobytes(); return sum(abs(p - q) for p, q in zip(x, y)) / len(x)
    def step(card, name, *files, gap=0, settle=5000, taken=True):
        was = seen(card); at = g.at(card)
        for f in files: g.drop(at, f); g.wait(gap) if gap else None
        g.wait(400); now = seen(card); g.wait(settle); then = seen(card); steps.append((f"{card}: {name}", was, now, then))
        read = g.js("(n) => window.__i().card(n).rendered?.media", card); say(name, "changed at once", round(differs(was, now), 1), "and once stored", round(differs(was, then), 1), read)
        if taken: check(f"{card}: {name}: the card shows it at once", differs(was, now) > 4); check(f"{card}: {name}: and once it's stored", differs(was, then) > 4)
        else: check(f"{card}: {name}: isn't taken, nothing changes", differs(was, then) < 1, g.js("() => document.body.innerText")[-400:])
        return then
    # A card dropped on may be pushed off the screen by what's placed beside it: all of them in view again.
    fit = lambda: (g.p.mouse.click(1200, 950), g.p.keyboard.press("f"), g.wait(1500))
    if not os.environ.get("LATE"):
        a = step("pic", "a picture", fresh("drop1k.png", "a")); b = step("pic", "another, once that was stored", fresh("drop1k2.png", "b")); c = step("pic", "a third", fresh("drop4k.jpg", "c"))
        e = step("pic", "two quickly after each other", fresh("drop1k.png", "d"), fresh("drop4k.png", "e"), gap=60)
        step("vid", "a video", fresh("clip_9.mp4", "f"), settle=9000); step("vid", "a video after that one", fresh("clip_8.mp4", "g"), settle=9000)
        step("old", "a picture", fresh("drop1k2.png", "h")); step("old", "a video after a picture", fresh("clip_9.mp4", "i"), settle=9000, taken=False); g.shot(f"{tag}-again-refused")
    g.shot(f"{tag}-again-canvas"); say("5xx", [r["u"] for r in g.reqs if r.get("status", 0) >= 500])
    # What Calcifer has, and what the card shows after a reload.
    before = {n: seen(n) for n in ("pic", "vid", "old")}; g.p.reload(); g.ready(); g.wait(4000); g.p.keyboard.press("f"); g.wait(2500)
    for n in before: now = seen(n); steps.append((f"{n}: reloaded", before[n], now, now)); say(n, "after a reload differs by", round(differs(before[n], now), 1))
    st = h.cozy("get", "pic", "--takes", "--json", cwd=proj); say("pic at Calcifer", st.returncode, (st.stdout or st.stderr)[:1500])
    # A card with a prompt: each is one more reference, on the card and in it once it's open.
    g.p.keyboard.press("f"); g.wait(1500)
    for i, f in enumerate(("drop1k.png", "drop1k2.png", "drop4k.jpg")):
        fit(); at = g.at("draft_0"); g.drop(at, fresh(f, f"p{i}")); g.wait(3500); fit(); g.shot(f"{tag}-again-prompt-{i+1}", 1300); full = g.js("(n) => Object.values(window.__i().card(n).rendered.labels).map((l) => l.fullText).join(' | ')", "draft_0"); check(f"draft_0: picture {i+1} is named", all(f"-p{k}-" in full for k in range(i + 1)), full)
    fit(); at = g.at("draft_0"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(3000); g.shot(f"{tag}-again-prompt-open", 1300); inside = g.js("() => document.body.innerText"); check("draft_0 open: all three are there", all(f"-p{k}-" in inside for k in range(3)), inside[:900]); g.p.locator("button:has-text('Back to canvas')").first.click(); g.wait(1500); g.p.keyboard.press("f"); g.wait(1500)
    # Two at once on the open card.
    at = g.at("pic"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2500); g.shot(f"{tag}-again-open"); middle = dict(x=700, y=500)
    for i, f in enumerate(("drop1k.png", "drop1k2.png")): g.drop(middle, fresh(f, f"o{i}")); g.wait(3500); g.shot(f"{tag}-again-open-{i+1}", 1300)
    sheet = Image.new("RGB", (3 * 330, len(steps) * 180), "white"); draw = ImageDraw.Draw(sheet)
    for i, (name, *ims) in enumerate(steps):
        draw.text((4, i * 180 + 2), name + "   (before / 0.4 s after / later)", fill="black")
        for k, im in enumerate(ims):
            im = im.copy(); im.thumbnail((320, 160)); sheet.paste(im, (k * 330, i * 180 + 16))
    send(sheet, f"{tag}-again-steps", 80); print("FAILS", tag, len(FAILS), FAILS, flush=True); g.close()
sys.exit(bool(FAILS))
