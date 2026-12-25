from lib import *
import lib
h = Home(); proj = W/"projects/drops"
SEEN = "(v) => { Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => v }); Object.defineProperty(document, 'hidden', { configurable: true, get: () => v === 'hidden' }); if (v === 'visible') window.__m.inputs.push(['seen', performance.timeOrigin + performance.now()]); document.dispatchEvent(new Event('visibilitychange')) }"
WATCH = "() => { const at = performance.now(), out = window.__w = []; let last = ''; const look = () => { const now = document.getAnimations().map((a) => (a.effect?.target?.className?.toString?.() || a.effect?.target?.tagName || '?').slice(0, 40) + ':' + (a.animationName ?? a.transitionProperty ?? 'js')).sort().join(' | '); if (now !== last) { last = now; out.push([Math.round(performance.now() - at), now]) } if (performance.now() - at < 1500) requestAnimationFrame(look) }; look() }"
with sync_playwright() as pw:
    g = Page(pw, h); told = []; g.cdp.on("Network.dataReceived", lambda e: told.append((time.time() * 1000, e["dataLength"])) if "events" in (g.live.get(e["requestId"], {}).get("u") or "") else None)
    def act(name, go, kind, after=1800):
        g.wait(600); last = g.frames[-1]; g.js("() => { window.__m.inputs.length = 0 }"); told.clear(); n = len(g.frames); r = len(g.reqs); g.js(WATCH); go(); g.wait(after)
        t = [i for i in g.js("() => window.__m.inputs") if i[0] == kind][-1][1]; frames = g.frames[n:]; print("ACT", name, "screen", lib.pixels(last, frames, t, None), lib.STEPS); print("  told", [(round(a - t), b) for a, b in told][:12]); print("  asked", [(round(q["at"] - t), round(q.get("ms", -1)), q["m"], q["u"][-40:]) for q in g.reqs[r:]][:12]); print("  moving", g.js("() => window.__w")[:14], flush=True)
        was = grey(last[1], None); k = 0
        for at, data in frames:
            now = grey(data, None)
            if (abs(now - was) > 8).mean() > 0.004 and k < 5: im = Image.open(io.BytesIO(base64.b64decode(data))); im.thumbnail((640, 640)); send(im, f"{name}-{k}-at-{round(at - t)}"); k += 1
            was = now
    g.open(proj); g.wait(3000); g.casting(); g.p.keyboard.press("f"); g.wait(2000)
    for i in range(3): g.js(SEEN, "hidden"); g.wait(1500); act(f"tab{i}", lambda: g.js(SEEN, "visible"), "seen")
    at = g.at("note"); g.p.mouse.click(at["x"], at["y"]); g.wait(400); g.p.keyboard.press("Delete"); g.wait(3000); g.p.reload(); g.ready(); g.wait(6000); g.casting(); g.wait(1500)
    for i in range(2):
        act(f"undo{i}", lambda: g.p.locator("button[aria-label=Undo]").first.click(), "click"); act(f"redo{i}", lambda: g.p.locator("button[aria-label=Redo]").first.click(), "click")
    g.close()
