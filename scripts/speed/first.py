from lib import *
# How soon a video element has its first frame, by how it's asked for: as the page asks (pieces, auto), only what the first frame needs, and in one answer.
h = Home(); proj = W/"projects/drops"
with sync_playwright() as pw:
    g = Page(pw, h, cast=False)
    v = W/"clips"; v.mkdir(exist_ok=True)
    for i in range(4): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=24", "-t", "5", "-vf", f"hue=h={i*80},noise=alls=12:allf=t", "-c:v", "libx264", "-preset", "fast", "-b:v", "16M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(v/f"{i}.mp4")], check=True)
    h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"shots": {"kind": "video", "takes": [{"file": str(v/f"{i}.mp4")} for i in range(4)]}}))
    g.open(proj); g.wait(2500); g.warm(("shots",)); at = g.at("shots"); n = len(g.reqs); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(3000)
    for _ in range(3): g.p.keyboard.press("ArrowLeft"); g.wait(2000)
    urls = list(dict.fromkeys("/" + r["u"] for r in g.reqs[n:] if "pieces=true" in r["u"])); say(len(urls), "videos")
    for _ in range(4): g.p.keyboard.press("Escape"); g.wait(700)
    TRY = """([url, preload]) => new Promise((done) => {
      const v = document.createElement('video'), c = document.createElement('canvas'), x = c.getContext('2d', { willReadFrequently: true }); c.width = c.height = 8
      v.muted = true; v.preload = preload; v.style.cssText = 'position:fixed;left:300px;top:200px;width:800px;z-index:9999'
      const t = performance.now(), out = {}, now = () => Math.round(performance.now() - t)
      v.onloadedmetadata = () => { out.meta = now() }; v.onloadeddata = () => { out.data = now() }
      v.requestVideoFrameCallback(() => { out.shown = now() })
      const look = () => { x.drawImage(v, 0, 0, 8, 8); if (out.pixels === undefined && x.getImageData(0, 0, 8, 8).data.some((b, i) => i % 4 !== 3 && b)) out.pixels = now(); if (now() < 2500) requestAnimationFrame(look); else play() }
      const play = () => { const at = performance.now(); v.play(); const go = () => { if (v.currentTime > 0.02) { out.plays = Math.round(performance.now() - at); v.removeAttribute('src'); v.load(); v.remove(); done(out) } else requestAnimationFrame(go) }; go() }
      document.body.append(v); v.src = url; look() })"""
    for name, preload in (("as now: auto", "auto"), ("metadata", "metadata"), ("as now: auto", "auto"), ("metadata", "metadata")):
        for u in urls: n = len(g.reqs); g.js("([a, b]) => { window.__r = undefined; setTimeout(() => {}, 0) }", [0, 0]); got = g.js(TRY, [u, preload]); rs = g.reqs[n:]; print("FIRST", name, got, "requests", len(rs), "kB", round(sum(r.get("bytes", 0) for r in rs) / 1000), flush=True)
    shot = g.p.evaluate("(url) => { const v = document.createElement('video'); v.id = 'still'; v.muted = true; v.preload = 'metadata'; v.style.cssText = 'position:fixed;left:300px;top:200px;width:800px;z-index:9999'; document.body.append(v); v.src = url }", urls[0]); g.wait(1500); g.shot("metadata-only")
    g.close()
