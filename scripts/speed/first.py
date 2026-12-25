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
    TRY = "([url, preload]) => new Promise((done) => { const v = document.createElement('video'); v.muted = true; v.preload = preload; v.style.cssText = 'position:fixed;left:300px;top:200px;width:800px'; const t = performance.now(); let meta; v.onloadedmetadata = () => { meta = performance.now() - t }; v.onloadeddata = () => { const at = performance.now() - t; v.requestVideoFrameCallback?.(() => {}); setTimeout(() => { v.removeAttribute('src'); v.load(); v.remove(); done([Math.round(meta), Math.round(at)]) }, 1200) }; v.onerror = () => done(['error', v.error?.message]); document.body.append(v); v.src = url })"
    for name, change, preload in (("as now: pieces, auto", lambda u: u, "auto"), ("pieces, metadata only", lambda u: u, "metadata"), ("one answer, auto", lambda u: u.replace("pieces=true", "x=1"), "auto"), ("one answer, metadata only", lambda u: u.replace("pieces=true", "x=1"), "metadata")):
        for u in urls: n = len(g.reqs); got = g.js(TRY, [change(u), preload]); rs = g.reqs[n:]; print("FIRST", name, "metadata/frame ms", got, "requests", len(rs), "kB", round(sum(r.get("bytes", 0) for r in rs) / 1000), flush=True)
    g.close()
