from lib import *
h = Home(); proj = W/"projects/drops"; d = W/"media"
with sync_playwright() as pw:
    g = Page(pw, h)
    def start(p): g.open(p); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500)
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def esc():
        for _ in range(6):
            g.p.keyboard.press("Escape"); g.wait(900)
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
        g.wait(700)
    def part(f):
        try: f()
        except Exception as e: say("!!", f.__name__, type(e).__name__, str(e)[:400]); g.shot(f"broke-{f.__name__}"); esc()
    # Clips as big as a render's: 1080p, 5 s, 24 fps, about 10 MB, made as Cozy makes them (its index first) and as a camera does (last).
    v = W/"clips"; v.mkdir(exist_ok=True)
    for i in range(6): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"mandelbrot=s=1920x1080:r=24:start_scale={0.6+i*0.3}", "-t", "5", "-vf", f"hue=h={i*60},noise=alls=3:allf=t", "-c:v", "libx264", "-preset", "fast", "-b:v", "16M", "-pix_fmt", "yuv420p", *(["-movflags", "+faststart"] if i < 5 else []), str(v/f"{i}.mp4")], check=True)
    say("clips", [round(f.stat().st_size / 1e6, 1) for f in sorted(v.iterdir())])
    h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"shots": {"kind": "video", "takes": [{"file": str(v/f"{i}.mp4")} for i in range(6)]}, "lands": {"kind": "image", "takes": [{"file": str(d/"one_21.png")}]}}))
    start(proj); g.warm(("shots",)); V = "document.querySelector('.focus-viewport video')"
    def ghosts(): dbl("pic"); g.wait(4000); g.shot("open-after-4s"); esc()
    def videos():
        g.do("a video card opened (1080p, 10 MB a take)", lambda: dbl("shots"), f"{V}?.readyState >= 2", kind="dblclick", after=4000, quiet=True); n = len(g.reqs)
        def go(name, key):
            was = g.js(f"() => {V}?.currentSrc"); n = len(g.reqs); g.do(name, lambda: g.p.keyboard.press(key), f"{V} && {V}.currentSrc !== '{was}' && {V}.readyState >= 2", kind="keydown", after=3000, quiet=True, ms=6000, roi=(60, 130, 1270, 870)); print("    pieces", [(round(r["at"] - g.reqs[n]["at"]), round(r.get("bytes", 0) / 1000)) for r in g.reqs[n:] if "/files/" in r["u"]][:14])
        for i in range(3): go(f"video: a take back {i+1}", "ArrowLeft")
        for i in range(4): go(f"video: a take forth {i+1}", "ArrowRight")
        for i in range(2): go(f"video: back to one just seen {i+1}", "ArrowLeft")
        g.do("play pressed", lambda: g.p.locator("button[aria-label=Play]").first.click(), f"{V}?.currentTime > 0.02", kind="click", after=1200, quiet=True); esc()
    def lands():
        at = g.at("lands"); src = W/"lands.png"; src.write_bytes((d/"one_22.png").read_bytes() + b"x")
        held = h.cozy("get", "lands", cwd=proj).stdout; print("get says", held[:700]); rev = next((l.split(":", 1)[1].strip().strip('"') for l in held.splitlines() if l.strip().startswith("rev:")), None)
        def landed(): h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"lands": {"rev": int(rev) if rev and rev.isdigit() else rev, "kind": "image", "takes": [{"file": str(src)}]}}))
        r = g.do("a take lands from elsewhere, seen on the canvas", landed, "true", after=4000, roi=(at["x"] - 90, at["y"] - 90, at["x"] + 90, at["y"] + 90)); g.shot("landed")
    def lora():
        dbl("draft_3"); g.wait(3000); g.p.locator("button[aria-label^='Models and LoRAs']").first.click(timeout=8000); g.wait(3000); g.p.locator(".model-picker-tabs button", has_text="LoRAs").first.click(timeout=8000); g.wait(8000); g.shot("loras")
        for i in range(3): g.do(f"a LoRA added {i+1}", lambda: g.p.locator(".model-picker-lora-option").first.click(timeout=8000), f"document.querySelectorAll('.model-picker-adapters li').length > {i}", kind="click", after=2500)
        g.shot("lora-added"); esc()
    for f in (ghosts, videos, lands, lora): part(f)
    g.close()
