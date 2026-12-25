from lib import *
import lib
h = Home(); proj = W/"projects/drops"
with sync_playwright() as pw:
    g = Page(pw, h)
    v = W/"clips"; v.mkdir(exist_ok=True)
    for i in range(4): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=1920x1080:r=24", "-t", "5", "-vf", f"hue=h={i*80},drawbox=x=0:y=0:w=600:h=300:color={['red','blue','green','white'][i]}:t=fill,noise=alls=12:allf=t", "-c:v", "libx264", "-preset", "fast", "-b:v", "16M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(v/f"{i}.mp4")], check=True)
    h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"shots": {"kind": "video", "takes": [{"file": str(v/f"{i}.mp4")} for i in range(4)]}}))
    g.open(proj); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500); g.warm(("shots",))
    def step(name, go, kind):
        g.wait(1200); last = g.frames[-1]; g.js("() => { window.__m.inputs.length = 0 }"); n = len(g.frames); go(); g.wait(2500)
        t = [i for i in g.js("() => window.__m.inputs") if i[0] == kind][-1][1]; print("ACT", name, lib.pixels(last, g.frames[n:], t, (60, 130, 1270, 870)), lib.STEPS, flush=True); was = grey(last[1], None); k = 0
        for at, data in g.frames[n:]:
            now = grey(data, None)
            if (abs(now - was) > 8).mean() > 0.01 and k < 5: im = Image.open(io.BytesIO(base64.b64decode(data))); im.thumbnail((640, 640)); send(im, f"{name}-{k}-at-{round(at - t)}"); k += 1
            was = now
    at = g.at("shots"); step("video-opened", lambda: g.p.mouse.dblclick(at["x"], at["y"]), "dblclick")
    for i in range(2): step(f"video-step{i}", lambda: g.p.keyboard.press("ArrowLeft"), "keydown")
    for _ in range(4): g.p.keyboard.press("Escape"); g.wait(900)
    at = g.at("draft_3"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(3000); g.p.locator("button[aria-label^='Models and LoRAs']").first.click(timeout=8000); g.wait(1500); g.p.locator(".model-picker button", has_text="Full model").first.click(timeout=8000); g.wait(1500); g.p.locator(".model-picker-tabs button", has_text="LoRAs").first.click(timeout=8000); g.wait(9000); g.shot("loras"); print(g.js("() => document.querySelector('.model-picker')?.innerHTML.replace(/<svg.*?<\\/svg>/g, '').slice(0, 2500)"))
    for i in range(3):
        try: g.do(f"a LoRA added {i+1}", lambda: g.p.locator(".model-picker-tab-panel ul button:has-text('Add'), .model-picker-lora-option").first.click(timeout=6000), "[...document.querySelectorAll('.model-picker input[type=number], .model-picker input[type=range]')].length > %d" % i, kind="click", after=2500, ms=8000)
        except Exception as e: say("!!", str(e)[:300]); break
    g.shot("lora-added"); g.close()
