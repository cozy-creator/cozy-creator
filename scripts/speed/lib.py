import base64, io, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from playwright.sync_api import sync_playwright

W = Path(os.environ["W"]); COZY = str(W / "cozy"); T0 = time.time()
HOLD = float(os.environ.get("HOLD", "0"))  # seconds each write to Calcifer is held back
def say(*a): print(f"{time.time()-T0:7.2f}", *a, flush=True)

class Home:
    def __init__(s, name="home"):
        s.dir = W / name
        for d in ("run", "cache", "config"): (s.dir / d).mkdir(parents=True, exist_ok=True)
        s.env = {k: v for k, v in os.environ.items() if k != "COZY_HOME"}
        s.env.update(HOME=str(s.dir), XDG_RUNTIME_DIR=str(s.dir/"run"), XDG_CACHE_HOME=str(s.dir/"cache"), XDG_CONFIG_HOME=str(s.dir/"config"))
    def cozy(s, *args, cwd=None, stdin=None):
        p = subprocess.run([COZY, *map(str, args)], cwd=cwd or s.dir, env=s.env, input=stdin, text=True, capture_output=True)
        if p.returncode: say("!! cozy", *[str(a)[:80] for a in args], "exit", p.returncode, p.stdout[-1500:], p.stderr[-1500:])
        return p
    def project(s, name, plain=False):
        d = W / "projects" / name; d.parent.mkdir(exist_ok=True); pw = W / f"{name}.pass"; pw.write_text("scratch-passphrase-1")
        for _ in range(3):  # cl-1703: now and then it fails with "Broken pipe"
            if not s.cozy(*(["new", d, "--unencrypted"] if plain else ["new", d, "--passphrase-file", pw, "--recovery-out", W / f"{name}.rec"]), "--no-open", "--json").returncode: return d
            shutil.rmtree(d, ignore_errors=True); (W / f"{name}.rec").unlink(missing_ok=True)
        raise SystemExit(f"{name} couldn't be made")

def noise(w, h, seed, grain=6):
    """A picture with a photo's sort of detail: soft shapes and a little grain, so its files are as big as real ones."""
    r = np.random.default_rng(seed); out = np.zeros((h, w, 3), np.float32)
    for cells, weight in ((4, 110), (16, 60), (64, 30), (256, 14)):
        small = r.random((max(2, cells * h // w), cells, 3), np.float32)
        out += np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255 * weight
    out += r.normal(0, grain, (h, w, 1)).astype(np.float32)
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    d.rectangle([w*.05, h*.05, w*.42, h*.3], fill=tuple(int(x) for x in r.integers(30, 225, 3))); d.text((w*.07, h*.08), f"#{seed}", fill="white", font_size=h//6)
    return im
def picture(path, w, h, seed): noise(w, h, seed).save(path, compress_level=1) if str(path).endswith("png") else noise(w, h, seed).save(path, quality=93); return path
def video(path, w, h, secs, seed):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=24:d={secs}", "-vf", f"hue=h={seed*40%360},noise=alls=12:allf=t", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)], check=True); return path

def media():
    d = W / "media"; d.mkdir(exist_ok=True); jobs = []
    with ThreadPoolExecutor(4) as ex:
        for i in range(24): jobs.append(ex.submit(picture, d/f"hero_{i}.png", 3840, 2160, i))
        for i in range(12): jobs.append(ex.submit(picture, d/f"set_{i}.png", 1536, 1024, 100+i))
        for i in range(66): jobs.append(ex.submit(picture, d/f"one_{i}.png", *((1536, 1024) if i % 3 else (1024, 1536)), 200+i))
        for i in range(8): jobs.append(ex.submit(picture, d/f"big_{i}.png", 3840, 2160, 300+i))
        for i in range(14): jobs.append(ex.submit(video, d/f"clip_{i}.mp4", 1920, 1080, 5, i))
        jobs.append(ex.submit(video, d/"long.mp4", 3840, 2160, 12, 3)); jobs.append(ex.submit(picture, d/"drop4k.png", 3840, 2160, 900)); jobs.append(ex.submit(picture, d/"drop4k.jpg", 3840, 2160, 901)); jobs.append(ex.submit(picture, d/"drop12mp.jpg", 4032, 3024, 902)); jobs.append(ex.submit(picture, d/"drop1k.png", 1536, 1024, 903)); jobs.append(ex.submit(picture, d/"drop1k2.png", 1536, 1024, 904))
        [j.result() for j in jobs]
    say("media:", {n: f"{(d/n).stat().st_size/1e6:.1f} MB" for n in ("hero_0.png", "set_0.png", "one_0.png", "clip_0.mp4", "long.mp4", "drop4k.png", "drop4k.jpg", "drop12mp.jpg")})
    return d

def fill(h, p, d):
    """About 110 cards: one with 24 takes at 4K, one with 12, one video with 6; 74 single pictures, 8 videos, notes and drafts."""
    n = {"hero": {"kind": "image", "takes": [{"file": str(d/f"hero_{i}.png")} for i in range(24)]},
         "set": {"kind": "image", "takes": [{"file": str(d/f"set_{i}.png")} for i in range(12)]},
         "clip": {"kind": "video", "takes": [{"file": str(d/f"clip_{i}.mp4")} for i in range(6)]}}
    for i in range(66): n[f"one_{i}"] = {"kind": "image", "takes": [{"file": str(d/f"one_{i}.png")}]}
    for i in range(8): n[f"big_{i}"] = {"kind": "image", "takes": [{"file": str(d/f"big_{i}.png")}]}
    for i in range(6, 14): n[f"clip_{i}"] = {"kind": "video", "takes": [{"file": str(d/f"clip_{i}.mp4")}]}
    for i in range(12): n[f"note_{i}"] = {"kind": "text", "text": f"Scene {i}. " + "A street in the rain at night, neon signs, a person walks away from the camera. " * 4}
    for i in range(12): n[f"draft_{i}"] = {"kind": "image", "flux.3-klein/image": {"prompt": f"<one_{i}> standing in a sunlit studio, 35mm film, soft light, shot {i}"}}
    items = list(n.items()); t = time.time()
    for at in range(0, len(items), 20):
        o = h.cozy("apply", "-f", "-", cwd=p, stdin=json.dumps(dict(items[at:at+20])))
        if o.returncode: break
    say(f"{len(items)} cards made in {time.time()-t:.1f} s"); return n

INIT = r"""
(() => {
  const m = window.__m = { commits: 0, decodes: 0, uploads: 0, draws: 0, long: [], inputs: [], marks: {} };
  window.__REACT_DEVTOOLS_GLOBAL_HOOK__ = { renderers: new Map(), supportsFiber: true, inject() { return 1 }, onScheduleFiberRoot() {}, onCommitFiberRoot() { m.commits++ }, onCommitFiberUnmount() {}, onPostCommitFiberRoot() {} };
  const dec = HTMLImageElement.prototype.decode; HTMLImageElement.prototype.decode = function () { m.decodes++; return dec.call(this) };
  const cib = window.createImageBitmap; window.createImageBitmap = function (...a) { m.decodes++; return cib.apply(this, a) };
  const di = CanvasRenderingContext2D.prototype.drawImage; CanvasRenderingContext2D.prototype.drawImage = function (...a) { m.draws++; return di.apply(this, a) };
  for (const type of ['pointerdown', 'pointerup', 'pointermove', 'click', 'dblclick', 'keydown', 'wheel', 'drop', 'change']) addEventListener(type, (e) => { m.inputs.push([type, performance.timeOrigin + e.timeStamp]); if (m.inputs.length > 4000) m.inputs.splice(0, 2000) }, { capture: true, passive: true });
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) m.long.push([performance.timeOrigin + e.startTime, e.duration]) }).observe({ type: 'longtask', buffered: true }) } catch {}
  // What the open card's picture element was given, and when.
  m.shows = [];
  new MutationObserver((all) => { for (const r of all) if (r.attributeName === 'data-displayed-sha' || r.attributeName === 'data-displayed-resolution') { const d = r.target.dataset, last = m.shows.at(-1), now = [performance.timeOrigin + performance.now(), (d.displayedSha ?? '').slice(0, 6), d.displayedResolution ?? '']; if (!last || last[1] !== now[1] || last[2] !== now[2]) m.shows.push(now) } }).observe(document, { subtree: true, attributes: true, attributeFilter: ['data-displayed-sha', 'data-displayed-resolution'] });
  window.__i = () => document.querySelector('.canvas-root')?.canvasInspection;
  window.__until = (src, ms) => { const f = new Function('return (' + src + ')'); const at = performance.now(); return new Promise((done) => { const look = () => { let ok = false; try { ok = f() } catch {} if (ok) return done(performance.timeOrigin + performance.now()); if (performance.now() - at > ms) return done(null); requestAnimationFrame(look) }; look() }) };
})();
"""
WEBGL = r"""
(() => { const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (kind, a) { if (a && a.failIfMajorPerformanceCaveat) a = { ...a, failIfMajorPerformanceCaveat: false }; const c = get.call(this, kind, a);
    if (c && /webgl/.test(kind) && !c.__spoof) { c.__spoof = 1; const p = c.getParameter.bind(c); c.getParameter = (n) => (n === 37446 ? 'ANGLE (NVIDIA, GeForce RTX 4090)' : p(n));
      for (const k of ['texImage2D', 'texSubImage2D', 'texStorage2D']) { const f = c[k]?.bind(c); if (f) c[k] = (...a) => { if (k !== 'texStorage2D') window.__m.uploads++; return f(...a) } }
      for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced']) { const f = c[k]?.bind(c); if (f) c[k] = (...a) => { window.__m.draws++; return f(...a) } } }
    return c } })();
"""

class Page:
    def __init__(s, pw, h, webgl=False, w=1600, height=1000, cast=True, profile=None):
        s.h, s.reqs, s.frames, s.cast, s.bad = h, [], [], cast, []
        args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
        if profile: s.b = None; s.ctx = pw.chromium.launch_persistent_context(str(profile), channel="chrome", args=args, viewport=dict(width=w, height=height))
        else: s.b = pw.chromium.launch(channel="chrome", args=args); s.ctx = s.b.new_context(viewport=dict(width=w, height=height))
        s.p = s.ctx.new_page(); s.p.add_init_script(INIT)
        if webgl: s.p.add_init_script(WEBGL)
        s.p.on("console", lambda m: m.type == "error" and s.bad.append(m.text[:300])); s.p.on("pageerror", lambda e: (s.bad.append(str(e)[:300]), len(s.bad) < 4 and print("pageerror", str(getattr(e, "stack", e))[:700], flush=True)))
        s.cdp = s.ctx.new_cdp_session(s.p); s.cdp.send("Network.enable"); s.cdp.send("Performance.enable")
        s.live = {}
        def sent(e): s.live[e["requestId"]] = r = dict(m=e["request"]["method"], u=e["request"]["url"].split("/", 3)[-1], at=e["wallTime"]*1000, ts=e["timestamp"], type=e.get("type"), body=(e["request"].get("postData") or "")[:900]); s.reqs.append(r)
        def got(e):
            if r := s.live.get(e["requestId"]): r.update(status=e["response"]["status"], cached=e["response"].get("fromDiskCache", False))
        def end(e):
            if r := s.live.get(e["requestId"]): r.update(ms=(e["timestamp"]-r["ts"])*1000, bytes=e["encodedDataLength"])
        s.cdp.on("Network.requestWillBeSent", sent); s.cdp.on("Network.responseReceived", got); s.cdp.on("Network.loadingFinished", end); s.cdp.on("Network.loadingFailed", lambda e: s.live.get(e["requestId"], {}).update(ms=-1, cut=e.get("errorText", "")))
        s.cdp.on("Network.requestServedFromCache", lambda e: s.live.get(e["requestId"], {}).update(cached=True))
        def frame(e): s.frames.append((e["metadata"]["timestamp"]*1000, e["data"])); s.cdp.send("Page.screencastFrameAck", {"sessionId": e["sessionId"]})
        s.cdp.on("Page.screencastFrame", frame)
        if HOLD:
            def held(route):
                r = route.request
                if r.method in ("GET", "HEAD") or r.url.split("?")[0].rsplit("/", 1)[-1] in ("read", "held", "estimate", "vault", "focus"): return route.continue_()
                s.later.append((time.time() + HOLD, route))
            s.later = []; s.p.route("**/v1/**", held)
    def casting(s, on=True):
        if on and s.cast:
            try: s.cdp.send("Page.stopScreencast")
            except Exception: pass
        if s.cast: s.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 45, "everyNthFrame": 1}) if on else s.cdp.send("Page.stopScreencast")
    def wait(s, ms):
        """Time passes for the page, and what's held back goes on when it's due."""
        end = time.time() + ms / 1000
        while True:
            if HOLD:
                now = time.time(); due = [r for r in s.later if r[0] <= now]; s.later = [r for r in s.later if r[0] > now]
                for _, r in due:
                    try: r.continue_()
                    except Exception: pass
            left = end - time.time()
            if left <= 0: return
            s.p.wait_for_timeout(min(left * 1000, 15 if HOLD else 50))
    def js(s, src, arg=None): return s.p.evaluate(src, arg)
    def until(s, src, ms=20000):
        """When `src` first held, as the page's clock says, or None."""
        s.js("([src, ms]) => { window.__got = undefined; void window.__until(src, ms).then((at) => { window.__got = at ?? 0 }) }", [src, ms])
        t = time.time()
        while time.time() - t < ms / 1000 + 2:
            got = s.js("() => window.__got")
            if got is not None: return got or None
            s.wait(10)
    def open(s, project, ready=True):
        url = json.loads(s.h.cozy("open", "--json", cwd=project).stdout.strip().splitlines()[-1])["url"]
        s.url = url; s.p.goto(url)
        if ready: s.ready()
    def ready(s, ms=60000):
        at = s.until("window.__i()?.resources().graphics?.state === 'ready' && window.__i().names().length > 0 && window.__i().idleNow()", ms)
        if not at: say("!! canvas not ready", s.p.url, s.js("() => document.body.innerText.replace(/cozy1-[0-9a-f-]+/g, 'cozy1-…').slice(0, 400)"), s.bad[:5], [(r["u"][:80], r.get("status")) for r in s.reqs if r.get("status", 0) >= 400][:8])
        return at
    def at(s, name, part="body"): return s.js("([n, p]) => window.__i().pointFor(n, p)", [name, part])
    def shot(s, name, w=900):
        if s.js("() => /cozy1-[0-9a-f]/.test(document.body?.innerText ?? '')"): return say("no screenshot of", name, "as it shows a recovery secret")
        im = Image.open(io.BytesIO(s.p.screenshot(type="jpeg", quality=70))); im.thumbnail((w, w)); send(im, name)
    def do(s, name, act, shown, after=600, kind=None, ms=20000, quiet=False, roi=None):
        """One thing a person does: from its last input event until `shown` holds and until the screen last changed, with what it cost."""
        s.wait(250); s.js("() => { window.__m.inputs.length = 0; window.__m.long.length = 0 }")
        before = {m["name"]: m["value"] for m in s.cdp.send("Performance.getMetrics")["metrics"]}; c0 = s.js("() => ({ ...window.__m, inputs: 0, long: 0, frames: window.__i()?.resources().frames ?? 0 })")
        n, f = len(s.reqs), len(s.frames); began = time.time() * 1000; last = s.frames[-1] if s.frames else None
        act(); got = s.until(shown, ms) if shown else None; s.wait(after)
        inputs = s.js("() => window.__m.inputs"); kinds = [i for i in inputs if not kind or i[0] == kind] or inputs
        t = kinds[-1][1] if kinds and kind else kinds[0][1] if kinds else began
        c1 = s.js("() => ({ ...window.__m, inputs: 0, frames: window.__i()?.resources().frames ?? 0 })"); after_ = {m["name"]: m["value"] for m in s.cdp.send("Performance.getMetrics")["metrics"]}
        reqs = s.reqs[n:]; changed = pixels(last, s.frames[f:], t, roi)
        out = dict(action=name, shown=round(got - t) if got else None, first_pixels=changed[0], last_pixels=changed[1], script_ms=round((after_["ScriptDuration"]-before["ScriptDuration"])*1000), task_ms=round((after_["TaskDuration"]-before["TaskDuration"])*1000), layouts=int(after_["LayoutCount"]-before["LayoutCount"]), commits=c1["commits"]-c0["commits"], board_frames=c1["frames"]-c0["frames"], draws=c1["draws"]-c0["draws"], decodes=c1["decodes"]-c0["decodes"], uploads=c1["uploads"]-c0["uploads"], longest_task=round(max([l[1] for l in c1["long"]] or [0])), requests=len(reqs), kb=round(sum(r.get("bytes", 0) for r in reqs)/1000), writes=sum(r["m"] not in ("GET", "HEAD") for r in reqs))
        print("RESULT", json.dumps(dict(out, hold=HOLD)), flush=True); print("    screen changed (ms, % of it):", STEPS[:14], "…" if len(STEPS) > 14 else "", flush=True)
        if shows := s.js("() => (window.__m.shows ?? []).splice(0)"): print("    picture element:", [(round(a - t), *b) for a, *b in shows], flush=True)
        if not quiet:
            for r in reqs[:40]: print("   ", f"{r['at']-t:7.0f}", f"{r.get('ms', -1):6.0f} ms", f"{r.get('bytes', 0)/1000:8.1f} kB", r["m"], r["u"][:150], r.get("status"), "cached" if r.get("cached") else "", r["body"][:90] if r["m"] not in ("GET", "HEAD") else "", flush=True)
            if len(reqs) > 40: print("    …", len(reqs) - 40, "more")
        del s.frames[:-1]; return dict(out, t=t, reqs=reqs)
    def warm(s, cards):
        """Every thumbnail made and seen, so none is waited for in what's measured: a person's project has them."""
        for name in cards:
            at = s.at(name); s.p.mouse.dblclick(at["x"], at["y"])
            for _ in range(60):
                n = len(s.reqs); s.wait(2500)
                if not any(r.get("status") == 202 for r in s.reqs[n:]): break
            s.p.keyboard.press("Escape"); s.wait(900)
    def traced(s, act):
        """How often the browser decoded a picture while `act` ran, and how long that took, in ms."""
        s.b.start_tracing(page=s.p, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "cc", "blink", "viz"]); out = act()
        events = json.loads(s.b.stop_tracing())["traceEvents"]; by = {}
        for e in events:
            if e.get("dur") and any(k in e["name"] for k in ("Decode", "RasterTask", "ImageUpload")): n, ms = by.get(e["name"], (0, 0)); by[e["name"]] = (n + 1, ms + e["dur"] / 1000)
        print("    traced:", {k: (n, round(ms)) for k, (n, ms) in sorted(by.items(), key=lambda kv: -kv[1][1])[:9]}, flush=True); return out
    def drop(s, at, *files):
        """Files let go there with the mouse, as from the computer's own file manager: the browser's own drag, not made-up events."""
        data = dict(items=[], files=[str(f) for f in files], dragOperationsMask=1)
        for kind in ("dragEnter", "dragOver", "dragOver", "drop"): s.cdp.send("Input.dispatchDragEvent", dict(type=kind, x=at["x"], y=at["y"], data=data)); s.wait(40)
    def spot(s, w=190):
        """Bare canvas, with room for a card."""
        for _ in range(6):
            if at := s._spot(w): return at
            s.p.locator("button[aria-label='Zoom out']").first.click(); s.wait(700)
    def _spot(s, w):
        return s.js("(w) => { const c = window.__i().cards(); for (let y = 200; y < 860; y += 20) for (let x = 420; x < 1450; x += 20) if (!c.some((b) => x + w > b.bounds.x && x - w < b.bounds.x + b.bounds.width && y + w > b.bounds.y && y - 60 < b.bounds.y + b.bounds.height)) return { x, y }; return null }", w)
    def close(s):
        if s.bad: say("console errors:", len(s.bad), s.bad[:4])
        (s.b or s.ctx).close()

def grey(data, roi):
    im = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
    if roi: im = im.crop(tuple(int(x) for x in roi))
    return np.asarray(im.resize((im.width // 2, im.height // 2)), np.int16)
def pixels(last, frames, t, roi):
    """When the screen (or `roi` of it) first and last changed, in ms from the input."""
    global STEPS; STEPS = []
    if not frames: return (None, None)
    was = grey(last[1], roi) if last else None; first = end = None
    for at, data in frames:
        now = grey(data, roi)
        share = (np.abs(now - was) > 12).mean() if was is not None and was.shape == now.shape else 0
        if share > 0.0005:
            STEPS.append((round(at - t), round(float(share) * 100, 1)))
            if at >= t - 5: first = first if first is not None else round(at - t); end = round(at - t)
        was = now
    return (first, end)
STEPS = []
def send(im, name, q=60):
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); print(f"IMG {name} {base64.b64encode(b.getvalue()).decode()}", flush=True)
