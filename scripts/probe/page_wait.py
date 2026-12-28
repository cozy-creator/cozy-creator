"""cl-1832 in the page: a run that only waits for a download, opened by its number. The run is real, its progress is played: what the clock said before and says now, 45 s before the download of chitaru's character/look ended."""
from lib import *
import re
import wasmtime
h = Home("home", os.environ["COZY_MINE"]); say(h.cozy("--version").out.strip()); h.start()
d = T / "ends"; d.mkdir(exist_ok=True); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "echo.wat").read_text())))
FN = lambda n: f'''
[[functions]]
name = "{n}"
accelerator = false
tool = {{ label = "{n.title()}" }}
[functions.request]
fields = [{{ name = "words", type = "str", wire = "required" }}]
[functions.result]
fields = [{{ name = "words", type = "str" }}]
'''
(d / "cozy.toml").write_text('''[package]
name = "journeys/ends"
version = "0.1.0"
summary = "Answers its request"

''' + FN("tell") + FN("wake"))
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(exist_ok=True); WORDS = "No time known yet"
p = Project(h, "ends", plain=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = b.new_page(viewport=dict(width=1440, height=1000)); page.set_default_timeout(20000); bad = []; fits = []
    page.on("console", lambda m: m.type == "error" and bad.append(f"console: {m.text[:300]} {(m.location or {}).get('url', '')}")); page.on("pageerror", lambda e: bad.append(f"page: {e}"[:400]))
    page.on("response", lambda r: r.status >= 400 and bad.append(f"{r.status} {r.request.method} {r.url}"))
    def ready():
        page.locator(".canvas-root").wait_for(timeout=30000); page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
    page.goto(p.cozy("open", "--json").json()["url"]); ready()
    ask = {"package": "journeys/ends", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("the package installs", o[0] < 300, o)
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input='line_1:\n  kind: text\n  journeys/ends/tell:\n    words: "A lighthouse at dusk"\npicture_1:\n  kind: image\n  ideogram-4-6/image:\n    prompt: "A lighthouse at dusk"\n', text=True, capture_output=True); check("its box", o.returncode == 0, o)
    if o.returncode: finish()
    # The machine says what it has once it has started: another function wakes it.
    o = p.cozy("run", "journeys/ends/wake", "words=up"); check("another function wakes the machine", o.code == 0, o)
    page.reload(); ready(); url = page.url.split("?")[0].rstrip("/"); number = p.runs()[0]["number"]; now = {}
    held = []; page.on("response", lambda r: re.search(rf"/v1/projects/[^/]+/runs/{number}$", r.url) and r.status == 200 and held.append(r.json()))
    page.goto(f"{url}/runs/{number}"); page.wait_for_timeout(3000); check("the run's own answer", bool(held)); say("  it:", str(held[:1])[:400])
    def play(route):
        d = dict(held[0]); d.update(d["run"] if "run" in d else {}); began = int(time.time() * 1000) - 174000
        d.update(status="in_progress", settled_at_ms=None, started_at_ms=began, accepted_at_ms=began, created_at_ms=began, outputs=[], reason=None, execution_ms=None, progress=dict(stage="waiting for qwen-image-2.1-text-encoder-abliterated to download", completed=0, total=0, bytes_done=0, bytes_total=0, waiting_on=["download atomicchat/qwen-image-2.1-text-encoder-abliterated"], at_ms=int(time.time() * 1000), eta_confidence=0.8, **{"eta_basis": "machine", **now})); route.fulfill(json=dict(held[0], run=d) if 'run' in held[0] else d)
    page.route(re.compile(rf"/runs/{number}(\?.*)?$"), lambda route: play(route) if route.request.resource_type in ("fetch", "xhr") else route.continue_())
    for n, eta, want in (("before-zero", 0, None), ("now-known", 156, "2m 36s left"), ("now-unknown", None, None)):
        try:
            now.clear(); now.update(eta_s=eta); 
            if eta is None: now.update(eta_basis=None)
            page.goto(f"{url}/runs/{number}"); page.wait_for_timeout(4000); page.screenshot(path=str(SHOTS / f"{n}.png")); text = page.inner_text("body"); lines = [l for l in text.split("\n") if re.search(r"left|[Dd]ownload|first run", l)]; say("  ", n, lines)
            check(f"{n}: it says what it waits for", "to download" in text); check(f"{n}: {want or 'no time left'}", (want in text) if want else not re.search(r"\d+s left", text), lines); check(f"{n}: no bytes on the run", not re.search(r"\d (GB|GiB|MB|MiB) of", text))
        except Exception as e: page.screenshot(path=str(SHOTS / f"{n}-broke.png")); check(f"{n}: got to the end", False, f"{type(e).__name__}: {e}")
    check("no error in the console, no broken page, no 4xx or 5xx answer", not bad, "\n".join(bad)); b.close()
finish()
