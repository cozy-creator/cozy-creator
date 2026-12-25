"""cr-581 in the page, as a person sees it: a box whose run lacked the GPU's memory or RAM, or didn't get its GPU back. The engine is patched to end a run as its prompt says, the way it ends one whose worker's answer says so; everything after it is the real thing."""
from lib import *
import re
import wasmtime
h = Home("home", os.environ["COZY_MINE"]); say(h.cozy("--version").out.strip()); h.start()
d = T / "ends"; d.mkdir(exist_ok=True); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "echo.wat").read_text())))
(d / "cozy.toml").write_text('''[package]
name = "journeys/ends"
version = "0.1.0"
summary = "Ends as its prompt says"

[[functions]]
name = "paint"
accelerator = false
tool = { label = "Ends" }
[functions.request]
fields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]
[functions.result]
fields = [{ name = "image", type = { asset = "image" } }]
''')
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(exist_ok=True)
RAM = "The run ran out of RAM (3.00 GiB asked for, 1.00 GiB free, "
WANT = {
    "gpu": ("device_out_of_memory", "The GPU ran out of memory (3.00 GiB asked for, 1.00 GiB free): use a smaller size or a larger GPU."),
    "others": ("device_out_of_memory", "The GPU ran out of memory (3.00 GiB asked for, 1.00 GiB free), as other programs hold much of it: close them, or use a smaller size or a larger GPU."),
    "share": ("host_out_of_memory", RAM + "12.50 GiB is its share of the machine's): use a smaller size or a larger GPU."),
    "limit": ("host_out_of_memory", RAM + "44.00 GiB is Cozy's limit on this machine): use a smaller size, a larger GPU or a machine with more RAM."),
    "machine": ("host_out_of_memory", "The machine ran out of RAM (3.00 GiB asked for, 1.00 GiB free): close other programs, or use a smaller size or a machine with more RAM."),
    "handover": ("gpu_handover_failed", "This run gives its GPU to a run it calls, and it didn't get there or didn't come back: start it again."),
}
p = Project(h, "ends", plain=True)
def applied(p, text):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=text, text=True, capture_output=True); check("its boxes", o.returncode == 0, o)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = b.new_page(viewport=dict(width=1440, height=1000)); page.set_default_timeout(20000); bad = []
    page.on("console", lambda m: m.type == "error" and bad.append(f"console: {m.text[:300]} {(m.location or {}).get('url', '')}")); page.on("pageerror", lambda e: bad.append(f"page: {e}"[:400])); page.on("response", lambda r: r.status >= 400 and bad.append(f"{r.status} {r.request.method} {r.url}"))
    def ready():
        page.locator(".canvas-root").wait_for(timeout=30000); page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
    page.goto(p.cozy("open", "--json").json()["url"]); ready()
    ask = {"package": "journeys/ends", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("the package installs", o[0] < 300, o)
    o = p.cozy("run", "journeys/ends/paint", "prompt=ends as gpu"); say(o); check("a terminal says it", WANT["gpu"][1] in o.out + o.err, o)
    if WANT["gpu"][1] not in o.out + o.err: finish()
    applied(p, "".join(f'{name}_shot:\n  kind: image\n  journeys/ends/paint:\n    prompt: "A red fox, ends as {name}"\n' for name in WANT)); page.reload(); ready(); page.screenshot(path=str(SHOTS / "0-canvas.png")); url = page.url.split("?")[0].rstrip("/")
    for name, (code, words) in WANT.items():
        try:
            page.goto(url); ready(); at = page.evaluate("(box) => document.querySelector('.canvas-root').canvasInspection.pointFor(box, 'body')", f"{name}_shot"); page.mouse.dblclick(at["x"], at["y"]); f = page.locator("section.focus-viewport"); f.wait_for()
            render = f.get_by_role("button", name="Render", exact=True).first; at = render.bounding_box(); page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
            said = page.get_by_text(words[:40]).first; said.wait_for(timeout=40000); page.wait_for_timeout(400); page.screenshot(path=str(SHOTS / f"{name}-1-notice.png")); say(f"  {name}: the page says:", page.locator("body").inner_text().replace("\n", " | ")[-900:])
            view = page.get_by_role("button", name=re.compile("^View")).first
            if view.count(): at = view.bounding_box(); page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
            panel = page.locator(".failed-take-panel"); panel.wait_for(); page.wait_for_timeout(400); page.screenshot(path=str(SHOTS / f"{name}-2-take.png")); head = panel.locator(".failed-take-headline").inner_text()
            check(f"{name}: the box says it in the run's own words", head == f"{name}_shot didn't render — {words}", head)
            more = panel.locator(".failed-take-details-toggle"); at = more.bounding_box(); page.mouse.click(at["x"] + 20, at["y"] + at["height"] / 2); raw = panel.locator(".failed-take-details").inner_text(); page.screenshot(path=str(SHOTS / f"{name}-3-details.png")); check(f"{name}: its details have the code", code in raw, raw); say(f"  {name}: details:", raw.replace("\n", " | ")[:900])
        except Exception as e: page.screenshot(path=str(SHOTS / f"{name}-broke.png")); check(f"{name}: got to the end", False, f"{type(e).__name__}: {e}\n{page.inner_text('body')[:2500]}")
    page.goto(url); ready(); page.screenshot(path=str(SHOTS / "9-canvas.png")); check("no error in the console, no broken page, no 4xx or 5xx answer", not bad, "\n".join(bad)); b.close()
for r in p.runs(): say(p.cozy("run", "show", str(r.get("number") or r.get("id"))))
e = Project(h, "kept"); o = e.cozy("run", "journeys/ends/paint", "prompt=A red fox in a secret place, ends as share"); say(o); check("a terminal says it too, in an encrypted project", RAM in o.out + o.err, o)
o = h.cozy("machine", "logs", "local"); lines = [l for l in o.out.splitlines() if "out of memory at" in l]; say("the machine's log:"); [say("  ", l) for l in lines]
check("the log has one line of each shortage", len(lines) == 7, o); check("and nothing of what was asked", not any(w in l for l in lines for w in ("fox", "secret", "runner", "cuMem")), lines)
hit, seen = leaks(h.dir / ".cozy", "in a secret place"); check(f"nor has any of the {seen} files of the machine", not hit, hit)
finish()
