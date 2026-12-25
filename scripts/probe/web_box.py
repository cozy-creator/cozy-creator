"""cl-1637 in the page: a box's render is whole on the machine, and the project's disk refuses its copy (device-mapper's `error` target). What does the box say, and is the take there once the disk is sound?"""
from refuse import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); errors, bad = [], []
h, disk, p, root = project("mine", "box", "plain", 8); d = T / "one"; d.mkdir(); shutil.copy(HERE / "one.wasm", d / "module.wasm")
(d / "cozy.toml").write_text('[package]\nname = "journeys/one"\nversion = "0.1.0"\nsummary = "Answers with one file of 100 MB"\n\n[[functions]]\nname = "one"\naccelerator = false\ntool = { label = "One" }\n[functions.request]\nfields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]\n[functions.result]\nfields = [{ name = "f0", type = { asset = "video" } }]\n')
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
# The machine's own store goes on another disk, so that nothing the machine writes is refused.
h.kill(); (root / ".vault-machine").mkdir(exist_ok=True); shutil.copytree(root / ".vault-machine", T / "vm"); own = Disk("dmbox", root / ".vault-machine"); sudo("rmdir", root / ".vault-machine/lost+found"); shutil.copytree(T / "vm", root / ".vault-machine", dirs_exist_ok=True); h.start()
pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = chrome.new_page(viewport={"width": 1440, "height": 900})
page.on("console", lambda m: m.type == "error" and "/thumbs/" not in (m.location or {}).get("url", "") and errors.append(f"{m.text[:300]} {(m.location or {}).get('url', '')[-90:]}")); page.on("pageerror", lambda e: errors.append("PAGE " + str(e)[:300])); page.on("response", lambda r: r.status >= 500 and bad.append((r.status, r.request.method, r.url[-90:])))
page.goto(p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000)
o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", {"package": "journeys/one", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}); check("it installs", o[0] < 300, o)
def box(prompt): global name; name = f"clip{prompt}"; o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'{name}:\n  kind: video\n  journeys/one/one:\n    prompt: "{prompt}"\n', text=True, capture_output=True); check(f"the box {name} is made", o.returncode == 0, o.stdout + o.stderr)
def said(): return [w for w in (p.cozy("get", "--json").json() or {}).get("warnings") or (p.cozy("status", "--json").json() or {}).get("warnings") or []]
def shot(name): page.wait_for_timeout(900); page.screenshot(path=str(SHOTS / f"{name}.png"))
box("1"); o = p.cozy("render", name, "--on", "local", "--json"); say("a first render on the sound disk:", o.code, (o.err or o.out)[-300:].strip()); time.sleep(6); subprocess.run(["sync"]); shot("5-a-box-before"); errors and say("  console so far:", errors); refused = 0
for n in range(2, 7):
    box(str(n)); known = {str(f) for f in walk(root, lambda f: True)}; q = h.popen("render", name, "--on", "local", "--json", cwd=p.dir); seen, on = len(lost()), None; t = time.time()
    while time.time() - t < 60:
        if not on and any(str(f) not in known and ".vault-machine" not in f.parts for f in walk(root, lambda f: f.name.endswith(".part"))): disk.set(disk.free(1024)); on = time.time()
        if on and (refused := len(lost()) - seen): break
        if q.poll() is not None and time.time() - t > 20: break
        time.sleep(0.003)
    if refused: break
    disk.set([]); q.communicate(timeout=60)
check("a write was refused", refused); shown = False; t = time.time()
while time.time() - t < 40 and not shown: page.wait_for_timeout(300); shown = "disk refused" in str(said()) # the disk still refuses, and Cozy asks again
say("  the project says:", said()); shot("6-the-box-while-the-disk-refuses")
at = page.evaluate("(name) => { const c = document.querySelector('.canvas-root').canvasInspection; for (const part of ['warning', 'body']) { try { const at = c.pointFor(name, part); if (at) return at } catch {} } }", name); say("  the box is at", at); at and page.mouse.dblclick(at["x"], at["y"]); shot("7-the-box-open")
pill = page.locator(".focus-warning-pill"); say("  its pill:", pill.first.inner_text() if pill.count() else "none")
if pill.count(): b = pill.first.bounding_box(); page.mouse.click(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
shot("8-its-warning"); lines = page.locator(".focus-warnings"); words = lines.first.inner_text() if lines.count() else ""; say("  the warning:", words); check("the box says that this computer's disk refused it, and that Cozy goes on", "This computer's disk refused output" in words and "fetches it again until it's saved" in words, words)
disk.set([]); subprocess.run(["sync"]); t = time.time(); want = lambda: [f for f in walk(root, lambda f: str(f) not in known and f.stat().st_size == 100 << 20 and "files" in f.relative_to(root).parts and not f.name.endswith(".part"))]
while time.time() - t < 90 and not want(): page.wait_for_timeout(500)
page.wait_for_timeout(4000); drop(); files = want(); good = hashlib.sha256(array.array("Q", range(n << 32, (n << 32) + (100 << 17))).tobytes()).hexdigest(); check("on the sound disk the take is saved, whole", [sha(f) for f in files] == [good], [(f.name[:20], sha(f)[:12]) for f in files]); shot("9-saved-after-all"); say("  the project still says:", said())
o = q.communicate(timeout=60); say("  the CLI's render:", q.returncode, (o[1] or o[0])[-300:].strip()); r = (p.runs() or [{}])[0]; v = p.cozy("run", "show", r.get("number") or "1", "--json").json() or {}; v = v.get("run", v); say("  the run:", v.get("status"), v.get("warnings"))
say("  5xx:", bad, "console:", errors); check("no error in the console and no 5xx", not errors and not bad, (errors, bad)); chrome.close(); pw.stop(); h.kill(); own.end(); disk.end(); finish()
