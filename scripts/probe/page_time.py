"""cl-1808 in the page: a function nobody has timed says so beside Render, and no more once it has run: a package of its own on this runner's own machine, nothing played. Then the server's answer is played for a card, which a runner doesn't have: no time, a time, and a rented card that's far faster."""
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
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input='line_1:\n  kind: text\n  journeys/ends/tell:\n    words: "A lighthouse at dusk"\n', text=True, capture_output=True); check("its box", o.returncode == 0, o)
    if o.returncode: finish()
    # The machine says what it has once it has started: another function wakes it.
    o = p.cozy("run", "journeys/ends/wake", "words=up"); check("another function wakes the machine", o.code == 0, o)
    page.reload(); ready(); url = page.url.split("?")[0].rstrip("/")
    def focus(again=False):
        # `again`: it has a take already, so Render stands only beside a new one.
        with page.expect_response(lambda r: r.url.endswith("/fit")) as got:
            page.goto(f"{url}/nodes/line_1"); f = page.locator("section.focus-viewport"); f.wait_for()
            if again: page.get_by_role("button", name="New Take").first.click(); f.get_by_role("button", name="Render", exact=True).first.wait_for()
        try: fits.append(got.value.json())
        except Exception as e: fits.append(str(e)[:200])
        page.wait_for_timeout(2500); return f
    said = lambda: fits[-1] if fits else None
    note = lambda f: [(n.inner_text(), n.get_attribute("title")) for n in f.locator(".render-time").all()]
    slow = lambda f: f.locator(".slow-here").count()
    try:
        f = focus(); page.screenshot(path=str(SHOTS / "1-never-run.png")); say("  the server says:", said(), "the page:", note(f))
        check("a function nobody has timed says so", [t for t, _ in note(f)] == [WORDS], note(f)); check("its title names the machine", bool(note(f)) and "this computer" in note(f)[0][1], note(f)); check("and no Slow here", slow(f) == 0)
        f.get_by_role("button", name="Render", exact=True).first.click(); done = time.time(); r = []
        while time.time() - done < 120:
            r = p.runs()
            if r and r[0].get("status") in ("completed", "failed", "canceled"): break
            time.sleep(1)
        say("  its run:", {k: r[0].get(k) for k in ("status", "execution_ms", "reason", "target")} if r else None); check("it ran", bool(r) and r[0].get("status") == "completed", r)
        f = focus(again=True); page.screenshot(path=str(SHOTS / "2-after-a-run.png")); check("Render stands there again", f.get_by_role("button", name="Render", exact=True).count() == 1); say("  the server says:", said(), "the page:", note(f)); check("once it has run the words are gone", WORDS not in [t for t, _ in note(f)], note(f))
        o = p.cozy("run", "show", str(r[0].get("number")), "--full", "--json"); j = o.json() or {}; say("  its record:", {k: j.get(k) for k in ("name", "target", "machine", "gpu", "started_at_ms", "execution_ms", "gpu_width")}, "measurements:", json.dumps(j.get("measurements"))[:1200])
        for turn in range(3):
            o = p.cozy("run", "journeys/ends/tell", f"words=again {turn}"); f = focus(again=True); say("  after one more run from the terminal:", o.code, said(), note(f))
        o = h.cozy("machine", "status", "local", "--json", "--full"); say("  the machine's times:", re.findall(r'"times":.{0,900}', o.out)[:1] or o.out[:300])
    except Exception as e: page.screenshot(path=str(SHOTS / "broke.png")); check("got to the end", False, f"{type(e).__name__}: {e}\n{page.inner_text('body')[:2500]}")
    played = {}; page.route(re.compile(r"/fit$"), lambda route: route.fulfill(json={"tools": [], "estimates": [played]}))
    faster = dict(run_ms=230000, line="On kunitoshi's RTX 4090 this takes about 12 min; on a rented RTX 5090, about 230 s and about $0.10 a render.")
    for n, now, want, slows in (("3-card-no-time", dict(run_ms=None, basis="none"), [WORDS], 0), ("4-card-a-time", dict(run_ms=363000, basis="measured"), ["about 6 min"], 0), ("5-card-slow-no-time", dict(run_ms=None, basis="none", faster=faster), [], 1), ("6-card-slow-a-time", dict(run_ms=745000, basis="measured", faster=faster), ["about 12 min"], 1)):
        try:
            played.clear(); played.update(name="line_1", machine="kunitoshi", card="RTX 4090", **now); f = focus(again=True); page.screenshot(path=str(SHOTS / f"{n}.png")); got = note(f); say("  played:", n, got, "slow here:", slow(f))
            check(f"{n}: {want or 'no words'}{' and Slow here' if slows else ''}", [t for t, _ in got] == want and slow(f) == slows, (got, slow(f)))
            if n.startswith("3"): check("the title names the machine and its card", bool(got) and "kunitoshi's RTX 4090" in got[0][1], got)
        except Exception as e: page.screenshot(path=str(SHOTS / f"{n}-broke.png")); check(f"{n}: got to the end", False, f"{type(e).__name__}: {e}")
    check("no error in the console, no broken page, no 4xx or 5xx answer", not bad, "\n".join(bad)); b.close()
finish()
