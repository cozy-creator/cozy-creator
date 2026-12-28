"""cl-1858: a render's machine is off, and a render's picture is gone, both for real: does the box say why, on the canvas and opened, after a reload and a restart, until it's rendered again?"""
import math, struct, zlib, wasmtime
from floor_page import *
W, H = 480, 270
def png():
    rows = b""
    for y in range(H):
        rows += b"\0"
        for x in range(W):
            sea = y > H * .62; sun = (x - 330) ** 2 + (y - 120) ** 2 < 900; hull = 150 < y < 178 and abs(x - 170) < 62 - (y - 150); sail = 60 < y < 146 and 0 < x - 172 < (y - 60) * .6
            rows += bytes((94, 58, 40) if hull else (246, 240, 226) if sail else (255, 214, 140) if sun else (34, 74 + (H - y) // 3, 110) if sea else (240 - y // 3, 150 + y // 3, 130 + y // 4))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
PNG = png(); assert len(PNG) < 60000, len(PNG); say("picture:", len(PNG), "bytes")
wat = (HERE / "paint.wat").read_text(); i = wat.index("(data (i32.const 65536)"); wat = wat[:i] + '(data (i32.const 65536) "' + "".join(f"\\{b:02x}" for b in PNG) + '")\n' + wat[wat.index("\n", i) + 1:]
more = len(f"{W}{H}") - 2
for a, b in ((r'\"width\":1,\"height\":1', rf'\"width\":{W},\"height\":{H}'), ("(i32.const 65605)", f"(i32.const {65536 + len(PNG)})"), ("(i32.const 69)", f"(i32.const {len(PNG)})"), ("(i32.const 1200) (i32.const 84)", f"(i32.const 1200) (i32.const {84 + more})"), ("(i32.const 2132)", f"(i32.const {2132 + more})"), ("(i32.const 87)", f"(i32.const {87 + more})")):
    assert a in wat, a; wat = wat.replace(a, b)
d = T / "talk"; d.mkdir(); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm(wat))); TOOL = "journeys/talk/paint"
(d / "cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Paints"

[[functions]]
name = "paint"
accelerator = false
tool = { label = "Paint" }
[functions.request]
fields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]
[functions.result]
fields = [{ name = "image", type = { asset = "image" } }]
''')
s = Page(150); p = s.page; h = s.h
o = h.cozy("package", "build", d, "--json"); check("the painting package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
o = p.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("it installs", o[0] < 300, o)
far = Home("far", os.environ["COZY_MINE"]); far.start()
o = far.cozy("machine", "share", "--tier", "compute", "--ttl", "900", "--json"); check("another computer shares its machine", o.code == 0, o)
(T / "token").write_text(o.json()["token"]); o = h.cozy("machine", "join", "--token-file", T / "token", "--name", "studio", "--json"); check("this one joins it", o.code == 0, o)
o = s.p.cozy("machine", "use", "studio"); say("use studio:", o.code, (o.out + o.err)[-200:])
for name, words in (("photo", "a wooden sailing boat"), ("boat", "the harbour at dawn"), ("poster", "a poster of <photo>")):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "image", TOOL: {"prompt": words}}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-200:].strip())
def until(what, said, limit=120):
    t = time.time()
    while time.time() - t < limit:
        try:
            if what(): break
        except Exception: pass
        p.wait_for_timeout(300)
    ok = False
    try: ok = bool(what())
    except Exception as e: say(str(e)[:200])
    return check(said, ok, body()[:900])
body = lambda: p.inner_text("body", timeout=60000).replace("\n", " | ")
why = lambda: p.locator(".failed-take-panel.of-box")
words = lambda: why().inner_text(timeout=2000).replace("\n", " | ") if why().count() else ""
def canvas(shot):
    p.goto(s.base, timeout=120000); p.locator(".canvas-root").wait_for(timeout=30000); p.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=60000); p.wait_for_timeout(1500); s.shot(shot)
s.box("photo"); s.render(); until(lambda: any(r[1] == "completed" for r in s.runs()), "the photo is made there"); p.wait_for_timeout(2500); s.shot("why-0-photo")
say("runs:", s.runs())
def ends(home):
    for q in list(Path("/proc").iterdir()):
        if not q.name.isdigit(): continue
        try: env = (q / "environ").read_bytes().decode(errors="replace").split("\0")
        except Exception: continue
        if f"HOME={home.dir}" in env and int(q.name) != os.getpid():
            say("ends", q.name, (q / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:120])
            try: os.kill(int(q.name), signal.SIGKILL)
            except ProcessLookupError: pass
ends(far)
s.box("boat"); s.render(); until(lambda: "didn't render" in words() or "hasn't answered" in words(), "boat: its box says why", 240); BOAT = words(); say("boat says:", BOAT); s.shot("why-1-boat-just-now")
held = {f: f.read_bytes() for f in s.p.dir.rglob("*") if f.is_file() and f.stat().st_size >= len(PNG) and f.read_bytes()[:8] == PNG[:8]}
say("files of the photo:", [str(f.relative_to(s.p.dir)) for f in held]); check("the photo's file is found", held)
for f in held: f.unlink()
s.box("poster"); s.render(); until(lambda: words(), "poster: its box says why", 60); POSTER = words(); say("poster says:", POSTER); s.shot("why-2-poster-just-now")
def both(tag):
    for name, had in (("boat", BOAT), ("poster", POSTER)):
        s.box(name); until(lambda: words() == had, f"{tag}: {name} says the same", 20); s.shot(f"{tag}-{name}")
canvas("why-3-canvas"); both("why-4-reload")
h.kill(signal.SIGTERM); h.start(); s.p.cozy("status"); p.goto(s.p.cozy("open", "--json").json()["url"]); p.locator(".canvas-root").wait_for(timeout=30000); s.base = p.url.split("?")[0].rstrip("/")
canvas("why-5-canvas-restart"); both("why-6-restart")
s.box("boat"); field = p.locator(".focus-viewport [contenteditable=true]").first; field.click(); p.keyboard.press("End"); p.keyboard.type(", in the fog", delay=20); p.wait_for_timeout(2500)
check("other words don't take it away", words() == BOAT, words()); s.shot("why-7-other-words")
far.start(); say("studio is back:", far.cozy("machine", "ls").out[-300:])
until(lambda: '"studio"' in h.cozy("machine", "ls", "--json").out, "studio is listed", 10); p.wait_for_timeout(4000)
retry = why().get_by_role("button", name="Retry", exact=True); check("Retry is there", retry.count() == 1); n = len(s.runs()); retry.click(); p.wait_for_timeout(700); check("pressed, it goes", not words(), words()); s.shot("why-8-retry-pressed")
until(lambda: len([r for r in s.runs() if r[1] == "completed"]) >= 2, "Retry renders it", 180); p.wait_for_timeout(3000); check("made, and nothing says it failed", not words() and "didn't render" not in body(), body()[:600]); s.shot("why-9-made"); say("runs:", s.runs())
for f, b in held.items(): f.write_bytes(b)
s.box("poster"); check("poster still says it", words() == POSTER, words())
o = s.p.cozy("render", "poster", "--json"); say("asked from the command line:", o.code, (o.out + o.err)[-300:]); until(lambda: not words(), "asked elsewhere, it goes here too", 60)
until(lambda: len([r for r in s.runs() if r[1] == "completed"]) >= 3, "poster is made", 120); p.wait_for_timeout(2500); s.shot("why-10-poster-made"); canvas("why-11-canvas-after")
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5])
ends(far); s.end()
