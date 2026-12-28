"""cl-1862: a picture's file is gone, and its tool takes no seed: does Render make it again, once, and only when asked?"""
import math, re, struct, zlib, wasmtime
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

[[functions]]
name = "film"
accelerator = false
tool = { label = "Film" }
[functions.request]
fields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]
[functions.result]
fields = [{ name = "video", type = { asset = "video" } }]
''')
s = Page(150); p = s.page; h = s.h
o = h.cozy("package", "build", d, "--json"); check("the painting package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
o = p.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("it installs", o[0] < 300, o)

for name, words_ in (("photo", "a wooden sailing boat"), ("poster", "a poster of <photo>")):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "image", TOOL: {"prompt": words_}}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-120:].strip())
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

done = lambda: len([r for r in s.runs() if r[1] == "completed"])
s.box("photo"); s.render(); until(lambda: done() == 1, "the photo is made"); p.wait_for_timeout(1500)
o = s.p.cozy("render", "photo", "--json"); say("again, its file here:", (o.out + o.err)[-300:]); p.wait_for_timeout(1500); check("with its file here it stands", done() == 1 and '"stands"' in o.out, o)
def files(): return [f for f in s.p.dir.rglob("*") if f.is_file() and f.stat().st_size >= len(PNG) and f.read_bytes()[:8] == PNG[:8]]
gone = files(); say("its files:", [f.name for f in gone]); [f.unlink() for f in gone]
s.box("poster"); s.render(); until(lambda: words(), "the poster says that the photo's picture is gone", 60); say(words()); s.shot("gone-1-poster"); check("nothing was made by itself", done() == 1, s.runs())
p.goto(f"{s.base}/nodes/photo"); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(1500); s.shot("gone-2-photo")
if not p.get_by_role("button", name="Render", exact=True).count(): p.get_by_role("button", name="New Take").first.click()
s.render(); until(lambda: done() == 2 and files(), "Render makes the photo again", 60); p.wait_for_timeout(2500); s.shot("gone-3-photo-again")
s.box("poster"); s.render(); until(lambda: done() == 3 and not words(), "and the poster renders", 60); p.wait_for_timeout(2500); s.shot("gone-4-poster-made"); say("runs:", s.runs())
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
