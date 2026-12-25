"""cl-1629 in the page: the original prompt under a landed take, and its rewrite. The takes are rendered by Calcifer on this runner with a small .wasm package, so each has the `fields.enhanced` Calcifer records."""
import re, urllib.parse
from lib import *
import wasmtime
from playwright.sync_api import sync_playwright, expect

KEEP = Path(os.environ["KEEP"])
LONG = "A lighthouse keeper in a yellow raincoat walks down a wet stone stair at dawn while the lamp still turns above, gulls circle the tower, and a small red boat comes in between the black rocks with its engine smoking. " * 4 + "The last words of the long prompt are blue heron."
MEDIUM = "A paper boat floats along a rainy gutter past a stack of old newspapers, seen from very low down, with street lamps reflected in the water behind it and one red leaf."
SHORT = "A red fox asleep in the snow."
def rewrite(tag, n=14): return f"Rewrite {tag}. " + " ".join(f"Sentence {i}: soft light falls across the scene, the lens is a 50 mm at f/2, and every surface keeps its own texture and its own colour." for i in range(1, n + 1)) + f" End of rewrite {tag}."

# ---- the package: writes one of a few pictures or films, chosen by the seed it is sent
def ff(*args): subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)
MEDIA = T / "media"; MEDIA.mkdir(exist_ok=True)
ff("-f", "lavfi", "-i", "testsrc2=size=1344x768", "-frames:v", "1", str(MEDIA / "0.png"))
ff("-f", "lavfi", "-i", "testsrc=size=768x1344", "-frames:v", "1", str(MEDIA / "1.png"))
ff("-f", "lavfi", "-i", "smptehdbars=size=1024x1024", "-frames:v", "1", str(MEDIA / "2.png"))
def film(src, at): ff("-f", "lavfi", "-i", src, "-f", "lavfi", "-i", "sine=frequency=330", "-t", "20", "-c:v", "libx264", "-preset", "veryfast", "-crf", "34", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "48k", "-shortest", "-movflags", "+faststart", str(MEDIA / at))
film("testsrc2=size=1280x720:rate=24", "0.mp4"); film("testsrc=size=720x1280:rate=24", "1.mp4")
BLOBS = [(MEDIA / n).read_bytes() for n in ("0.png", "1.png", "2.png", "0.mp4", "1.mp4")]; say("bytes:", [len(b) for b in BLOBS])

def component():
    at, data, table = 8192, [], b""
    for blob in BLOBS:
        data.append((at, blob)); table += at.to_bytes(4, "little") + len(blob).to_bytes(4, "little"); at = (at + len(blob) + 15) // 16 * 16
    pages = (at + (2 << 20)) // 65536 + 1; hexed = lambda b: "".join(f"\\{c:02x}" for c in b)
    lines = "\n".join(f'(data (i32.const {a}) "{hexed(b)}")' for a, b in [(4300, table), *data])
    return f"""(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))))
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))
  (core module $mem_mod
    (memory (export "memory") {pages})
    (global $bump (mut i32) (i32.const {at}))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)))
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $host "write-output" (func $f_write))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_drop (canon resource.drop $hart))
  (core instance $hc (export "write-output" (func $c_write)) (export "art-drop" (func $c_drop)))
  (core module $core
    (import "mem" "memory" (memory {pages}))
    (import "h" "write-output" (func $write (param i32 i32 i32 i32 i32 i32 i32)))
    (import "h" "art-drop" (func $drop (param i32)))
    (data (i32.const 100) "image") (data (i32.const 120) "video") (data (i32.const 140) "image/png") (data (i32.const 160) "video/mp4") (data (i32.const 200) "{{\\"ok\\":true}}")
    {lines}
    (func (export "invoke") (param $n i32) (param $nl i32) (param $r i32) (param $rl i32) (result i32)
      (local $i i32) (local $end i32) (local $d i32) (local $e i32) (local $film i32)
      (local.set $i (local.get $r)) (local.set $end (i32.sub (i32.add (local.get $r) (local.get $rl)) (i32.const 6)))
      (block $done (loop $scan
        (br_if $done (i32.ge_s (local.get $i) (local.get $end)))
        (if (i32.and (i32.eq (i32.load align=1 (local.get $i)) (i32.const 0x64656573)) (i32.eq (i32.load8_u offset=4 (local.get $i)) (i32.const 34))) (then
          (local.set $i (i32.add (local.get $i) (i32.const 5)))
          (loop $digit
            (local.set $d (i32.sub (i32.load8_u (local.get $i)) (i32.const 48)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $digit (i32.and (i32.gt_u (local.get $d) (i32.const 9)) (i32.lt_s (local.get $i) (i32.add (local.get $end) (i32.const 6))))))
          (br $done)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $scan)))
      (if (i32.gt_u (local.get $d) (i32.const 9)) (then (local.set $d (i32.const 0))))
      (local.set $film (i32.eq (i32.load8_u (local.get $n)) (i32.const 118)))
      (local.set $e (i32.add (i32.const 4300) (i32.mul (i32.const 8) (select (i32.add (i32.const 3) (i32.rem_u (local.get $d) (i32.const 2))) (i32.rem_u (local.get $d) (i32.const 3)) (local.get $film)))))
      (call $write (select (i32.const 120) (i32.const 100) (local.get $film)) (i32.const 5) (select (i32.const 160) (i32.const 140) (local.get $film)) (i32.const 9) (i32.load (local.get $e)) (i32.load offset=4 (local.get $e)) (i32.const 2000))
      (if (i32.load8_u (i32.const 2000)) (then (return (i32.const 2000))))
      (call $drop (i32.load (i32.const 2004)))
      (i32.store8 (i32.const 4200) (i32.const 0)) (i32.store (i32.const 4204) (i32.const 200)) (i32.store (i32.const 4208) (i32.const 11))
      (i32.const 4200)))
  (core instance $ci (instantiate $core (with "mem" (instance $mem_inst)) (with "h" (instance $hc))))
  (alias core export $ci "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))))"""

h = Home("home", os.environ["COZY_MINE"]); (h.dir / ".cozy").mkdir(exist_ok=True); (h.dir / ".cozy/config.toml").write_text('dev = true\n[calcifer]\ndevelopment_web = "127.0.0.1:5173"\n'); say(h.cozy("--version").out.strip()); h.start()
d = T / "pic"; d.mkdir(exist_ok=True); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm(component())))
fn = lambda name, label: f'''[[functions]]
name = "{name}"
accelerator = false
tool = {{ label = "{label}" }}
[functions.request]
fields = [{{ name = "prompt", type = {{ prompt = ["image"] }}, wire = "required" }}, {{ name = "seed", type = "int", default = 0, wire = "optional" }}]
[functions.result]
fields = [{{ name = "{name}", type = {{ asset = "{name}" }} }}]

'''
(d / "cozy.toml").write_text('[package]\nname = "journeys/pic"\nversion = "0.1.0"\nsummary = "Test pictures and films"\n\n' + fn("image", "Test picture") + fn("video", "Test film"))
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o)
face = json.loads((d / "manifest.json").read_text()); face["prompt_guide"] = "Write what is seen, in full sentences."; (d / "interface.json").write_text(json.dumps(face)); say(json.dumps(face)[:1500])
TOOL = {"pic": "journeys/pic/image", "clip": "journeys/pic/video"}

p = Project(h, "takes", plain=bool(os.environ.get("PLAIN"))); subprocess.run(["cp", str(MEDIA / "0.png"), str(T / "file.png")], check=True)
def applied(text):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=text, text=True, capture_output=True); check("the boxes are made", o.returncode == 0, (o.stdout + o.stderr)[-2000:])

SAMPLER = """() => { const log = window.samples = []; window.sampling = true; let last = ''
  const tick = () => { if (!window.sampling) return
    const on = document.querySelector('.takes .take.on'), bar = document.querySelector('.take-prompt-bar'), panel = document.querySelector('[data-detail-section="enhanced-prompt"]'), info = document.querySelector('[data-take-details]')
    const now = { take: on?.getAttribute('data-take') ?? on?.getAttribute('data-take-number') ?? null, label: document.querySelector('.focus-version-label')?.textContent ?? null, text: bar?.querySelector('.take-prompt-original-text')?.textContent?.slice(0, 60) ?? null, pending: bar?.classList.contains('is-pending') ?? null, toggle: Boolean(document.querySelector('[data-expanded-prompt-toggle]')), panel: panel ? (panel.querySelector('.is-enhanced')?.textContent ?? panel.innerText).slice(0, 40) : null, h: info ? Math.round(info.getBoundingClientRect().height) : 0 }
    const key = JSON.stringify(now); if (key !== last) { log.push({ at: Math.round(performance.now()), ...now }); last = key }
    requestAnimationFrame(tick) }
  tick() }"""

class Page:
    def __init__(s, pw, tag="p", **more):
        s.tag, s.bad, s.n = tag, [], 0
        s.b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"])
        s.ctx = s.b.new_context(viewport=dict(width=1440, height=900), permissions=["clipboard-read", "clipboard-write"], **more); s.page = page = s.ctx.new_page(); page.set_default_timeout(15000)
        page.on("console", lambda m: m.type in ("error", "warning") and s.bad.append(f"console {m.type}: {m.text[:300]} {(m.location or {}).get('url', '')}")); page.on("pageerror", lambda e: s.bad.append(f"page: {e}"[:400]))
        page.on("response", lambda r: r.status >= 400 and s.bad.append(f"{r.status} {r.request.method} {r.url}"))
        s.asked, s.answer = [], None
        # As web/journeys/rewrite-drawer.ts: no machine here writes a rewrite, so the page's own asking for one is answered by saving one on the box.
        page.route(re.compile(r"/v1/projects/[^/]+/focus"), lambda r: r.fulfill(status=204)); page.route(re.compile(r"/v1/projects/[^/]+/assets/[^/]+/enhance$"), s.enhance)
    def enhance(s, route):
        s.asked.append(route.request.url)
        if s.answer: s.later = route.request.url
        route.fulfill(json={"status": "enhanced"})
    def shot(s, name, settle=350): s.page.wait_for_timeout(settle); s.n += 1; s.page.screenshot(path=str(KEEP / f"{s.tag}-{s.n:02}-{name}.png"))
    def ready(s):
        s.page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000)
    def open(s):
        url = p.cozy("open", "--json").json()["url"]; s.page.goto(url); s.page.locator(".canvas-root").wait_for(timeout=30000); s.ready(); s.url = s.page.url.split("?")[0].rstrip("/"); say("page:", s.url)
    def fetch(s, method, path, body=None):
        got = s.page.evaluate("async ([m, u, b]) => { const r = await fetch(u, { method: m, headers: b ? { 'content-type': 'application/json' } : {}, body: b ? JSON.stringify(b) : undefined }); return [r.status, await r.text()] }", [method, path, body])
        try: return got[0], json.loads(got[1])
        except Exception: return got[0], got[1]
    def box(s, name): return f"/v1/projects/{s.project}/assets/{name}"
    def click(s, what, **k):
        what.scroll_into_view_if_needed(); at = what.bounding_box(); s.page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2, **k)
    # the view under test
    @property
    def f(s): return s.page.locator("section.focus-viewport")
    @property
    def bar(s): return s.f.locator(".take-prompt-bar")
    @property
    def words(s): return s.f.locator(".take-prompt-original-text")
    @property
    def more(s): return s.f.locator(".take-prompt-more")
    @property
    def whole(s): return s.f.locator('[data-detail-section="whole-prompt"]')
    @property
    def toggle(s): return s.f.locator("[data-expanded-prompt-toggle]")
    @property
    def panel(s): return s.f.locator('[data-detail-section="enhanced-prompt"]')
    def focus(s, name): s.page.goto(f"{s.url}/nodes/{name}"); s.f.wait_for(); s.ready()
    def take(s, n): return s.f.locator(f'.takes .take[data-take="{n}"]')
    def pick(s, n, text=None):
        s.click(s.take(n)); expect(s.take(n)).to_have_class(re.compile(r"\bon\b"))
        if text: expect(s.words).to_have_text(text); expect(s.bar).not_to_have_class(re.compile("is-pending"))
    def clip(s): return s.page.evaluate("() => navigator.clipboard.readText()")
    def clear(s): s.page.evaluate("() => navigator.clipboard.writeText('-')")
    def state(s): return s.page.evaluate("""() => { const c = document.querySelector('.canvas-root').canvasInspection.camera(), t = document.querySelector('.focus-image-transform'); return JSON.stringify({ x: c.x, y: c.y, zoom: c.zoom, picture: t?.getAttribute('style') ?? '', frame: t ? [t.getBoundingClientRect().width, t.getBoundingClientRect().height].map(Math.round) : null, scroll: [window.scrollX, window.scrollY] }) }""")
    def clean(s, what):
        errors = [b for b in s.bad if not b.startswith("console warning")]; warned = [b for b in s.bad if b.startswith("console warning")]
        check(f"{what}: no console error, no 4xx, no 5xx", not errors, "\n".join(errors)); warned and say("  warnings:", len(warned), sorted(set(warned))[:4]); s.bad.clear()

TAKES = {
    "pic": [dict(prompt=LONG, rewrite=rewrite("P1")), dict(prompt=SHORT, rewrite=rewrite("P2", 3)), dict(prompt="No rewrite here: a green door.", rewrite=None), dict(prompt="Rewriting is off: a blue door.", rewrite=rewrite("P4-OFF"), off=True), dict(prompt=MEDIUM, rewrite=rewrite("P5"))],
    "clip": [dict(prompt=SHORT, rewrite=rewrite("C1")), dict(prompt=LONG, rewrite=rewrite("C2")), dict(prompt="No rewrite here: waves on a beach.", rewrite=None)],
}
def original(name, n): return TAKES[name][n - 1]["prompt"].strip()

def hold(g, name, t):
    """The box's prompt, and the rewrite on it as Calcifer saves one: by the basis the box has now."""
    code, said = g.fetch("PATCH", g.box(name), {"fields": {"prompt": t["prompt"], "seed": t.get("seed", 0), "rewriter": "off" if t.get("off") else None, "enhanced": None}}); check(f"{name}: its prompt is saved", code == 200, said)
    if t["rewrite"]:
        got = g.fetch("GET", g.box(name))[1]; basis = (got.get("asset") or {}).get("basis") or got.get("basis")
        code, said = g.fetch("PATCH", g.box(name), {"fields": {"enhanced": {TOOL[name]: {"prompt": t["rewrite"], "active": True, "basis": basis, "rewriter": "qwen4", "rewriter_label": "Qwen 3.6"}}}}); check(f"{name}: its rewrite is saved (basis {str(basis)[:12]})", code == 200 and basis, said)

def rendered(g):
    applied("".join(f"{n}:\n  kind: {'image' if n == 'pic' else 'video'}\n  {TOOL[n]}:\n    prompt: \"x\"\n" for n in TAKES) + f"brought:\n  kind: image\n  takes:\n    - file: {T}/file.png\n")
    for name, takes in TAKES.items():
        for i, t in enumerate(takes):
            t["seed"] = i; hold(g, name, t); more = [] if t["rewrite"] else ["--no-enhance"]
            o = p.cozy("render", name, "--on", "local", *more, "--json", timeout=180); check(f"{name}.{i + 1}: renders here", o.code == 0, o)
            code, got = g.fetch("GET", f"/v1/projects/{g.project}/nodes?names={name}.{i + 1}&full=true"); text = json.dumps(got)
            want = json.dumps((t["rewrite"] or "Rewrite none")[:30])[1:-1]; say("  recorded:", text[:200] if i else text[:1800])
            check(f"{name}.{i + 1}: Calcifer recorded {'its rewrite' if t['rewrite'] else 'no rewrite'} with the take", (want in text) == bool(t["rewrite"]), text[:3000])

def basics(g, name, n):
    where = f"{name} take {n}"; page = g.page; g.focus(name); g.pick(n, original(name, n)); t = TAKES[name][n - 1]
    check(f"{where}: the original shows under it, the rewrite is closed", g.panel.count() == 0 and g.toggle.get_attribute("aria-expanded") == "false" and "Original prompt" in g.bar.inner_text(), g.bar.inner_text()); g.shot(f"{name}{n}-closed")
    g.click(g.toggle); expect(g.panel).to_be_visible(); check(f"{where}: opened by a click, it is the whole rewrite and says who wrote it", t["rewrite"] in g.panel.inner_text() and "Qwen 3.6" in g.panel.inner_text(), g.panel.inner_text()[:300]); g.shot(f"{name}{n}-open")
    g.clear(); g.click(g.panel.get_by_role("button", name="Copy expanded prompt")); page.wait_for_timeout(150); check(f"{where}: Copy takes the whole rewrite", g.clip() == t["rewrite"], g.clip()[:200]); g.shot(f"{name}{n}-copied", 0); check(f"{where}: copying leaves it open", g.panel.count() == 1)
    g.clear(); g.click(g.bar.get_by_role("button", name=re.compile("original prompt", re.I)).first); page.wait_for_timeout(150); check(f"{where}: Copy takes the whole original", g.clip().strip() == t["prompt"].strip(), g.clip()[:200])
    page.keyboard.press("Escape"); expect(g.panel).to_have_count(0); check(f"{where}: Escape closes the rewrite, and Focus stays", g.f.count() == 1 and g.bar.is_visible()); g.shot(f"{name}{n}-escaped")
    g.click(g.toggle); expect(g.panel).to_be_visible(); g.click(g.toggle); expect(g.panel).to_have_count(0); g.click(g.toggle); expect(g.panel).to_be_visible(); g.click(g.panel.get_by_role("button", name="Close expanded prompt")); expect(g.panel).to_have_count(0); check(f"{where}: its button and its cross close it too", g.f.count() == 1)
    # outside, three places: beside the picture, on the picture, on the heading
    for spot, at in {"beside the picture": """() => { const v = document.querySelector('.focus-viewer').getBoundingClientRect(); return [v.left + 6, v.top + 6] }""", "on the picture": """() => { const v = document.querySelector('.focus-frame').getBoundingClientRect(); return [v.left + 8, v.top + 8] }""", "on the heading": """() => { const v = document.querySelector('.focus-heading').getBoundingClientRect(); return [v.left + v.width * 0.6, v.top + v.height / 2] }"""}.items():
        g.click(g.toggle); expect(g.panel).to_be_visible(); x, y = page.evaluate(at); hit = page.evaluate("([x, y]) => { const e = document.elementFromPoint(x, y); return `${e.tagName}.${e.className}` }", [x, y]); page.mouse.click(x, y); page.wait_for_timeout(200)
        check(f"{where}: a click {spot} ({hit[:60]}) closes it, and Focus stays", g.panel.count() == 0 and g.f.count() == 1 and g.bar.count() == 1, (g.panel.count(), g.f.count(), page.url))
        if g.f.count() == 0 or g.bar.count() == 0: g.shot(f"{name}{n}-outside-broke"); g.focus(name); g.pick(n, original(name, n))
    # the keyboard alone
    g.toggle.focus(); page.keyboard.press("Enter"); expect(g.panel).to_be_visible(); page.keyboard.press("Escape"); expect(g.panel).to_have_count(0); check(f"{where}: opened with Enter and closed with Escape", g.f.count() == 1); ring = page.evaluate("() => document.activeElement?.getAttribute('data-expanded-prompt-toggle')"); check(f"{where}: the keyboard is still on its button", ring == "true", page.evaluate("() => document.activeElement?.outerHTML?.slice(0, 200)"))
    page.keyboard.press("Escape"); page.wait_for_timeout(700); check(f"{where}: Escape again leaves Focus, as ever", g.f.count() == 0, page.url); g.clean(where)

def long_original(g, name, n):
    where = f"{name} take {n}, a long original"; page = g.page; g.focus(name); g.pick(n, original(name, n)); measure = "() => { const e = document.querySelector('.take-prompt-original-text'); return [e.clientHeight, e.scrollHeight, Math.round(e.getBoundingClientRect().height)] }"
    check(f"{where}: cut to two lines with Show more", g.more.inner_text() == "Show more", g.bar.inner_text()[:200]); low = page.evaluate(measure); say("  heights:", low)
    page.wait_for_timeout(700); before = page.evaluate(RECTS)["media"]; g.click(g.more); expect(g.more).to_have_text("Show less"); expect(g.whole).to_be_visible(); page.wait_for_timeout(400); check(f"{where}: Show more shows it whole", TAKES[name][n - 1]["prompt"].strip() in g.whole.inner_text()); check(f"{where}: and the picture keeps its size and place", page.evaluate(RECTS)["media"] == before, (before, page.evaluate(RECTS)["media"])); g.shot(f"{name}{n}-more")
    end = page.evaluate("""() => { const e = document.querySelector('[data-detail-section="whole-prompt"] .take-details-prompt'); e.scrollTop = e.scrollHeight; return e.scrollTop + e.clientHeight >= e.scrollHeight - 1 }"""); check(f"{where}: its end can be reached", end); g.shot(f"{name}{n}-more-end")
    for width in (1000, 800, 1440):
        page.set_viewport_size(dict(width=width, height=900)); page.wait_for_timeout(300); check(f"{where}: {width} wide, still open with Show less", g.more.inner_text() == "Show less"); g.shot(f"{name}{n}-more-{width}")
    g.click(g.more); expect(g.more).to_have_text("Show more"); back = page.evaluate(measure); check(f"{where}: Show less closes it", back[2] == low[2] and g.whole.count() == 0, (low, back)); g.shot(f"{name}{n}-less")
    page.keyboard.press("Escape"); g.clean(where)

def narrower(g):
    where = "a middling original as the window changes"; page = g.page; page.set_viewport_size(dict(width=1800, height=900)); g.focus("pic"); g.pick(5, original("pic", 5)); seen = {}
    for width in (1800, 1440, 1280, 1000, 800, 600, 1000, 1440, 1800):
        page.set_viewport_size(dict(width=width, height=900)); page.wait_for_timeout(350); cut = page.evaluate("() => { const e = document.querySelector('.take-prompt-original-text'); return e.scrollHeight > e.clientHeight + 1 }"); has = g.more.count() == 1; seen.setdefault(width, set()).add(has)
        check(f"{where}: {width} wide, Show more is there just when words are cut off ({'cut' if cut else 'whole'})", cut == has, (cut, has)); g.shot(f"narrow-{width}")
    check(f"{where}: both were seen", {True, False} <= set().union(*seen.values()), seen); page.set_viewport_size(dict(width=1440, height=900)); g.clean(where)

def arrows(g, name, slow=0):
    """`slow`: each answer about a take comes that many ms late, as on a busy computer."""
    if slow: g.page.route(re.compile(r"/nodes\?names="), lambda r: (g.page.wait_for_timeout(slow), r.continue_()))
    try: walked(g, name, slow)
    finally:
        if slow: g.page.unroute(re.compile(r"/nodes\?names="))

def walked(g, name, slow):
    where = f"{name}, from take to take{f', answers {slow} ms late' if slow else ''}"; page = g.page; page.set_viewport_size(dict(width=1440, height=900)); g.focus(name); last = len(TAKES[name]); g.pick(last, original(name, last)); page.mouse.move(5, 5)
    saved = p.cozy("get", name).out; older, newer = "ArrowLeft", "ArrowRight"; held = json.dumps(g.fetch("GET", g.box(name))[1].get("asset", {}).get("fields"), sort_keys=True); page.evaluate(SAMPLER); order = [*range(last - 1, 0, -1), *range(2, last + 1)]; came = last
    for n in order:
        t, had = TAKES[name][n - 1], TAKES[name][came - 1]
        if had["rewrite"] and not had.get("off"): g.click(g.toggle); expect(g.panel).to_be_visible()
        page.keyboard.press(older if n < came else newer); expect(g.take(n)).to_have_class(re.compile(r"\bon\b")); expect(g.words).to_have_text(original(name, n)); expect(g.panel).to_have_count(0)
        opens = bool(t["rewrite"]) and not t.get("off"); check(f"{where}: {came} to {n}: closed, the right prompt, {'a rewrite to open' if opens else 'and no rewrite'}", (g.toggle.count() == 1) == opens and g.panel.count() == 0, g.bar.inner_text()[:200])
        if opens: g.click(g.toggle); check(f"{where}: {came} to {n}: opened, it is take {n}'s rewrite", t["rewrite"] in g.panel.inner_text(), g.panel.inner_text()[:200]); g.click(g.toggle)
        came = n
    g.shot(f"{name}-arrows-end")
    if slow:
        n = last - 1 if name == "clip" else 2; g.focus(name); g.pick(n + 1, original(name, n + 1)); g.clear(); page.keyboard.press(older); page.wait_for_timeout(120); say("  120 ms after the arrow:", page.evaluate("() => { const b = document.querySelector('.take-prompt-bar'); return b && [document.querySelector('.focus-version-label')?.textContent, b.className, getComputedStyle(b).opacity, b.innerText.slice(0, 90)] }")); g.shot(f"{name}-loading", 0); g.page.wait_for_timeout(1500); page.evaluate(SAMPLER); g.pick(last, original(name, last)); came = last
    # fast, back and forth, with one open
    if TAKES[name][came - 1]["rewrite"]: g.click(g.toggle)
    for key in [older] * (last - 1) + [newer] * (last - 1): page.keyboard.press(key); page.wait_for_timeout(60)
    page.wait_for_timeout(800); log = page.evaluate("() => { window.sampling = false; return window.samples }"); wrong = []; heights = {}
    for a, b in zip(log, log[1:] + [None]):
        n = a["take"]
        if n is None or not str(n).isdigit() or int(n) > last: continue
        n = int(n); lasts = (b["at"] - a["at"]) if b else 0; good = original(name, n)[:60]
        if a["text"] is not None and a["text"] != good: wrong.append((n, a["text"][:24], "dimmed" if a["pending"] else "NOT dimmed", f"{lasts} ms"))
        if a["panel"] and not a["panel"].startswith((TAKES[name][n - 1]["rewrite"] or "-")[:12]): wrong.append((n, "panel:", a["panel"][:24], f"{lasts} ms"))
        heights.setdefault(n, []).append(a["h"])
    say("  other takes' words while one is loading:", wrong); check(f"{where}: no other take's prompt is shown as this one's", not [w for w in wrong if "NOT dimmed" in w or "panel:" in w], wrong)
    check(f"{where}: walking them changed nothing of the draft", p.cozy("get", name).out == saved and json.dumps(g.fetch("GET", g.box(name))[1].get("asset", {}).get("fields"), sort_keys=True) == held, saved[:1500]); g.clean(where)

def without(g):
    page = g.page; page.set_viewport_size(dict(width=1440, height=900))
    for name, n, what in (("pic", 3, "no rewrite"), ("pic", 4, "rewriting off"), ("clip", 3, "no rewrite")):
        g.focus(name); g.pick(n, original(name, n)); told = g.f.locator("[data-take-details]").inner_text(); say("  says:", told.replace("\n", " | ")); check(f"{name} take {n}, {what}: its prompt, and nothing of a rewrite", g.toggle.count() == 0 and g.panel.count() == 0 and "Expanded" not in told and "Rewrite" not in told and "Original" not in told, told); g.shot(f"{name}{n}-without")
        g.click(g.f.locator(".take-details-info-toggle")); g.shot(f"{name}{n}-details"); say("  details:", g.f.locator(".take-details-panel").inner_text().replace("\n", " | ")[:300]); page.keyboard.press("Escape"); expect(g.f.locator(".take-details-panel")).to_have_count(0)
    g.focus("brought"); page.wait_for_timeout(1500); check("a file brought in: no prompt bar and no empty box", g.bar.count() == 0 and g.toggle.count() == 0, page.evaluate(RECTS)); g.shot("brought"); g.clean("without a rewrite")

def scrolled(g, name, n):
    where = f"{name} take {n}, wheel and text"; page = g.page; page.set_viewport_size(dict(width=1440, height=900)); g.focus(name); g.pick(n, original(name, n)); page.wait_for_timeout(500); rest = g.state(); say("  at rest:", rest)
    def over(what): at = what.bounding_box(); page.mouse.move(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    top = lambda sel: page.evaluate("(s) => document.querySelector(s).scrollTop", sel); BODY = '[data-detail-section="enhanced-prompt"] .is-enhanced'
    over(g.bar); page.mouse.wheel(0, 240); page.wait_for_timeout(250); check(f"{where}: the wheel over the closed bar moves nothing", g.state() == rest, (rest, g.state()))
    g.click(g.toggle); expect(g.panel).to_be_visible(); open_at = g.state(); over(g.panel.locator(".is-enhanced")); page.wait_for_timeout(300); a = b = top(BODY)
    # Chrome itself sometimes misses the wheel's first notch over what has just opened, on the page before this too.
    for notch in range(1, 4):
        if b == a: page.mouse.wheel(0, 120); page.wait_for_timeout(300); b = top(BODY); took = notch
    say("  the wheel's notch that scrolled:", took); say("  text scrolled:", a, b, page.evaluate("(s) => { const e = document.querySelector(s); return [e.clientHeight, e.scrollHeight] }", BODY)); check(f"{where}: the wheel over the rewrite scrolls it", b > a, (a, b)); g.shot(f"{name}{n}-wheeled")
    for _ in range(12): page.mouse.wheel(0, 300); page.wait_for_timeout(30)
    page.wait_for_timeout(300); check(f"{where}: also past its end, the canvas and the picture stay", g.state() == open_at, (open_at, g.state())); check(f"{where}: its last words can be read", page.evaluate("(s) => { const e = document.querySelector(s); return e.scrollTop + e.clientHeight >= e.scrollHeight - 2 }", BODY)); g.shot(f"{name}{n}-wheeled-end")
    for _ in range(12): page.mouse.wheel(0, -300); page.wait_for_timeout(30)
    page.wait_for_timeout(300); check(f"{where}: and past its start", g.state() == open_at and top(BODY) == 0, (open_at, g.state()))
    # select words: a drag inside the text, then one that ends outside it
    r = page.evaluate("(s) => { const e = document.querySelector(s).getBoundingClientRect(); return [e.left, e.top, e.width, e.height] }", BODY); picked = "() => String(document.getSelection())"
    page.mouse.move(r[0] + 40, r[1] + 14); page.mouse.down(); page.mouse.move(r[0] + r[2] / 2, r[1] + 60, steps=8); page.mouse.up(); page.wait_for_timeout(200); chosen = page.evaluate(picked); g.shot(f"{name}{n}-selected"); check(f"{where}: dragging selects words of the rewrite; it and Focus stay open", len(chosen) > 20 and g.panel.count() == 1 and g.f.count() == 1, repr(chosen[:200]))
    g.clear(); page.keyboard.press("Control+c"); page.wait_for_timeout(200); check(f"{where}: Ctrl+C copies the selected words", " ".join(g.clip().split()) == " ".join(chosen.split()), (g.clip()[:200], chosen[:200]))
    page.mouse.click(r[0] + r[2] - 30, r[1] + 100); page.wait_for_timeout(150); check(f"{where}: a click into its words lets the choice go, and it stays open", page.evaluate(picked) == "" and g.panel.count() == 1, page.evaluate(picked))
    page.mouse.move(r[0] + 300, r[1] + 100); page.mouse.down(); page.mouse.move(r[0] + 200, r[1] - 120, steps=12); page.mouse.up(); page.wait_for_timeout(250); check(f"{where}: a drag from its words out over the picture chooses words too", len(page.evaluate(picked)) > 20, repr(page.evaluate(picked)[:200])); say("  released outside: panel", g.panel.count(), "focus", g.f.count()); check(f"{where}: a drag let go outside keeps Focus and the take", g.f.count() == 1 and "on" in (g.take(n).get_attribute("class") or ""), page.url); g.shot(f"{name}{n}-selected-outside")
    if g.panel.count(): page.keyboard.press("Escape"); page.wait_for_timeout(150)
    if g.f.count() == 0: g.focus(name); g.pick(n, original(name, n))
    r = g.words.bounding_box(); page.mouse.move(r["x"] + 10, r["y"] + 8); page.mouse.down(); page.mouse.move(r["x"] + 220, r["y"] + 10, steps=6); page.mouse.up(); page.wait_for_timeout(200); chosen = page.evaluate(picked); check(f"{where}: words of the original are selected too, and Focus stays", len(chosen) > 5 and g.f.count() == 1, repr(chosen)); page.mouse.click(r["x"] + 10, r["y"] + 8)
    if g.more.count():
        page.set_viewport_size(dict(width=1280, height=600)); page.wait_for_timeout(500); g.click(g.more); page.wait_for_timeout(300); opened = g.state(); over(g.whole); page.mouse.wheel(0, 90); page.wait_for_timeout(300); say("  original scrolled:", top('[data-detail-section="whole-prompt"] .take-details-prompt')); check(f"{where}: the wheel over the long original scrolls it and moves nothing else", g.state() == opened and (top('[data-detail-section="whole-prompt"] .take-details-prompt') > 0) == page.evaluate("""() => { const e = document.querySelector('[data-detail-section="whole-prompt"] .take-details-prompt'); return e.scrollHeight > e.clientHeight + 1 }"""), (opened, g.state(), top('[data-detail-section="whole-prompt"] .take-details-prompt')))
        for _ in range(10): page.mouse.wheel(0, 300); page.wait_for_timeout(30)
        page.wait_for_timeout(250); check(f"{where}: also past its end", g.state() == opened, (opened, g.state()))
    g.clean(where)

RECTS = """() => { const at = (s) => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return r.width && r.height ? [r.left, r.top, r.right, r.bottom].map(Math.round) : null }
  return { window: [0, 0, innerWidth, innerHeight], frame: at('.focus-frame'), viewer: at('.focus-viewer'), media: at('.focus-frame video') ?? at('.focus-frame img'), controls: at('.tl-transport'), timeline: at('.tl.tl-take'), bar: at('.take-prompt-bar'), details: at('[data-take-details]'), panel: at('.take-details-panel'), bell: at('.notes-bell'), pills: at('.take-details-bar-controls .take-expanded-toggle') ?? at('.take-details-bar-controls .take-details-toggle'), rail: at('.here-side') } }"""
def over(a, b): return bool(a and b and min(a[2], b[2]) - max(a[0], b[0]) > 1 and min(a[3], b[3]) - max(a[1], b[1]) > 1)
def inside(a, w): return a is None or (a[0] >= w[0] - 1 and a[1] >= w[1] - 1 and a[2] <= w[2] + 1 and a[3] <= w[3] + 1)

def small(g, width, height):
    page = g.page; page.set_viewport_size(dict(width=width, height=height))
    for name, n in (("pic", 1), ("pic", 2), ("clip", 1), ("clip", 2)):
        where = f"{width} by {height}, {name} take {n}"; g.focus(name); g.pick(n, original(name, n)); page.wait_for_timeout(600); shut = page.evaluate(RECTS); say(" ", where, shut); g.shot(f"{width}-{name}{n}")
        check(f"{where}: the bar covers neither the picture nor the controls, all in the window", not any(over(shut["bar"], shut[x]) for x in ("media", "controls", "timeline")) and all(inside(shut[x], shut["window"]) for x in ("bar", "media", "controls")), shut); check(f"{where}: the bell covers none of its buttons", not over(shut["bell"], shut["pills"]), (shut["bell"], shut["pills"]))
        for what, opener in (("the whole prompt", g.more), ("the rewrite", g.toggle), ("the details", g.f.locator(".take-details-info-toggle"))):
            if not opener.count(): continue
            g.click(opener); page.wait_for_timeout(400); r = page.evaluate(RECTS); g.shot(f"{width}-{name}{n}-{what.split()[-1]}"); say("   ", what, r["panel"], "picture", r["media"], "controls", r["controls"])
            check(f"{where}, {what} open: the picture keeps its size and place, the bar and the controls too", all(r[x] == shut[x] for x in ("media", "controls", "bar")), (shut, r)); check(f"{where}, {what} open: it lies over the picture, and over neither the controls nor the bar", over(r["panel"], r["media"]) and not any(over(r["panel"], r[x]) for x in ("controls", "timeline", "bar", "bell")) and r["panel"][1] >= r["viewer"][1] and inside(r["panel"], r["window"]), r); check(f"{where}, {what} open: there's room to read", r["panel"][3] - r["panel"][1] >= 60, r["panel"])
            g.click(opener); page.wait_for_timeout(200); check(f"{where}, {what}: pressed again it closes", page.evaluate(RECTS)["panel"] is None)
    g.clean(f"{width} by {height}"); page.set_viewport_size(dict(width=1440, height=900))

def corner(g):
    """The bell and the bar, as the window gets narrow."""
    g.focus("pic"); g.pick(1, original("pic", 1))
    for width in (560, 600, 700, 760, 800, 860, 900, 940, 1000, 1080, 1160, 1280):
        g.page.set_viewport_size(dict(width=width, height=800)); g.page.wait_for_timeout(400); r = g.page.evaluate(RECTS); check(f"{width} wide: the bell covers none of the bar's buttons", not over(r["bell"], r["pills"]), (r["bell"], r["pills"], r["bar"])); say("   ", width, "bell", r["bell"], "first button", r["pills"], "bar", r["bar"]); width in (600, 900, 1000) and g.shot(f"corner-{width}")
    g.page.set_viewport_size(dict(width=1440, height=900)); g.clean("the corner")

def wheels(g):
    """The wheel over a rewrite just opened, at once and a moment later."""
    page = g.page; g.focus("clip"); g.pick(1, original("clip", 1)); page.wait_for_timeout(700); BODY = '[data-detail-section="enhanced-prompt"] .take-details-prompt'
    for after in (0, 50, 300):
        went = []
        for _ in range(12):
            g.click(g.toggle); expect(g.panel).to_be_visible(); at = g.panel.locator(".is-enhanced").bounding_box(); page.mouse.move(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2); page.wait_for_timeout(after); page.mouse.wheel(0, 120); page.wait_for_timeout(300); went.append(page.evaluate("(s) => document.querySelector(s).scrollTop", BODY)); page.keyboard.press("Escape"); expect(g.panel).to_have_count(0)
        say(f"  the wheel {after} ms after it opened:", went)

def watched(g):
    """A film played, stopped and searched while its rewrite lies over it."""
    page = g.page; g.focus("clip"); g.pick(1, original("clip", 1)); page.wait_for_function("() => (document.querySelector('.focus-frame video')?.readyState ?? 0) >= 2"); g.click(g.toggle); expect(g.panel).to_be_visible(); g.click(g.f.get_by_role("button", name="Play", exact=True)); page.wait_for_timeout(1200); a = page.evaluate(VIDEO); g.click(g.f.get_by_role("button", name="Pause", exact=True)); page.wait_for_timeout(300); b = page.evaluate(VIDEO); at = g.f.locator(".tl-scrub").bounding_box(); page.mouse.click(at["x"] + at["width"] * 0.7, at["y"] + at["height"] / 2); page.wait_for_timeout(700); c = page.evaluate(VIDEO)
    check("a film plays, stops and is searched with its rewrite open, which stays open", a["at"] > 0.3 and not a["paused"] and b["paused"] and c["at"] > 10 and g.panel.count() == 1, (a, b, c, g.panel.count())); g.shot("watched"); page.keyboard.press("Escape"); expect(g.panel).to_have_count(0); g.clean("watched")

VIDEO = "() => { const v = document.querySelector('.focus-frame video'); return v && { at: v.currentTime, paused: v.paused, ready: v.readyState, poster: v.poster, size: [v.videoWidth, v.videoHeight], id: v.dataset.probe ?? null, pictures: [...document.querySelectorAll('.focus-frame img')].filter((e) => e.getBoundingClientRect().width > 40).map((e) => e.src.slice(-60)) } }"
def plays(g, width, height):
    where = f"a playing video, {width} by {height}"; page = g.page; page.set_viewport_size(dict(width=width, height=height)); g.focus("clip"); g.pick(1, original("clip", 1)); page.wait_for_function("() => (document.querySelector('.focus-frame video')?.readyState ?? 0) >= 2", timeout=20000); say("  at rest:", page.evaluate(VIDEO))
    page.evaluate("""() => { const v = document.querySelector('.focus-frame video'); v.dataset.probe = 'one'; window.stills = []; window.halts = []; for (const k of ['pause', 'emptied', 'waiting', 'error']) v.addEventListener(k, () => window.halts.push([k, v.currentTime]))
      const look = () => { const seen = [...document.querySelectorAll('.focus-frame img, .focus-viewer img')].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 40 && getComputedStyle(e).visibility !== 'hidden' }); if (seen.length) window.stills.push(seen.map((e) => e.src.slice(-60))); if (!document.querySelector('.focus-frame video')) window.stills.push('no video'); window.looking = requestAnimationFrame(look) }; look() }""")
    g.click(g.f.get_by_role("button", name="Play", exact=True)); page.wait_for_timeout(1200); a = page.evaluate(VIDEO); check(f"{where}: it plays", a["at"] > 0.3 and not a["paused"], a); g.shot(f"plays-{width}-closed", 0)
    g.click(g.toggle); expect(g.panel).to_be_visible(); page.wait_for_timeout(900); b = page.evaluate(VIDEO); g.shot(f"plays-{width}-open", 0); at = g.panel.locator(".is-enhanced").bounding_box(); page.mouse.move(at["x"] + 50, at["y"] + 40); page.mouse.wheel(0, 200); page.wait_for_timeout(500); g.click(g.panel.get_by_role("button", name="Copy expanded prompt")); page.wait_for_timeout(300); c = page.evaluate(VIDEO); g.click(g.panel.get_by_role("button", name="Close expanded prompt")); page.wait_for_timeout(500); d2 = page.evaluate(VIDEO); page.keyboard.press("Escape") if g.panel.count() else None
    if g.more.count(): g.click(g.more); page.wait_for_timeout(300)
    check(f"{where}: it plays on while the rewrite opens, scrolls, is copied and closes", a["at"] < b["at"] < c["at"] < d2["at"] and not d2["paused"] and d2["id"] == "one", (a, b, c, d2)); halts, stills = page.evaluate("() => { cancelAnimationFrame(window.looking); return [window.halts, window.stills] }"); check(f"{where}: no still picture of it shows, in any frame (cl-1214)", not stills and not d2["poster"], stills[:5]); check(f"{where}: it never stopped", not halts, halts)
    g.click(g.f.get_by_role("button", name="Pause", exact=True)); page.wait_for_timeout(200); check(f"{where}: Pause is not covered", page.evaluate(VIDEO)["paused"]); at = g.f.locator(".tl-scrub").bounding_box(); page.mouse.click(at["x"] + at["width"] * 0.7, at["y"] + at["height"] / 2); page.wait_for_timeout(500); e = page.evaluate(VIDEO); check(f"{where}: the scrubber is not covered", 10 < e["at"] < 18, e); g.shot(f"plays-{width}-scrubbed"); g.clean(where)

def sizes(g):
    """How big the picture and the film are, to set beside a build from before."""
    for w, h_ in ((1280, 720), (1440, 900), (1920, 1080)):
        g.page.set_viewport_size(dict(width=w, height=h_))
        for name, n in (("pic", 1), ("pic", 2), ("clip", 1), ("clip", 2), ("clip", 3)):
            g.focus(name); g.pick(n); g.page.wait_for_timeout(900); r = g.page.evaluate(RECTS); m = r["media"]; say(f"  SIZE {w}x{h_} {name}.{n}: {m[2] - m[0]}x{m[3] - m[1]}, details {r['details']}"); (w, name, n) in ((1280, "clip", 1), (1280, "clip", 2)) and g.shot(f"size-{w}-{name}{n}")
    g.page.set_viewport_size(dict(width=1440, height=900))

def spaced(g):
    """Space plays and pauses a film: also after its rewrite was opened with the mouse?"""
    page = g.page; g.focus("clip"); g.pick(1, original("clip", 1)); page.wait_for_function("() => (document.querySelector('.focus-frame video')?.readyState ?? 0) >= 2"); page.keyboard.press("Space"); page.wait_for_timeout(700); say("  Space, nothing opened:", page.evaluate(VIDEO)); g.click(g.toggle); page.wait_for_timeout(200); page.keyboard.press("Space"); page.wait_for_timeout(400); say("  the rewrite opened by a click, then Space: panel", g.panel.count(), page.evaluate(VIDEO)); g.shot("space")
    if g.panel.count() == 0: g.click(g.toggle)
    g.click(g.panel.locator(".is-enhanced")); page.keyboard.press("Space"); page.wait_for_timeout(400); say("  a click into its text, then Space: panel", g.panel.count(), page.evaluate(VIDEO)); page.keyboard.press("Escape"); g.clean("Space")

def by_hand(g):
    """The whole way: a prompt typed, Render pressed, the take landing on the page."""
    page = g.page; page.set_viewport_size(dict(width=1440, height=900)); g.focus("pic"); g.click(g.f.get_by_role("button", name="New Take")); field = g.f.locator('[contenteditable][data-field="prompt"]'); field.wait_for(); g.click(field); page.keyboard.press("Control+a"); page.keyboard.type("A tin robot waters the roses.", delay=12); page.wait_for_timeout(2500); g.shot("typed")
    t = dict(prompt="A tin robot waters the roses.", rewrite=rewrite("HAND")); got = g.fetch("GET", g.box("pic"))[1]; say("  the box after typing:", json.dumps(got)[:900]); basis = (got.get("asset") or {}).get("basis") or got.get("basis")
    code, said = g.fetch("PATCH", g.box("pic"), {"fields": {"rewriter": None, "enhanced": {TOOL["pic"]: {"prompt": t["rewrite"], "active": True, "basis": basis, "rewriter": "qwen4", "rewriter_label": "Qwen 3.6"}}}}); check("by hand: the rewrite is saved", code == 200, said); page.wait_for_timeout(600); g.shot("typed-rewritten")
    n = len(TAKES["pic"]) + 1; page.evaluate(SAMPLER); g.click(g.f.get_by_role("button", name="Render", exact=True).first); page.wait_for_timeout(300); g.shot("render-pressed", 0); g.take(n).wait_for(timeout=60000)
    page.wait_for_timeout(1500); g.shot("landed"); say("  what the page showed:", json.dumps(page.evaluate("() => { window.sampling = false; return window.samples }"))[:2500])
    if g.words.count() == 0: say("  the take that landed isn't shown by itself; picking it"); g.pick(n)
    expect(g.words).to_have_text(t["prompt"]); check("by hand: once it lands, its prompt is under it and its rewrite can be opened", g.toggle.count() == 1 and g.panel.count() == 0, g.f.inner_text()[:600]); g.click(g.toggle); check("by hand: it is the rewrite it was rendered from", t["rewrite"] in g.panel.inner_text(), g.panel.inner_text()[:200]); g.shot("landed-open"); page.keyboard.press("Escape"); g.clean("by hand")

STEPS = os.environ.get("STEPS", "").replace("+", " ").split()
with sync_playwright() as pw:
    g = Page(pw); g.open(); g.project = re.search(r"/v1/projects/([^/?]+)", " ".join(g.page.evaluate("() => performance.getEntriesByType('resource').map((e) => e.name)"))).group(1); say("project:", g.project)
    o = g.fetch("POST", "/v1/packages/install", {"package": "journeys/pic", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}); check("the package installs", o[0] < 300, o)
    g.bad.clear(); rendered(g); g.page.reload(); g.ready(); g.clean("making the takes")
    steps = {"basics-pic": lambda: basics(g, "pic", 2), "basics-pic-long": lambda: basics(g, "pic", 1), "basics-clip": lambda: basics(g, "clip", 1), "long-pic": lambda: long_original(g, "pic", 1), "long-clip": lambda: long_original(g, "clip", 2), "narrower": lambda: narrower(g), "arrows-pic": lambda: arrows(g, "pic"), "arrows-clip": lambda: arrows(g, "clip"), "slow-pic": lambda: arrows(g, "pic", 500), "slow-clip": lambda: arrows(g, "clip", 500), "sizes": lambda: sizes(g), "spaced": lambda: spaced(g), "without": lambda: without(g), "scrolled-pic": lambda: scrolled(g, "pic", 1), "scrolled-clip": lambda: scrolled(g, "clip", 1), "small": lambda: small(g, 1280, 720), "middling": lambda: small(g, 1000, 700), "big": lambda: small(g, 1920, 1080), "corner": lambda: corner(g), "watched": lambda: watched(g), "wheels": lambda: wheels(g), "plays-small": lambda: plays(g, 1280, 720), "plays": lambda: plays(g, 1440, 900), "by-hand": lambda: by_hand(g)}
    for name, step in steps.items():
        if STEPS and name not in STEPS: continue
        say(f"==== {name}")
        try: step()
        except Exception as e:
            try: g.shot(f"broke-{name}"); body = g.page.inner_text("body")[:1500]
            except Exception as x: body = str(x)
            check(f"{name}: got to the end", False, f"{type(e).__name__}: {e}\n{g.page.url}\n{body}\n{g.bad}"); g.bad.clear(); g.page.set_viewport_size(dict(width=1440, height=900))
    say("the page asked for a rewrite", len(g.asked), "times")
    dark = Page(pw, "dark"); dark.open(); dark.project = g.project; check("the page is set to dark", dark.fetch("PUT", "/v1/appearance", {"theme": "dark"})[0] == 200); dark.page.reload(); dark.ready(); dark.page.wait_for_function("() => document.documentElement.dataset.theme === 'dark'")
    try: dark.focus("pic"); dark.pick(1, original("pic", 1)); dark.shot("pic1"); dark.click(dark.toggle); dark.shot("pic1-open"); dark.focus("clip"); dark.pick(1, original("clip", 1)); dark.click(dark.toggle); dark.shot("clip1-open"); dark.focus("pic"); dark.pick(4, original("pic", 4)); dark.shot("pic4"); dark.clean("dark")
    except Exception as e: dark.shot("broke"); check("dark: got to the end", False, e)
    g.b.close(); dark.b.close()
finish()
