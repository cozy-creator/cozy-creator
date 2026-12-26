"""#6022 (cr-619): are the words of a refused H3 run whole in the page? The page and Calcifer are a finished build of the RC, whose page is #6022's. The box is an H3 edit with a clip, in a scratch project; its render really fails here, for want of a GPU or, if that leaves no take, as a package that only traps. A stand-in in the page's fetch gives the failure the code and the sentences that #6022's tests pin down."""
import re, wasmtime
from lib import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True)
SAID = {
    "a-the-card-is-too-small": "This run needs 7.48 GiB of GPU memory (7.32 GiB free, 8.00 GiB is Cozy's limit): use a smaller size, a shorter video or clip, or a larger GPU, such as a rental.",
    "b-the-limit-is-in-the-way": "This run needs 7.48 GiB of GPU memory (7.32 GiB free, 8.00 GiB is Cozy's limit): raise the limit, or use a smaller size, a shorter video or clip, or a larger GPU.",
    "c-no-gpu-can-ever-hold-it": "insufficient GPU memory: it needs 8.06 GiB free, and 8.00 GiB is the most it can get here. Make it smaller or shorter, or use a larger GPU, such as a rental.",
}
STAND_IN = """(() => { const failure = %s
const change = (o) => { if (Array.isArray(o)) o.forEach(change); else if (o && typeof o === 'object') { if (o.failure?.code) o.failure = { ...o.failure, ...failure }; Object.values(o).forEach(change) } return o }
const parse = JSON.parse, json = Response.prototype.json; JSON.parse = (text, with_) => change(parse(text, with_)); Response.prototype.json = async function () { return change(await json.call(this)) } })()"""
# Every element that holds the sentence, and whether anything cuts it: itself or what's around it
WHERE = """(words) => { const flat = (s) => s.replace(/\\s+/g, ' ').trim(), found = []
for (const e of document.querySelectorAll('body *')) { if (!flat(e.innerText ?? '').includes(words) || [...e.children].some((c) => flat(c.innerText ?? '').includes(words))) continue
  const box = e.getBoundingClientRect(), cut = []
  for (let up = e; up && up !== document.body; up = up.parentElement) { const s = getComputedStyle(up), b = up.getBoundingClientRect()
    if (up === e && (up.scrollWidth > up.clientWidth + 1 || up.scrollHeight > up.clientHeight + 1) && s.display !== 'inline') cut.push('itself ' + [up.scrollWidth, up.clientWidth, up.scrollHeight, up.clientHeight])
    if ((s.overflowX !== 'visible' && (box.left < b.left - 1 || box.right > b.right + 1)) || (s.overflowY !== 'visible' && (box.top < b.top - 1 || box.bottom > b.bottom + 1))) cut.push(up.className + ' ' + s.overflow) }
  if (box.width) found.push({ on: e.tagName + '.' + e.className, in: e.closest('[class*=note],[class*=toast],.failed-take-panel,[class*=rail]')?.className, box: [box.left, box.top, box.right, box.bottom].map(Math.round), inside: box.left >= 0 && box.top >= 0 && box.right <= innerWidth && box.bottom <= innerHeight, cut }) }
return found }"""
h = Home("home-words", os.environ["COZY_MINE"]); h.start(); p = Project(h, "refused_edit", True); say(h.cozy("--version").out.strip())
clip = T / "clip.mp4"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1344x768:rate=24:duration=5", "-pix_fmt", "yuv420p", str(clip)], check=True)
def apply(text): o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=text, text=True, capture_output=True); return check("applied: " + text.split(":")[0], o.returncode == 0, o.stdout + o.stderr)
apply(f"bridge:\n  kind: video\n  takes:\n    - file: {clip}\n"); apply('shot:\n  kind: video\n  minimax-h3/edit:\n    prompt: "The fox from <bridge> reaches a frozen stream and looks up, the same light and place."\n')
def failed(name): return '"failure"' in json.dumps(p.cozy("get", name, "--json").json() or {}) or '"error": {' in json.dumps(p.cozy("get", name, "--json").json() or {})
name = "shot"; o = p.cozy("render", name, "--on", "local", "--json", timeout=120); say("the H3 edit's own render without a GPU:", o.code, (o.err or o.out)[-600:].strip()); time.sleep(2); real = failed(name); say("it left a failed take:", real, (p.cozy("get", name).out)[-600:])
pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); url = p.cozy("open", "--json").json()["url"]
if not real:
    d = T / "trap"; d.mkdir(); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "one.wat").read_text().replace("(loop $digits", "(unreachable) (loop $digits", 1))))
    (d / "cozy.toml").write_text('[package]\nname = "journeys/trap"\nversion = "0.1.0"\nsummary = "Only fails"\n\n[[functions]]\nname = "trap"\naccelerator = false\ntool = { label = "Trap" }\n[functions.request]\nfields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]\n[functions.result]\nfields = [{ name = "f0", type = { asset = "video" } }]\n')
    o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json"); page = chrome.new_page(); page.goto(url)
    o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", {"package": "journeys/trap", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}); check("it installs", o[0] < 300, o); page.close()
    name = "fox"; apply('fox:\n  kind: video\n  journeys/trap/trap:\n    prompt: "The fox reaches a frozen stream and looks up."\n')
for shot, words in SAID.items():
    errors, bad = [], []; page = chrome.new_page(viewport={"width": 1440, "height": 900}); page.add_init_script(STAND_IN % json.dumps({"code": "device_out_of_memory", "message": words, "cause": None, "remedy": None}))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text[:300])); page.on("pageerror", lambda e: errors.append("PAGE " + str(e)[:300])); page.on("response", lambda r: r.status >= 500 and bad.append((r.status, r.url[-90:])))
    page.goto(url); page.locator(".canvas-root").wait_for(timeout=30000); page.wait_for_timeout(2500)
    o = p.cozy("render", name, "--on", "local", "--json", timeout=120); say(shot, "rendered:", o.code, (o.err or o.out)[-160:].strip())
    try: page.get_by_text(words).first.wait_for(state="visible", timeout=20000)
    except Exception as e: say("  the note isn't there:", str(e)[:160])
    page.wait_for_timeout(400); page.screenshot(path=str(SHOTS / f"{shot}-1-note.png")); say("  the closed note, one line by Paul's rule:", json.dumps(page.evaluate(WHERE, words)))
    page.locator(".note-details-btn").first.click(timeout=4000); page.wait_for_timeout(900); page.screenshot(path=str(SHOTS / f"{shot}-1b-note-opened.png")); note = [n for n in page.evaluate(WHERE, words) if n["on"].startswith("SPAN")]; say("  opened:", json.dumps(note))
    page.goto(f"{url.split('?')[0].rstrip('/')}/nodes/{name}" + ("?" + url.split("?")[1] if "?" in url else "")); page.wait_for_timeout(3000)
    if not page.locator(".failed-take-panel").count():
        try: page.locator("[data-failed-take], [class*=rail] [class*=failed], [class*=take][class*=failed]").first.click(timeout=4000); page.wait_for_timeout(1000)
        except Exception as e: say("  no failed take to click:", str(e)[:200])
    page.screenshot(path=str(SHOTS / f"{shot}-2-take.png")); take = page.evaluate(WHERE, words); say("  the box opened:", json.dumps(take)); panel = page.locator(".failed-take-panel"); say("  its panel:", panel.first.inner_text() if panel.count() else "none")
    page.set_viewport_size({"width": 1024, "height": 700}); page.wait_for_timeout(700); page.screenshot(path=str(SHOTS / f"{shot}-3-take-small-window.png")); small = page.evaluate(WHERE, words)
    check(f"{shot}: the opened note has the whole sentence", note and all(n["inside"] and not n["cut"] for n in note), note); check(f"{shot}: the opened take has it", any("failed-take" in (n["in"] or "") and n["inside"] and not n["cut"] for n in take), take); check(f"{shot}: in a small window too", any("failed-take" in (n["in"] or "") and n["inside"] and not n["cut"] for n in small), small)
    check(f"{shot}: no error in the console and no 5xx", not errors and not bad, (errors, bad)); page.close()
chrome.close(); pw.stop(); h.kill(); say("failed:", FAILS); sys.exit(bool(FAILS))
