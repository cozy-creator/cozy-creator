"""cl-1637: what the page says when a disk refuses a write. A file put in through the page is refused by a disk that really fails (device-mapper). A render really fails too, but for another reason (its package only traps): a stand-in gives it this one on the way to the page."""
import json
from refuse import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); URL = {}
WHY = "This machine's disk failed (sync /root/.cozy/store/tmp/partial-" + "e15fd610" * 8 + ": Input/output error (os error 5))."
FAILURE = {"kind": "internal", "code": "machine_disk_failed", "message": WHY}
STAND_IN = """(() => { const failure = %s
const change = (o) => { if (Array.isArray(o)) o.forEach(change); else if (o && typeof o === 'object') {
  if (o.failure?.code) o.failure = failure
  Object.values(o).forEach(change) } return o }
const parse = JSON.parse, json = Response.prototype.json; JSON.parse = (text, with_) => change(parse(text, with_)); Response.prototype.json = async function () { return change(await json.call(this)) } })()""" % json.dumps(FAILURE)
class Going: # `refuse` stops with it
    def __init__(s, page): s.page = page
    def poll(s): s.page.wait_for_timeout(1); return 1 if bad else None
def visible(page, words, ms=60000):
    try: page.get_by_text(words).first.wait_for(state="visible", timeout=ms); return True
    except Exception as e: say("  not seen:", words, str(e)[:200]); return False
def texts(page): return page.evaluate("() => [...document.querySelectorAll('[class*=note], [class*=toast], [role=alert], [role=status], .failed-take-panel')].map((e) => e.innerText.trim()).filter(Boolean).slice(0, 12)")

pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); h, disk, p, root = project("mine", "web", "plain"); errors, bad = [], []
import wasmtime
d = T / "trap"; d.mkdir(); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "one.wat").read_text().replace("(loop $digits", "(unreachable) (loop $digits", 1))))
(d / "cozy.toml").write_text('[package]\nname = "journeys/trap"\nversion = "0.1.0"\nsummary = "Only fails"\n\n[[functions]]\nname = "trap"\naccelerator = false\ntool = { label = "Trap" }\n[functions.request]\nfields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]\n[functions.result]\nfields = [{ name = "f0", type = { asset = "video" } }]\n')
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
page = chrome.new_page(viewport={"width": 1440, "height": 900}); page.add_init_script(STAND_IN)
page.on("console", lambda m: m.type == "error" and errors.append(m.text[:300])); page.on("pageerror", lambda e: errors.append("PAGE " + str(e)[:300])); page.on("response", lambda r: r.status >= 500 and bad.append((r.status, r.request.method, r.url[-90:])))
page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(6000); page.screenshot(path=str(SHOTS / "0-open.png")); check("the page opens without an error", not errors and not bad, (errors, bad))
o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", {"package": "journeys/trap", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}); check("it installs", o[0] < 300, o)
o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input='pic:\n  kind: video\n  journeys/trap/trap:\n    prompt: "1"\n', text=True, capture_output=True); check("the box pic is made", o.returncode == 0, o.stdout + o.stderr); page.wait_for_timeout(1500)

# A file put in through the page, on a disk that fails
src = T / "voice.wav"; size = 200 << 20
with open(src, "wb") as f:
    f.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
    for _ in range(size >> 20): f.write(os.urandom(1 << 20))
known = {str(f) for f in walk(root, lambda f: True)}; page.set_input_files("input.picker", str(src)); refused, on, off = refuse(disk, Going(page), lambda: middle(root, known, 100 << 20), late=60); say(f"a file put in: the disk refused from {on} to {off} s, {refused} lines of the kernel")
seen = visible(page, "disk failed"); page.wait_for_timeout(500); page.screenshot(path=str(SHOTS / "1-a-file-the-disk-refused.png")); said = texts(page); say("  the page says:", said); say("  5xx:", bad, "console:", errors)
check("a write was refused", refused); check("the page says that this computer's disk failed", seen and any("this computer's disk failed" in s for s in said), said); check("nothing of the file is left", not [f for f in walk(root, lambda f: str(f) not in known and f.stat().st_size >= 1 << 20)], ""); check("no other error", all(s == 500 for s, *_ in bad) and all("500" in e for e in errors), (errors, bad)); page.wait_for_timeout(9000); errors.clear(); bad.clear()
try: page.get_by_role("button", name=re.compile("notification|note", re.I)).first.click(timeout=3000); page.wait_for_timeout(700); page.screenshot(path=str(SHOTS / "1b-the-closed-notes.png")); say("  the notes list says:", texts(page)); page.keyboard.press("Escape")
except Exception as e: say("  no list of notes:", str(e)[:160])

# A render that failed as the machine's disk refused its model: the stand-in
q = h.popen("render", "pic", "--on", "local", "--json", cwd=p.dir)
seen = visible(page, "pic didn't render", 60000); page.wait_for_timeout(300); page.screenshot(path=str(SHOTS / "2-a-render-the-disk-refused.png")); said = texts(page); say("  the page says:", said); check("a failed render says that the machine's disk failed", seen and any("pic didn't render — the machine's disk failed." in s for s in said), said)
for button in page.locator("[class*=note] button, [class*=toast] button").all():
    say("  button:", (button.inner_text() or button.get_attribute("aria-label") or "")[:60])
try: page.get_by_role("button", name=re.compile("^View v")).first.click(timeout=3000)
except Exception as e: say("  no View:", str(e)[:120])
page.wait_for_timeout(1500); page.screenshot(path=str(SHOTS / "3-its-take.png")); panel = page.locator(".failed-take-panel"); say("  the take:", panel.first.inner_text() if panel.count() else "no panel"); check("the take says it too", panel.count() and "the machine's disk failed" in panel.first.inner_text(), "")
asked = []
def refuse_it(route):
    if route.request.method == "POST": asked.append(route.request.url[-90:]); return route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": FAILURE}))
    route.continue_()
page.route(re.compile(r"/v1/projects/.*(render|runs|takes)"), refuse_it)
try: page.get_by_role("button", name="Retry").first.click(timeout=3000)
except Exception as e: say("  no Retry:", str(e)[:120])
page.wait_for_timeout(1500); page.screenshot(path=str(SHOTS / "4-asked-again.png")); said = texts(page); say("  asked:", asked, "the page says:", said); say("  the CLI's render:", str(q.communicate(timeout=60))[-400:]); check("asked again, the notice says it", any("Couldn't render pic — the machine's disk failed." in s for s in said), said)
check("no other error of the page", all("500" in e for e in errors) and len(bad) <= len(asked), (errors, bad)); chrome.close(); pw.stop(); h.kill(); disk.end(); finish()
