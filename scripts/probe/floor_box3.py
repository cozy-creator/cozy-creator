"""cl-1762 in the page, one case more: another render's download is using the space."""
from floor_lib import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); TOOL, QWEN4, OTHER = "qwen-image-2/image", "openuncensored/qwen4-35b-a3b-uncensored", "dreamfast/qwen3-vl-4b-heretic-klein"; errors, bad = [], []
h = Home("home", os.environ["COZY_MINE"]); vol = Vol(T / "disk", 500); h.cozy("config", "set", "machine.store", vol.at / "store"); h.start()
p = Project(h, "harbour", True); p.cozy("machine", "use", "local")
def box(name, more): o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({name: {"kind": "image", **more, TOOL: {"prompt": "a wooden sailing boat leaves the harbour at dawn"}}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-200:])
box("boat", {"rewriter": "off"}); box("pier", {})
pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = chrome.new_page(viewport={"width": 1440, "height": 900})
page.on("console", lambda m: m.type == "error" and errors.append(m.text[:300])); page.on("response", lambda r: r.status >= 500 and bad.append((r.status, r.url)))
page.goto(p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000); base = page.url.split("?")[0].rstrip("/"); note = page.locator(".no-room")
def shot(name): page.wait_for_timeout(700); page.screenshot(path=str(SHOTS / f"{name}.png")); say("picture", name)
words = lambda: " | ".join(w for w in note.first.inner_text().split("\n") if w.strip()) if note.count() else "no notice"
face = lambda: page.inner_text("body").replace("\n", " ")[:260]
act = lambda: [(a.get("display_label") or a["subject"], a["bytes_done"], a["bytes_total"]) for a in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("activity") or []]
o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"gull": {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": "a gull over the harbour"}}}), text=True, capture_output=True)
vol.leave(95); page.goto(base + "/nodes/boat"); g = h.popen("render", "gull", cwd=p.dir); t = time.time()
left = lambda: sum(q.get("bytes_left", 0) for q in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("queue") or [])
while time.time() - t < 60 and not (left() > 1e9 and sum(done for _, done, _ in act()) > 1.2e9): time.sleep(.3)
say("in its queue:", json.dumps((h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("queue"))[:700])
say("the other render's download:", act()); q = h.popen("render", "boat", cwd=p.dir); seen = []; t = time.time()
while time.time() - t < 150 and (not seen or note.count()):
    now = words()
    if note.count() and (not seen or now != seen[-1]): seen.append(now); say("boat says:", now, "|", face()); "other downloads" in now and shot(f"a-other-download-{len(seen)}")
    page.wait_for_timeout(400)
say(f"boat goes on {time.time() - t:.0f} s after it was asked:", words(), act(), f"{vol.free():.1f} GB free"); shot("a-goes-on"); check("it waits for the other download, says so, and goes on after it", any("other downloads are taking the space" in s for s in seen) and not note.count(), seen)
for r in p.runs() or []: r["status"] in ("queued", "in_progress") and p.cozy("run", "cancel", r["name"], "-y")
g.poll() is None and g.kill()
say("5xx:", bad, "console:", errors[:5]); page.close(); chrome.close(); pw.stop(); q.poll() is None and q.kill(); h.kill(); finish()
