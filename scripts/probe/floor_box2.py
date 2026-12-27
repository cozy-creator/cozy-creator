"""cl-1762 in the page, two cases more: another download is using the space, and only what the render needs itself is left to remove."""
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
vol.leave(95); g = h.popen("model", "install", OTHER, "--on", "local", "--json"); page.goto(base + "/nodes/boat"); t = time.time()
act = lambda: [(a.get("display_label") or a["subject"], a["bytes_done"], a["bytes_total"]) for a in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("activity") or []]
while time.time() - t < 40 and not any(done > 5e8 for _, done, _ in act()): time.sleep(.5)
say("the other download:", act()); q = h.popen("render", "boat", cwd=p.dir); seen = []
while time.time() - t < 150 and g.poll() is None:
    now = words()
    if not seen or now != seen[-1]: seen.append(now); say("boat says:", now, "|", face()); "other downloads" in now and shot(f"a-other-download-{len(seen)}")
    page.wait_for_timeout(500)
say("the other download ended", g.poll(), f"after {time.time() - t:.0f} s, {vol.free():.1f} GB free"); t = time.time()
while time.time() - t < 45 and note.count(): page.wait_for_timeout(300)
say(f"boat goes on after {time.time() - t:.0f} s:", words(), act()); shot("a-goes-on"); check("it waits for the other download, says so, and goes on after it", any("other downloads are taking the space" in s for s in seen) and not note.count(), seen)
p.cozy("run", "cancel", (p.runs() or [{}])[0].get("name") or "1", "-y"); q.poll() is None and q.kill(); h.cozy("model", "uninstall", OTHER, "-y")
o = h.cozy("model", "install", QWEN4, "--on", "local", "--json", timeout=1500); say(QWEN4, o.code, "" if o.code == 0 else said(o)); [h.cozy("model", "uninstall", m, "-y") for m in held(h) if m != QWEN4]; say("held:", {k: v["total_bytes"] for k, v in held(h).items()})
vol.leave(58); page.goto(base + "/nodes/pier"); q = h.popen("render", "pier", cwd=p.dir)
try: note.wait_for(timeout=50000)
except Exception as e: say("no notice:", str(e)[:200], face())
say("pier says:", words()); shot("b-only-its-own"); check("Qwen4, which rewrites its prompt, isn't offered, and it says so", "ones it needs itself (Qwen4" in words() and not page.locator(".no-room .heldrow").count(), words()); say("the terminal:", re.sub(r"\s+", " ", q.stdout.read1(4000).decode() if hasattr(q.stdout, "read1") else "")[:600] if False else "")
say("5xx:", bad, "console:", errors[:5]); page.close(); chrome.close(); pw.stop(); q.poll() is None and q.kill(); h.kill(); finish()
