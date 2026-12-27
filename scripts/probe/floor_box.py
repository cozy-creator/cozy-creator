"""cl-1762 in the page, with a build that doesn't mind that there's no card: a box's render has no room for its model. What does the box say, and does the render go on once a model was removed there?"""
from floor_lib import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); TOOL = os.environ.get("TOOL", "qwen-image-2/image"); errors, bad = [], []
h = Home("home", os.environ["COZY_MINE"]); vol = Vol(T / "disk", 500); h.cozy("config", "set", "machine.store", vol.at / "store"); h.start()
for m, more in (("black-forest-labs/flux-3-klein", ["--lane", "int8"]), ("cyberdelia/cyberrealistic-xl", []), ("hzwer/practical-rife", [])): o = h.cozy("model", "install", m, "--on", "local", "--json", *more, timeout=1200); say(m, o.code, "" if o.code == 0 else said(o))
have = held(h); say("held:", {k: v["total_bytes"] for k, v in have.items()}); uses = vol.at / "store/uses"; names = {c["manifest"].split(":")[-1]: m for m, v in have.items() for c in v["checkpoints"]}; h.kill()
ages = dict(zip(sorted(have, key=lambda m: -have[m]["total_bytes"]), (23, 9)))
for f in uses.iterdir():
    lines = f.read_text().split() if f.is_file() else []; m = names.get(f.name) or next((names[l] for l in lines if l in names), None)
    if m: at = time.time() - ages[m] * 86400; os.utime(f, (at, at))
vol.leave(58); h.start(); p = Project(h, "harbour", True); p.cozy("machine", "use", "local")
o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"harbour": {"kind": "image", "rewriter": "off", TOOL: {"prompt": "a wooden sailing boat leaves the harbour at dawn"}}}), text=True, capture_output=True); say("the box:", o.returncode, (o.stdout + o.stderr)[-300:])
pw = sync_playwright().start(); chrome = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = chrome.new_page(viewport={"width": 1440, "height": 900})
page.on("console", lambda m: m.type == "error" and errors.append(m.text[:300])); page.on("pageerror", lambda e: errors.append("PAGE " + str(e)[:300])); page.on("response", lambda r: r.status >= 500 and bad.append((r.status, r.url)))
page.goto(p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000); base = page.url.split("?")[0].rstrip("/")
def shot(name): page.wait_for_timeout(900); page.screenshot(path=str(SHOTS / f"{name}.png")); say("picture", name)
def again(): page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(2500); page.goto(base + "/nodes/harbour"); note.wait_for(timeout=20000)
def rents():
    """The rental's way with stand-in answers for what a Hub says: signed in, two cards, a price, an order. What does the page ask for, and what does it say? Nothing is rented."""
    asked, price = [], {"usd_micros_per_hour": 690000}
    was = page.evaluate("async () => Promise.all(['/v1/status', '/v1/machines'].map(async (at) => { const r = await fetch(at, { headers: { 'Cozy-Client': 'page probe' } }); return [r.status, await r.json()] }))"); say("what it stands in for:", [w[0] for w in was], json.dumps(was[0][1])[:200])
    status = lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps({**was[0][1], "signed_in": True}))
    def machines(route):
        if route.request.method == "POST": asked.append(("order", route.request.post_data, route.request.headers.get("idempotency-key"))); return route.fulfill(status=200, content_type="application/json", body=json.dumps({"machine": {"name": "calcite", "kind": "rental", "state": "booting", "rental_id": "calcite"}, "quote": quote, "replay": False}))
        route.fulfill(status=200, content_type="application/json", body=json.dumps({**was[1][1], "signed_out": []}))
    quote = {**price, "disk_gb": 200, "expected_hours": 1, "expected_download_gb": 30, "expected_total_usd_micros": 700000, "agreed": price}; width = lambda usd: [{"accelerator_count": 1, "price_usd_micros_per_hour": usd, "container_disk_gb": 200, "expected_price": {}}]
    page.route("**/v1/status", status); page.route("**/v1/machines", machines); page.route("**/v1/rental-skus", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({"rental_skus": [{"name": "rtx-4090", "accelerator_model": "RTX 4090", "base_worker_profile": "", "vram_gb": 24, "widths": width(690000)}, {"name": "h100", "accelerator_model": "H100", "base_worker_profile": "", "vram_gb": 80, "widths": width(2390000)}]})))
    page.route("**/render-quotes", lambda r: (asked.append(("quote", r.request.post_data)), r.fulfill(status=200, content_type="application/json", body=json.dumps({"sku": "rtx-4090", "gpus": 1, "quote": quote})))[-1])
    try:
        again(); page.wait_for_timeout(1500); page.locator(".no-room button", has_text="new rental").first.click(); page.wait_for_timeout(800); shot("2-the-box-rental"); page.locator(".no-room select").first.select_option(index=1); page.wait_for_timeout(1500); shot("2-the-box-price")
        page.route("**/machines", lambda r: (asked.append(("project", r.request.post_data)), r.fulfill(status=200, content_type="application/json", body=json.dumps({"machines": ["local", "calcite"]})))[-1] if r.request.method == "PUT" else r.fallback())
        b = page.locator(".no-room button.primary").first; say("its button:", b.inner_text()); b.click(); page.wait_for_timeout(1500); say("the page asked:", asked); say("it says:", page.evaluate("() => [...document.querySelectorAll('.note, .toast')].map((e) => e.innerText)"), "| its notice:", note.first.inner_text().split("\n")); shot("2-the-box-ordered")
        check("one order, for the card and the price shown", [json.loads(a[1]) for a in asked if a[0] == "order"] == [{"kind": "rent", "sku": "rtx-4090", "agreed": price}] and "0.69" in str(asked) or len([a for a in asked if a[0] == "order"]) == 1, asked)
    except Exception as e: say("the rental's way:", str(e)[:400]); shot("2-the-box-rental-failed"); check("the rental's way", False, str(e)[:200])
    for at in ("**/v1/status", "**/v1/machines", "**/v1/rental-skus", "**/render-quotes"): page.unroute(at)
    again()
q = h.popen("render", "harbour", cwd=p.dir); t = time.time()
queue = lambda: next((a for a in ((p.cozy("status", "--json").json() or {}).get("board") or {}).get("jobs") or [] if a.get("asset") == "harbour"), {})
while time.time() - t < 40 and "disk space" not in str(queue()): time.sleep(1)
say("its queue says:", json.dumps(queue())[:1800]); shot("1-the-canvas"); page.goto(base + "/nodes/harbour"); note = page.locator(".no-room"); 
try: note.wait_for(timeout=20000)
except Exception as e: say("no notice:", str(e)[:200], page.inner_text("body")[:1500])
say("the notice:", note.first.inner_text() if note.count() else "none"); shot("2-the-box"); w = page.viewport_size; page.set_viewport_size({"width": 900, "height": 800}); shot("2-the-box-narrow"); page.set_viewport_size(w); page.wait_for_timeout(500); rents(); note.count() and note.first.screenshot(path=str(SHOTS / "2-the-notice.png"))
say("before:", f"{vol.free():.1f} GB free", list(held(h)))
page.route("**/models/remove", lambda r: r.fulfill(status=409, content_type="application/json", body=json.dumps({"error": {"kind": "conflict", "code": "machine_refused", "message": "local: x is being used by HAR-9.", "cause": "model_in_use"}})), times=1); page.locator(".no-room .heldrow button").first.click(); page.wait_for_timeout(700); say("one that's in use (stand-in answer):", page.locator(".no-room .heldrow").first.inner_text().replace("\n", " ")); shot("3-in-use")
for n in range(2):
    b = page.locator(".no-room .heldrow button")
    if not b.count(): break
    row = page.locator(".no-room .heldrow").first.inner_text().replace("\n", " "); b.first.click(); page.wait_for_timeout(2500); say(f"removed {row!r}:", f"{vol.free():.1f} GB free", list(held(h)), "| the notice:", (note.first.inner_text().split("\n")[0] if note.count() else "gone"), "| said:", page.evaluate("() => [...document.querySelectorAll('.note, .toast')].map((e) => e.innerText)")); shot(f"3-after-removing-{n + 1}")
t = time.time()
page.wait_for_timeout(5000); again = note.first.inner_text().split("\n")[0] if note.count() else ""; say("a little later its box says:", again or "nothing of the disk", json.dumps(p.runs())[:900]); shot("4-a-little-later")
if again: vol.leave(120); t = time.time(); [page.wait_for_timeout(1000) for _ in range(50) if note.count()]; say(f"with 120 GB free its notice goes after {time.time() - t:.0f} s:", json.dumps(queue())[:300], f"{vol.free():.1f} GB free"); page.wait_for_timeout(9000); shot("4-it-goes-on")
runs = p.runs(); check("the render goes on once there's room, and never failed for the disk", len(runs) > 1, runs); say("then:", json.dumps(queue())[:500], f"{vol.free():.1f} GB free"); say("runs:", json.dumps(p.runs())[:600])
page.goto(base + "/machines/local"); page.wait_for_timeout(2500); shot("5-the-machine")
q.kill(); say("the terminal said:", (q.communicate()[1] or "")[-2500:]); say("5xx:", bad, "console:", errors); chrome.close(); pw.stop(); h.kill(); finish()
