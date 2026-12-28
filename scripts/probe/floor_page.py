"""cl-1762 in the page, on a real 500 GB disk."""
from floor_lib import *
from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True)
PROMPT = {"prompt": "a wooden sailing boat leaves the harbour at dawn"}
QWEN, FLUX = {"kind": "image", "rewriter": "off", "qwen-image-2/image": PROMPT}, {"kind": "image", "rewriter": "off", "flux.3-klein/image": PROMPT}
def link(mb):
    """No more than that many MB a second come in, so the runner's one disk keeps up and a person's click is saved at once."""
    for c in ("add table inet slow", "add chain inet slow in { type filter hook input priority 0 ; }", f"add rule inet slow in tcp sport 443 limit rate over {mb} mbytes/second burst 8 mbytes drop"):
        o = subprocess.run(["sudo", "nft", c], capture_output=True, text=True); o.returncode and say(c, o.stderr.strip())
    t = time.time(); subprocess.run(["curl", "-s", "-o", "/dev/null", "https://speed.cloudflare.com/__down?bytes=300000000"], timeout=120); say(f"300 MB came in {time.time() - t:.1f} s")
class Page:
    def __init__(s, free, **boxes):
        s.h, s.errors, s.bad, s.told = Home("home", os.environ["COZY_MINE"]), [], [], []; s.vol = Vol(T / "disk", 500)
        s.h.cozy("config", "set", "machine.store", s.vol.at / "store"); s.vol.leave(free); s.h.start(); s.p = Project(s.h, "harbour", True); s.p.cozy("machine", "use", "local")
        for name, box in boxes.items(): o = subprocess.run([s.h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=s.h.env(), input=json.dumps({name: box}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-120:].strip())
        s.pw = sync_playwright().start(); s.chrome = s.pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); s.page = s.chrome.new_page(viewport={"width": 1440, "height": 900})
        s.page.on("console", lambda m: m.type == "error" and s.errors.append(m.text[:300])); s.page.on("response", lambda r: r.status >= 500 and s.bad.append((r.status, r.url)) or 400 <= r.status < 500 and say("4xx", r.status, r.url, r.text()[:200] if "/v1/" in r.url else ""))
        s.page.goto(s.p.cozy("open", "--json").json()["url"]); s.page.locator(".canvas-root").wait_for(timeout=30000); s.base = s.page.url.split("?")[0].rstrip("/")
    def box(s, name):
        s.page.goto(f"{s.base}/nodes/{name}", timeout=120000)
        try: s.page.locator(".focus-viewport").first.wait_for(timeout=60000); s.page.get_by_role("button", name="Render", exact=True).first.wait_for(timeout=60000)
        except Exception as e: say(name, "has no Render:", str(e)[:100], "|", s.page.url, "|", s.page.inner_text("body", timeout=60000).replace("\n", " ")[:600]); s.shot(f"no-render-{name}")
    def render(s): s.page.get_by_role("button", name="Render", exact=True).first.click(); say("Render pressed")
    def says(s):
        note = s.page.locator(".no-room")
        try: return " | ".join(w for w in note.first.inner_text(timeout=1000).split("\n") if w.strip()) if note.count() else ""
        except Exception: return ""
    def shot(s, name):
        s.page.wait_for_timeout(500)
        try: s.page.screenshot(path=str(SHOTS / f"{name}.png"), timeout=90000); say("picture", name)
        except Exception as e: say("no picture", name, str(e)[:80])
    def coming(s): return [(a.get("display_label") or a["subject"], round(a["bytes_done"] / 1e9, 1), round(a["bytes_total"] / 1e9, 1)) for a in (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("activity") or [] if a["bytes_total"] > 1e8]
    def disk(s): d = {k: v for k, v in ((s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}).items() if k.startswith("disk") and isinstance(v, (int, float))}; tmp = [f for f in (s.vol.at / "store").rglob("partial-*") if not f.name.endswith(".held")]; return {k: round(v / 1e9, 2) for k, v in d.items() if v}, f"{len(tmp)} partials with {sum(f.stat().st_blocks for f in tmp) * 512 / 1e9:.1f} GB"
    def runs(s): return [(r.get("name"), r.get("status"), (r.get("reason") or {}).get("message", "")[:220]) for r in s.p.runs() or []]
    def latest(s, name): return next((n.get("latest") for n in (s.p.cozy("get", "--json").json() or {}).get("nodes") or [] if n["name"] == name), None)
    def end(s):
        for r in s.p.runs() or []: r["status"] in ("queued", "in_progress") and s.p.cozy("run", "cancel", r["name"], "-y")
        say("5xx:", s.bad, "console:", s.errors[:5]); s.page.close(); s.chrome.close(); s.pw.stop(); s.h.kill(); finish()
def ran(runs): return [r for r in runs if "requires a CUDA device" in r[2]]
