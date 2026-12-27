"""Why a runner without a card is or isn't given a render: what its machine says, what the tool says of itself, and what the box says."""
from floor_page import *
s = Page(54, boat=FLUX, pond=QWEN)
seen = (s.h.cozy("machine", "show", "local", "--json").json() or {})
status = seen.get("status") or seen
say("machine:", {k: status.get(k) for k in ("gpus", "serving_gpus", "booting", "phase", "node", "disk")})
for tool in ("flux.3-klein/image", "qwen-image-2/image"):
    o = s.p.cozy("run", tool, "--describe", "--json")
    try: d = o.json() or {}
    except Exception: d = {}
    say(tool, "says:", json.dumps({k: d.get(k) for k in ("accelerator", "models", "calls", "module", "internal")})[:1500] if d else said(o)[:600]); say(tool, "keys:", list(d))
for name in ("boat", "pond"):
    s.box(name); s.render(); s.page.wait_for_timeout(6000)
    say(name, "box:", s.says() or s.page.locator(".focus-viewport").first.inner_text()[:260].replace("\n", " | "))
    say(name, "runs:", s.runs())
status = (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}
say("machine after:", {k: status.get(k) for k in ("gpus", "serving_gpus", "booting", "phase", "node")})
s.end()
