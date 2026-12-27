"""Why a runner without a card is or isn't given a render: what its machine says, what the tool says of itself, and what the box says."""
from floor_page import *
s = Page(54, boat=FLUX, pond=QWEN)
seen = (s.h.cozy("machine", "show", "local", "--json").json() or {})
status = seen.get("status") or seen
say("machine:", {k: status.get(k) for k in ("gpus", "serving_gpus", "booting", "phase", "node", "disk")})
for tool in ("flux.3-klein/image", "qwen-image-2/image"):
    o = s.p.cozy("run", tool, "--describe", "--json"); d = o.json() if o.stdout.strip().startswith("{") else {}
    say(tool, "says:", {k: d.get(k) for k in ("accelerator", "models", "calls", "module", "internal")} if d else (o.stdout + o.stderr)[:600])
for name in ("boat", "pond"):
    s.box(name); s.render(); s.page.wait_for_timeout(6000)
    say(name, "box:", s.says() or s.page.locator(".focus-viewport").first.inner_text()[:260].replace("\n", " | "))
    say(name, "get:", json.dumps(s.p.cozy("estimate", name, "--json").json() if hasattr(s.p, "none") else (s.p.runs() or []))[:400])
status = (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}
say("machine after:", {k: status.get(k) for k in ("gpus", "serving_gpus", "booting", "phase", "node")})
s.end()
