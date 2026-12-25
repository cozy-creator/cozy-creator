# What a Render does on a computer without a GPU and without a rental: what it downloads, and what the page says meanwhile.
from lib import *
h = Home(); proj = W/"projects/plainp"
def held(): return subprocess.run(f"du -sm {W}/home | cut -f1; find {W}/home -type f -size +200M -printf '%s %P\\n' | sort -rn | head -6", shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500); print("before", held(), flush=True)
    at = g.at("draft_1"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2000)
    for i in range(3): g.wait(5000); print("open, nothing pressed", 5 * (i + 1), "s", held(), flush=True)
    # A pause in typing asks for an enhanced prompt by itself.
    n = len(g.reqs); box = g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea").first; box.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" at dusk")
    def enhanced(): return [(r["m"], round(r.get("ms", -1)), r.get("status")) for r in g.reqs[n:] if "/enhance" in r["u"]]
    for i in range(8): g.wait(5000); print("typed, waiting", 5 * (i + 1), "s", enhanced(), held(), flush=True)
    g.shot("nogpu-typed"); print("jobs", h.cozy("run", "ls", "--json", cwd=proj).stdout[:1500].replace("\n", " "), flush=True); print("machines", h.cozy("machine", "ls", "--json").stdout[:1500].replace("\n", " "), flush=True)
    n = len(g.reqs); g.p.locator("button[aria-label=Render]").first.click(); g.wait(2500); g.shot("nogpu-render")
    print("asked", [(r["m"], r["u"].split("?")[0][-60:], r.get("status")) for r in g.reqs[n:] if r["m"] != "GET"], flush=True)
    for i in range(6): g.wait(5000); print("rendering", 5 * (i + 1), "s", held(), flush=True)
    print("page", [l for l in g.js("() => document.body.innerText").splitlines() if any(w in l for w in ("GPU", "ownload", "GB", "aiting"))][:12], flush=True); g.shot("nogpu-later")
    print("runs", json.dumps(g.js("async () => { const id = location.pathname.split('/')[2]; const r = await fetch(`/v1/projects/${id}`); const p = await r.json(); return p.assets.filter((a) => a.name === 'draft_1') }"))[:2500], flush=True); g.close()
