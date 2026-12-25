# What a card with pictures as references downloads on a computer without a GPU and without a rental: opened, typed in, rendered.
from lib import *
h = Home(); proj = W/"projects/plainp"
def held(): return subprocess.run(f"du -sm {W}/home | cut -f1; find {W}/home -type f -size +200M -printf '%s %P\\n' | sort -rn | head -8", shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"refs": {"kind": "image", "flux.3-klein/image": {"prompt": "a harbour in the style of <pic> and <pic2>"}}})); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500); print("MB before", held(), flush=True)
    n = len(g.reqs); at = g.at("refs"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2000)
    def asked(): return [(r["u"].split("?")[0].rsplit("/", 1)[-1], round(r.get("ms", -1)), r.get("status")) for r in g.reqs[n:] if r["m"] != "GET"]
    for i in range(6): g.wait(5000); print("MB open, nothing pressed", 5 * (i + 1), "s", held(), asked(), flush=True)
    g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea").first.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(" at dusk")
    for i in range(6): g.wait(5000); print("MB typed, waiting", 5 * (i + 1), "s", held(), asked(), flush=True)
    g.shot("nogpu-typed"); g.p.locator("button[aria-label=Render]").first.click(); g.wait(2500); g.shot("nogpu-render")
    for i in range(6): g.wait(5000); print("MB rendering", 5 * (i + 1), "s", held(), flush=True)
    print("page", [l for l in g.js("() => document.body.innerText").splitlines() if any(w in l for w in ("GPU", "ownload", "GB", "aiting"))][:12], flush=True); g.shot("nogpu-later"); print("runs", h.cozy("run", "ls", "--json", cwd=proj).stdout[:2500].replace("\n", " "), flush=True); g.close()
