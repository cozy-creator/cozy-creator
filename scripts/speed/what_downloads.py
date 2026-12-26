# On a computer without a GPU: which step starts a download, and of what.
from lib import *
import os
h = Home(); proj = W/"projects/plainp"
def held(): return subprocess.run(f"du -sm {W}/home | cut -f1", shell=True, capture_output=True, text=True).stdout.strip() + " MB"
def said(*args): o = h.cozy(*args, cwd=proj); return (o.stdout + o.stderr)[:1800].replace("\n", " | ")
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500)
    def heard(r):
        if "enhance" not in r.url: return
        try: print("ENHANCE", r.request.method, r.url.split("/v1")[-1], r.request.post_data, "->", r.status, r.text()[:500], flush=True)
        except Exception as e: print("ENHANCE", r.url, r.status, "no body:", str(e)[:100], flush=True)
    g.p.on("response", heard); g.p.on("request", lambda r: "enhance" in r.url and print("ENHANCE asked", r.url.split("/v1")[-1], r.post_data, flush=True)); g.p.on("requestfailed", lambda r: "enhance" in r.url and print("ENHANCE given up", r.url.split("/v1")[-1], r.failure, flush=True))
    def watch(what, seconds=40):
        for i in range(seconds // 5): g.wait(5000); print("MB", what, 5 * (i + 1), "s", held(), flush=True)
        g.shot("what-" + what); print("AFTER", what, "runs:", said("run", "ls"), "|| page:", [l for l in g.js("() => document.body.innerText").splitlines() if any(w in l for w in ("GPU", "ownload", "GB", "aiting", "nstall"))][:12], flush=True)
    def types(name, words):
        at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2000); g.p.locator(".focus-viewport .focus-body [contenteditable]:not([contenteditable=false]), .focus-viewport .focus-body textarea").first.click(); g.p.keyboard.press("Control+End"); g.p.keyboard.type(words); g.wait(int(os.environ.get("STAY", 1500)))
        for _ in range(3): g.p.keyboard.press("Escape"); g.wait(700)
    watch("opened", 20); types("draft_1", " at dusk"); watch("typed")
    at = g.at("draft_0"); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2000); g.p.locator("button[aria-label=Render]").first.click(); g.wait(1500)
    for _ in range(3): g.p.keyboard.press("Escape"); g.wait(700)
    watch("rendered", 60); types("draft_2", " at noon"); watch("typed-after")
    print("machine", said("machine", "ls"), flush=True); print("files", subprocess.run(f"find {W}/home -name '*.safetensors' -o -name '*.gguf' -o -name '*.cozytensors' | head; ls {W}/home/.cache/tensorfs {W}/home/.cache/tensorfs/* | head -60", shell=True, capture_output=True, text=True).stdout[:3000].replace("\n", " | ")); g.close()
print("all runs:", said("run", "ls", "--all"), flush=True)
