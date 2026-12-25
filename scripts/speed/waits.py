from lib import *
h = Home(); proj = W/"projects"/("dropsh" if HOLD else "drops"); k = "h" if HOLD else "n"; names = "window.__i().names()"
with sync_playwright() as pw:
    g = Page(pw, h); g.open(proj); g.wait(2500); g.casting(); g.p.keyboard.press("f"); g.wait(1500)
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"])
    def esc(): g.p.keyboard.press("Escape"); g.wait(1500)
    def step(name, act, shown, **o):
        try: return g.do(name, act, shown, **o)
        except Exception as e: say("!!", name, type(e).__name__, str(e)[:300]); g.shot(f"{k}-broke-" + name.replace(" ", "-")[:30])
    text = lambda sel: g.js("(s) => document.querySelector(s)?.innerText?.slice(0, 700)", sel)
    dbl("draft_2"); g.wait(3000)
    step("Render pressed", lambda: g.p.locator("button[aria-label=Render]").first.click(), "true", kind="click", after=6000 if HOLD else 4000); g.shot(f"{k}-rendered"); print("card says", text(".focus-viewport"))
    step("New Take pressed", lambda: g.p.locator("[data-new-take-btn]").first.click(), "true", kind="click", after=4000); g.shot(f"{k}-new-take")
    stop = g.p.locator(".focus-viewport button", has_text="Cancel").or_(g.p.locator(".focus-viewport button[aria-label*=Cancel], .focus-viewport button[aria-label*=Stop]")); print("stop buttons", stop.count())
    if stop.count(): step("the run stopped", lambda: stop.first.click(), "true", kind="click", after=4500); g.shot(f"{k}-stopped")
    esc()
    # A model's LoRA added: its card is asked of the Hub first.
    dbl("draft_3"); g.wait(2500)
    try:
        g.p.get_by_role("button", name="Models & LoRAs").first.click(); g.wait(1500); g.p.get_by_role("button", name="LoRAs", exact=True).first.click(); g.wait(6000); g.shot(f"{k}-loras")
        step("a LoRA added", lambda: g.p.locator(".model-picker-lora-option").first.click(timeout=8000), "document.querySelector('.model-picker-adapters li')", kind="click", after=2500); g.shot(f"{k}-lora-added")
    except Exception as e: say("!! loras", str(e)[:300])
    esc(); esc()
    # Undo of something done before a reload.
    at = g.at("note"); g.p.mouse.click(at["x"], at["y"]); g.wait(400); g.p.keyboard.press("Delete"); g.wait(4000); g.p.reload(); g.ready(); g.wait(3000); g.casting(); g.wait(500); was = g.js(f"() => {names}.length")
    step("undo after a reload", lambda: g.p.locator("button[aria-label=Undo]").first.click(), f"{names}.length !== {was}", kind="click", after=3000)
    step("redo of it", lambda: g.p.locator("button[aria-label=Redo]").first.click(), f"{names}.length === {was}", kind="click", after=3000)
    # Another program adds a take, as a finished render does: when the page shows it.
    src = W/f"{k}-landed.png"; src.write_bytes((W/"media/one_20.png").read_bytes() + k.encode()); at = g.at("old"); say("a take added by the command line")
    def landed(): h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"old": {"kind": "image", "takes": [{"file": str(src)}]}})); g.js("() => window.__m.inputs.push(['landed', performance.timeOrigin + performance.now()])")
    step("a take lands from elsewhere", landed, "true", kind="landed", after=4000, roi=(at["x"] - 90, at["y"] - 90, at["x"] + 90, at["y"] + 90)); g.shot(f"{k}-landed")
    # A new project from the page.
    step("a new project asked for", lambda: g.p.locator("button.ptab.add").first.click(), "true", kind="click", after=3000); g.shot(f"{k}-new-project")
    step("a tool put on it", lambda: g.p.get_by_text("Text", exact=True).first.click(), "true", kind="click", after=5000); g.shot(f"{k}-new-project-tool")
    # The browser's tab left, and come back to.
    g.open(proj); g.wait(2000); g.casting(); g.wait(500); seen = "(v) => { Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => v }); Object.defineProperty(document, 'hidden', { configurable: true, get: () => v === 'hidden' }); if (v === 'visible') window.__m.inputs.push(['seen', performance.timeOrigin + performance.now()]); document.dispatchEvent(new Event('visibilitychange')) }"
    g.js(seen, "hidden"); g.wait(1500); step("back to the browser's tab", lambda: g.js(seen, "visible"), "true", kind="seen", after=2500)
    g.close()
