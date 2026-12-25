"""Do the canvas's boxes show behind the one open in Focus? page_rent's steps, many times over, on whichever build is `cozy-mine`: open a box, Render without a machine,
back from Machines, open it again, open and close the notice that offers a rental. Each look is the screen's pixels beside what the canvas says of itself."""
import io, pathlib, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "pillow"], check=True)
from PIL import Image, ImageStat
source = (pathlib.Path(__file__).parent / "page_rent.py").read_text(); exec(compile(source[:source.index("\nwith sync_playwright() as pw:")], "page_rent.py", "exec"))
TIMES, WHERE = 24, dict(x=1190, y=300, width=230, height=200)
SELF = """() => { const i = document.querySelector('.canvas-root').canvasInspection, r = i.resources(), c = i.cards().find((c) => c.name === 'chat')
  return { zoom: +i.camera().zoom.toFixed(3), x: Math.round(i.camera().x), frames: r.frames, ticking: r.scheduledFrame, chat: c && { x: Math.round(c.bounds.x), alpha: c.rendered?.transform.alpha, visible: c.rendered?.transform.visible } } }"""
seen = []
with sync_playwright() as pw:
    g = Page(pw, h, "through"); applied(p, SHOT, h); g.open(p); installed(g)
    applied(p, 'chat:\n  kind: text\n  journeys/asks/chat:\n    prompt: ""\n    tools: {functions: [render]}\n', h); g.page.reload(); g.ready(); say("a card, as the canvas tells it:", json.dumps(g.page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.cards()[0]"))[:900])
    f = g.page.locator("section.focus-viewport")
    def look(n, at):
        spread = max(ImageStat.Stat(Image.open(io.BytesIO(g.page.screenshot(clip=WHERE))).convert("RGB")).stddev); told = g.page.evaluate(SELF); shows = spread > 9; say(f"  {n:02} {at:16} spread {spread:5.1f} {'BOXES SHOW' if shows else ''}", json.dumps(told))
        if shows: seen.append((n, at)); g.page.screenshot(path=str(SHOTS / f"through-{n:02}-{at}.png"))
        elif n == 1: g.page.screenshot(path=str(SHOTS / f"clean-{at}.png"))
    for n in range(1, TIMES + 1):
        try:
            g.renders_here(False); g.focus("shot_1"); g.click(f.get_by_role("button", name="Render", exact=True).first); g.page.locator("li.sku").first.wait_for(); g.back(); g.focus("shot_1"); f.get_by_text("Waits for a machine").wait_for(); g.page.wait_for_timeout(900); look(n, "waits")
            opener = f.get_by_role("button", name="Render on a new rental"); notice = f.get_by_role("group", name="Render on a new rental")
            g.click(opener); notice.wait_for(); g.page.wait_for_timeout(500); look(n, "notice"); g.page.wait_for_timeout(2000); look(n, "notice-later")
            g.page.keyboard.press("Escape"); notice.wait_for(state="detached"); g.page.wait_for_timeout(500); look(n, "closed"); g.click(opener); notice.wait_for(); g.page.wait_for_timeout(500); look(n, "notice-again")
        except Exception as e: say(f"  {n:02} broke: {type(e).__name__}: {str(e)[:300]}"); g.page.screenshot(path=str(SHOTS / f"broke-{n:02}.png"))
    g.b.close()
say(f"{len({n for n, _ in seen})} of {TIMES} rounds showed the boxes behind the open one:", seen)
finish()
