"""cl-1887, what an Undo of it asks and gets: does a box on a clip get the tool that changes it, with real clicks: put on, the line, a new video after all, Undo, an old box, a reload?"""
import sys as _s
subprocess_ = __import__("subprocess"); subprocess_.run([_s.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True)
from floor_page import *
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
def film(name, seconds, hue):
    at = T / f"{name}.mp4"
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"gradients=s=640x360:r=24:d={seconds}:c0={hue}:c1=white:speed=0.02", "-vf", f"drawbox=x='100+40*t':y=150:w=90:h=60:color=brown:t=fill", "-pix_fmt", "yuv420p", str(at)], check=True); return str(at)
MAKES, EDITS = "minimax-h3/generate", "minimax-h3/edit"
s = Page(150); p = s.page; h = s.h
p.set_input_files("input.picker", [film("harbour", 8, "teal"), film("parade", 20, "orange")])
def nodes(): v = (s.p.cozy("get", "--json").json() or {}).get("nodes") or {}; return v if isinstance(v, dict) else {n["name"]: n for n in v}
def node(name): v = (s.p.cozy("get", name, "--json").json() or {}).get("nodes") or {}; return v.get(name, {}) if isinstance(v, dict) else next((n for n in v if n["name"] == name), {})
def tool(name): return next((k for k in node(name) if "/" in k), None)
def words(name): n = node(name); t = tool(name); return (n.get(t) or {}).get("prompt")
def until(what, said, limit=30):
    t = time.time(); got = None
    while time.time() - t < limit:
        try:
            got = what()
            if got: break
        except Exception as e: got = str(e)[:200]
        p.wait_for_timeout(300)
    return check(said, got is True or (got and not isinstance(got, str)), got)
until(lambda: {"harbour", "parade"} <= set(nodes()), "the two clips are in the project", 90); say(list(nodes())); p.wait_for_timeout(2500)
def ready(): p.locator(".canvas-root").wait_for(timeout=30000); p.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=60000); p.wait_for_timeout(1200)
def drop(tool_id, name):
    """The tool from the panel, dragged onto the box with the mouse."""
    p.goto(s.base); ready(); cat = p.locator('aside.tools button.tool-category[data-kind="video"]').first
    if cat.count() and cat.get_attribute("aria-expanded") != "true": cat.click(); p.wait_for_timeout(500)
    items = p.locator("aside.tools li.tool-implementation"); say("in the panel:", items.evaluate_all("(all) => all.map((e) => e.dataset.tool)"))
    item = p.locator(f'aside.tools li.tool-implementation[data-tool="{tool_id}"]').first; item.scroll_into_view_if_needed(); b = item.bounding_box()
    at = p.evaluate("(name) => document.querySelector('.canvas-root').canvasInspection.pointFor(name, 'body')", name)
    p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2); p.mouse.down(); p.mouse.move(at["x"], at["y"], steps=15); p.wait_for_timeout(300); p.mouse.up(); p.wait_for_timeout(1500)
line = lambda: p.locator(".clip-line")
def opened(name): p.goto(f"{s.base}/nodes/{name}"); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(2500)
def heard(r):
    if "/history/" in r.url or (r.request.method in ("PATCH", "POST", "PUT") and "/v1/projects/" in r.url):
        try: t = r.text()[:500]
        except Exception as e: t = str(e)[:80]
        say("  http", r.request.method, r.url.split("/v1/projects/")[-1][-70:], (r.request.post_data or "")[:400], "->", r.status, t)
p.on("response", heard)
bar = lambda: p.locator('.history button[aria-label="Undo"]').first
def state(what): say(what, "| undo:", bar().get_attribute("title"), "| notes:", p.locator(".note").all_inner_texts(), "| boxes:", {n: (tool(n), words(n)) for n in nodes()})
def undo(what): state("before " + what); bar().click(); p.wait_for_timeout(3000); state("after " + what)
o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({n: {"kind": "video", "rewriter": "off", MAKES: {"prompt": "<harbour:0-96> with a blue coat"}} for n in ("coat", "menu", "other")}), text=True, capture_output=True); say(o.returncode, (o.stdout + o.stderr)[-200:])
opened("coat"); state("coat, opened"); line().get_by_role("button", name="Use MiniMax H3 Edit").click(); p.wait_for_timeout(3000); undo("the line's button"); s.shot("undo-1-line")
def menu(t): p.locator(".tool-switcher-trigger").first.click(); p.locator(f'[data-tool-option="{t}"], [data-tool-option="_/{t}"]').first.click(); p.wait_for_timeout(3000)
opened("menu"); menu("minimax-h3/edit"); undo("the menu to Edit"); s.shot("undo-2-menu")
opened("other"); menu("ltx-2.5/generate"); undo("the menu to LTX"); s.shot("undo-3-other")
drop(MAKES, "harbour"); state("put on"); opened("harbour"); undo("put on, from inside the box"); s.shot("undo-4-inside")
s.end()