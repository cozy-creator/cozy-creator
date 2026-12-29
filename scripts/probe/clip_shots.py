"""cl-1887, on a box with shots of its own: does a box on a clip get the tool that changes it, with real clicks: put on, the line, a new video after all, Undo, an old box, a reload?"""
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
SEEN = "video_timeline"
plan = {"version": 2, "fps": {"num": 24, "den": 1}, "frames": 120, "shots": [{"id": "s1", "frames": 120, "prompt": "Fog over the pier"}], "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}]}
def shots(name): t = tool(name); return bool(((node(name).get(t) or {}) if t else {}).get(SEEN) or node(name).get(SEEN))
def state(what): say(what, "| notes:", p.locator(".note").all_inner_texts(), "| boxes:", {n: (tool(n), words(n), shots(n)) for n in nodes()})
for name, t, prompt in (("film", MAKES, "<harbour> in the rain"), ("film2", MAKES, "<harbour> in the rain"), ("auto", "cozy/auto", "<edit:harbour> in the rain")):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "video", "rewriter": "off", t: {"prompt": prompt, SEEN: plan}}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-500:].strip())
state("made")
def pick(t):
    p.locator(".tool-switcher-trigger").first.click(); p.wait_for_timeout(400); one = p.locator(f'[data-tool-option="{t}"], [data-tool-option="_/{t}"]').first; one.click(); p.wait_for_timeout(2500)
if "auto" in nodes() and shots("auto"):
    drop(MAKES, "auto"); state("H3 put on Auto with shots"); check("H3 put on a box with shots stays H3", tool("auto") == MAKES and shots("auto")); s.shot("shots-1-stays")
if shots("film"):
    opened("film"); s.shot("shots-2-its-page"); say("trigger on its page:", p.locator(".tool-switcher-trigger").count(), "line:", line().count()); check("no line on a box with shots", line().count() == 0)
    drop(EDITS, "film"); state("Edit put on by hand"); s.shot("shots-3-by-hand"); check("Edit by hand: Edit, no shots", tool("film") == EDITS and not shots("film"))
    b = p.locator(".note").last.get_by_role("button", name="Undo"); b.click() if b.count() else None; p.wait_for_timeout(2000); state("Undo"); check("Undo: H3 with its shots", tool("film") == MAKES and shots("film"))
    opened("film2")
    if p.locator(".tool-switcher-trigger").count():
        pick(EDITS); state("Edit from the menu"); s.shot("shots-4-menu"); check("Edit from the menu: Edit, no shots", tool("film2") == EDITS and not shots("film2"))
        p.locator('.history button[aria-label="Undo"]').first.click(); p.wait_for_timeout(2500); state("Undo in the box"); check("one Undo: H3 with its shots", tool("film2") == MAKES and shots("film2"))
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
