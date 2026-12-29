"""cl-1887: does a box on a clip get the tool that changes it, with real clicks: put on, the line, a new video after all, Undo, an old box, a reload?"""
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
note = lambda: p.locator(".note").filter(has_text="This changes your clip").first
drop(MAKES, "harbour"); until(lambda: tool("harbour") == EDITS, "MiniMax H3 put on a clip: the box has MiniMax H3 Edit"); say("harbour:", node("harbour").get(EDITS))
check("the note says so", note().count() and "so it's MiniMax H3 Edit" in note().inner_text(), p.locator(".note").all_inner_texts()); s.shot("clip-1-put-on")
note().get_by_role("button", name="Make a new video from it").click(); until(lambda: tool("harbour") == MAKES, "a click makes a new video after all"); say("harbour:", node("harbour").get(MAKES))
check("from the clip, as a plain mention", words("harbour") in ("<self.1>", "<harbour.1>"), words("harbour")); p.wait_for_timeout(800); s.shot("clip-2-a-new-video")
def undo(): p.locator('.history button[aria-label="Undo"]').first.click(); p.wait_for_timeout(1500)
def undo_said(): b = p.locator(".note").last.get_by_role("button", name="Undo"); say("undo of:", p.locator(".note").last.inner_text().replace("\n", " | ")); b.click(); p.wait_for_timeout(1500)
undo_said(); until(lambda: tool("harbour") == EDITS, "Undo in its note: Edit again"); say("harbour:", node("harbour").get(EDITS))
drop(MAKES, "parade"); until(lambda: tool("parade") == EDITS, "the other clip gets Edit too"); undo_said(); until(lambda: tool("parade") is None, "Undo in that note: the clip as it was"); check("both clips still there", {"harbour", "parade"} <= set(nodes()), list(nodes()))
for name, prompt, more in (("coat", "<harbour:0-96> with a blue coat", {}), ("old", "<edit:harbour> in the rain", {}), ("long", "<parade> at night", {}), ("menu", "<harbour:0-96> with a blue coat", {}), ("two", "<harbour> then <parade>", {})):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "video", "rewriter": "off", MAKES: {"prompt": prompt, **more}}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-200:].strip())
line = lambda: p.locator(".clip-line")
def opened(name): p.goto(f"{s.base}/nodes/{name}"); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(2500)
opened("coat"); until(lambda: line().count() == 1, "a box that mentions one clip has the line"); say("the line:", line().inner_text().replace("\n", " | ")); s.shot("clip-3-the-line")
line().get_by_role("button", name="Use MiniMax H3 Edit").click(); until(lambda: tool("coat") == EDITS, "its button puts Edit there")
check("the clip is the one to edit, trim and all", (words("coat") or "").lower().startswith("<edit:harbour:0-96> with a blue coat"), words("coat")); check("the line is gone", line().count() == 0); until(lambda: "vfx_edit:" in (words("coat") or ""), "its LoRA's word came with it"); p.wait_for_timeout(600); s.shot("clip-4-edit")
undo(); until(lambda: tool("coat") == MAKES and words("coat") == "<harbour:0-96> with a blue coat", "one Undo takes back both"); say("coat:", words("coat"))
opened("menu"); p.locator(".tool-switcher-trigger").first.click(); p.locator('[data-tool-option="minimax-h3/edit"], [data-tool-option="_/minimax-h3/edit"]').first.click(); until(lambda: tool("menu") == EDITS and "<edit:harbour:0-96>" in (words("menu") or "").lower(), "the model menu does the same"); until(lambda: "vfx_edit:" in (words("menu") or ""), "and brings the word"); undo(); until(lambda: tool("menu") == MAKES and words("menu") == "<harbour:0-96> with a blue coat", "one Undo there too"); say("menu:", words("menu"))
opened("old"); until(lambda: line().count() == 1, "an old box with the mark has the line"); s.shot("clip-5-an-old-box"); p.reload(); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(2500); check("after a reload too", line().count() == 1)
line().get_by_role("button", name="Close").click(); p.wait_for_timeout(500); check("closed, it goes", line().count() == 0); p.reload(); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(2500); check("and stays away after a reload", line().count() == 0)
opened("long"); until(lambda: line().count() == 1, "another box has it still"); check("a longer clip: its first 15 s", "It edits the first 15 s." in line().inner_text(), line().inner_text()); s.shot("clip-6-a-longer-clip")
opened("two"); check("two clips: no line", line().count() == 0, line().all_inner_texts())
o = s.p.cozy("run", MAKES, "prompt=<edit:harbour> in the rain", "--json", timeout=45); say("cozy run:", o.code, (o.out + o.err)[-1500:])
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
