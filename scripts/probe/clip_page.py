"""cl-1887 in the page, with real clicks: MiniMax H3 put on a clip, Undo of each step, a longer clip, a tool somebody picks, a clip that's a reference, the line and its button, an old box, a reload, two clips, a box with shots."""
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
def opened(name): p.goto(f"{s.base}/nodes/{name}"); p.locator(".focus-viewport, .video-timeline, [class*=timeline]").first.wait_for(timeout=60000); p.wait_for_timeout(2500)
SEEN = "video_timeline"
plan = {"version": 2, "fps": {"num": 24, "den": 1}, "frames": 120, "shots": [{"id": "s1", "frames": 120, "prompt": "Fog over the pier"}], "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}]}
def low(name): return (words(name) or "").lower()
def undo(): p.locator('.history button[aria-label="Undo"]').first.click(); p.wait_for_timeout(1500)
def pick(t): p.locator(".tool-switcher-trigger").first.click(); p.wait_for_timeout(400); p.locator(f'[data-tool-option="{t}"], [data-tool-option="_/{t}"]').first.click(); p.wait_for_timeout(1500)
note = lambda: p.locator(".note").filter(has_text=re.compile("changes your clip"))
drop(MAKES, "harbour"); until(lambda: tool("harbour") == EDITS, "MiniMax H3 put on a clip: the box has MiniMax H3 Edit"); check("the clip is the one to edit", low("harbour") == "<edit:self.1>", node("harbour"))
check("one note, which says so", p.locator(".note").count() == 1 and "so it's MiniMax H3 Edit" in note().first.inner_text(), p.locator(".note").all_inner_texts()); s.shot("clip-1-put-on")
note().first.get_by_role("button", name="Undo").click(); until(lambda: tool("harbour") == MAKES, "Undo gives back the tool that was picked"); check("and the clip as a plain mention", words("harbour") == "<self.1>", node("harbour")); p.wait_for_timeout(1500); check("nothing switches it again", tool("harbour") == MAKES); s.shot("clip-2-undone")
opened("harbour"); p.get_by_role("button", name="New Take").first.click(); p.wait_for_timeout(1500); s.shot("clip-2b-its-page"); check("the line is there, and only offers", line().count() == 1 and tool("harbour") == MAKES); say("harbour as the page leaves it:", json.dumps(node("harbour"))); undo(); until(lambda: tool("harbour") is None, "one more Undo, in the box: the clip as it was"); check("both clips still there", {"harbour", "parade"} <= set(nodes()), list(nodes()))
drop(MAKES, "parade"); until(lambda: tool("parade") == EDITS, "a longer clip gets Edit too"); check("its first 15 s are said", "MiniMax H3 Edit changes your clip's first 15 s" in note().first.inner_text(), p.locator(".note").all_inner_texts()); s.shot("clip-3-a-longer-one")
for name, t, held in (("coat", MAKES, {"prompt": "<harbour:0-96> with a blue coat"}), ("menu", MAKES, {"prompt": "<harbour:0-96> with a blue coat"}), ("moon", MAKES, {"prompt": "a film like <harbour>, but on the moon"}), ("back", EDITS, {"prompt": "<edit:harbour> in the rain"}), ("old", MAKES, {"prompt": "<edit:harbour> in the rain"}),
        ("two", MAKES, {"prompt": "<harbour> then <parade>"}), ("film", MAKES, {"prompt": "<harbour> in the rain"}), ("last", MAKES, {"prompt": "the boat sails on from <harbour:last>"})):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "video", "rewriter": "off", t: held}}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-160:].strip())
import urllib.request
def patch(name, body):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); req = urllib.request.Request(f"http://{held['address']}/v1/projects/{s.base.split('/p/')[1].split('/')[0]}/assets/{name}", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method="PATCH")
    try:
        with urllib.request.urlopen(req, timeout=60) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:400].decode()
def shots(name): return SEEN in node(name) and node(name)[SEEN] is not None
for name in ("film",): got = patch(name, {"fields": {SEEN: plan}}); say(name, "gets its shots:", got[0], str(got[1])[:300])
opened("coat"); until(lambda: line().count() == 1, "a box that mentions one clip has the line"); say("the line:", line().inner_text().replace("\n", " | ")); s.shot("clip-4-the-line")
line().get_by_role("button", name="Use MiniMax H3 Edit").click(); until(lambda: tool("coat") == EDITS, "its button puts Edit there"); check("trim and all", low("coat") == "<edit:harbour:0-96> with a blue coat", words("coat")); check("the line is gone", line().count() == 0)
p.wait_for_timeout(5000); check("no kind's word comes while the kind is open", low("coat") == "<edit:harbour:0-96> with a blue coat", words("coat")); s.shot("clip-5-edit")
undo(); until(lambda: tool("coat") == MAKES and words("coat") == "<harbour:0-96> with a blue coat", "one Undo takes back both")
opened("menu"); pick(EDITS); until(lambda: tool("menu") == EDITS and low("menu") == "<edit:harbour:0-96> with a blue coat", "the model menu does the same"); undo(); until(lambda: tool("menu") == MAKES and words("menu") == "<harbour:0-96> with a blue coat", "one Undo there too")
opened("back"); pick(MAKES); until(lambda: tool("back") == MAKES, "MiniMax H3 picked on a box that has a tool"); p.wait_for_timeout(2500); check("stays, and the mark is gone", tool("back") == MAKES and words("back") == "<harbour> in the rain", node("back")); check("no note of a switch", note().count() == 0, p.locator(".note").all_inner_texts()); s.shot("clip-6-picked-stays")
opened("moon"); p.wait_for_timeout(1500); check("a clip that's a reference: nothing switches", tool("moon") == MAKES and words("moon") == "a film like <harbour>, but on the moon", node("moon")); check("only the line", line().count() == 1); s.shot("clip-7-a-reference")
line().get_by_role("button", name="Close").click(); p.wait_for_timeout(500); check("closed, it goes", line().count() == 0); opened("old"); until(lambda: line().count() == 1, "an old box with the mark has it"); s.shot("clip-8-an-old-box")
opened("two"); check("two clips: no line", line().count() == 0, line().all_inner_texts()); opened("film"); s.shot("clip-9-shots"); check("a box with shots: no line", shots("film") and line().count() == 0, node("film"))
got = patch("harbour", {"fields": {"prompt": "a film like <parade>, but on the moon"}}); say("words left on the clip:", got[0]); drop(MAKES, "harbour"); until(lambda: tool("harbour") == MAKES, "MiniMax H3 put on a clip whose words mention another"); p.wait_for_timeout(2500); check("stays: that one is a reference", tool("harbour") == MAKES and words("harbour") == "<self.1> a film like <parade>, but on the moon" and note().count() == 0, node("harbour")); s.shot("clip-9b-another-clip")
opened("harbour"); undo(); until(lambda: tool("harbour") is None, "and off again")
opened("last"); check("one frame of a clip is a picture: no line", line().count() == 0, line().all_inner_texts())
got = patch("harbour", {"fields": {SEEN: plan}}); say("the clip gets shots:", got[0]); drop(MAKES, "harbour"); until(lambda: tool("harbour") == MAKES, "MiniMax H3 put on a clip with shots of its own"); p.wait_for_timeout(2500); check("stays, with its shots, and no note of a switch", tool("harbour") == MAKES and shots("harbour") and note().count() == 0, (node("harbour"), p.locator(".note").all_inner_texts())); s.shot("clip-10-shots-stay")
say("boxes:", {n: (tool(n), words(n)) for n in nodes()})
o = s.p.cozy("run", MAKES, "prompt=<edit:harbour> in the rain", "--json", timeout=45); say("cozy run:", o.code, (o.out + o.err)[-1500:])
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
