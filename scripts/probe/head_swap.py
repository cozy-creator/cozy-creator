"""cl-1901: what the RC before saved with the head swap, opened by the new page: it opens, says so, and another edit is chosen with real clicks."""
import sys as _s
__import__("subprocess").run([_s.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True)
NEW, OLD = __import__("os").environ["COZY_MINE"], __import__("os").environ["COZY_RC"]
__import__("os").environ["COZY_MINE"] = OLD
from floor_page import *
import imageio_ffmpeg
at = T / "harbour.mp4"
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "gradients=s=640x360:r=24:d=5:c0=teal:c1=white:speed=0.02", "-pix_fmt", "yuv420p", str(at)], check=True)
s = Page(150); p = s.page; h = s.h; EDIT = "minimax-h3/edit"
def nodes(): v = (s.p.cozy("get", "--json").json() or {}).get("nodes") or {}; return v if isinstance(v, dict) else {n["name"]: n for n in v}
def node(name): v = (s.p.cozy("get", name, "--json").json() or {}).get("nodes") or {}; return v.get(name, {}) if isinstance(v, dict) else next((n for n in v if n["name"] == name), {})
def until(what, said, limit=30):
    t = time.time(); got = None
    while time.time() - t < limit:
        try:
            got = what()
            if got: break
        except Exception as e: got = str(e)[:200]
        p.wait_for_timeout(300)
    return check(said, got is True or (got and not isinstance(got, str)), got)
p.set_input_files("input.picker", [str(at)]); p.wait_for_timeout(3000); p.keyboard.press("Enter")
until(lambda: "harbour" in nodes(), "the clip is in the project", 90); p.wait_for_timeout(2500)
file = (node("harbour").get("takes") or [{}])[0].get("file", ""); sha = "sha256:" + Path(file).stem; say("clip:", file)
plan = {"version": 2, "fps": {"num": 24, "den": 1}, "frames": 120, "edit_sources": [{"id": "e1", "sha256": sha, "at": 0, "in": 0, "out": 120}], "shots": [{"id": "s1", "label": "Quay", "frames": 120, "prompt": "His face is a mask.", "edit_mode": "head_swap"}], "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}]}
for name, box in (("plain", {"kind": "video", "rewriter": "off", EDIT: {"plate": "<harbour>", "prompt": "His face is a mask.", "edit": "head_swap"}}), ("movie", {"kind": "video", "rewriter": "off", "minimax-h3/generate": {"prompt": "A quay."}, "video_timeline": plan})):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: box}), text=True, capture_output=True); say(name, o.returncode, (o.stdout + o.stderr)[-300:].strip())
say("saved by", s.p.cozy("--version").out.strip()); check("the version before saved both", node("plain").get(EDIT, {}).get("edit") == "head_swap" and node("movie")["video_timeline"]["shots"][0].get("edit_mode") == "head_swap")
h.kill(); f = h.dir / ".cozy/installed"; f.stat(); f.write_text(str(NEW)); h.binary = NEW; h.start(); check("Calcifer is the new one", os.readlink(f"/proc/{h.pid()}/exe") == str(NEW), os.readlink(f"/proc/{h.pid()}/exe")); p.goto(s.p.cozy("open", "--json").json()["url"]); p.locator(".canvas-root").wait_for(timeout=60000); s.base = p.url.split("?")[0].rstrip("/"); s.errors.clear(); s.bad.clear()
say("opened by", s.p.cozy("--version").out.strip()); check("it opens, with both boxes", {"plain", "movie", "harbour"} <= set(nodes()), list(nodes()))
gone = lambda: p.locator(".gone-choice")
def opened(name): p.goto(f"{s.base}/nodes/{name}"); p.locator(".focus-viewport").first.wait_for(timeout=60000); p.wait_for_timeout(3000)
opened("plain"); s.shot("gone-1-as-opened"); say("errors:", s.errors, s.bad, p.url)
until(lambda: gone().count() == 1, "the box says that it's gone"); say("says:", gone().inner_text().replace("\n", " | ")); s.shot("gone-1-box")
check("and offers what there is", gone().locator("option").all_inner_texts()[1:] == ["Character swap", "Motion transfer", "Style transfer", "VFX edit"], gone().locator("option").all_inner_texts())
top = gone().bounding_box(); check("without scrolling", top and top["y"] + top["height"] < 880, top)
SAYS = "plain can't render until you choose its Edit (Character swap, Motion transfer, Style transfer or VFX edit). It was Head swap, which MiniMax H3 no longer has."
o = s.p.cozy("render", "plain", "--json", timeout=40); say("cozy render plain:", o.code, (o.out + o.err)[-600:]); check("cozy render refuses it at once", o.code not in (0, "timeout") and SAYS in o.out + o.err)
s.render(); until(lambda: SAYS in " ".join(p.locator("body").all_inner_texts()), "Render in the page says so, too"); s.shot("gone-2-refused"); check("nothing waits", not s.p.runs() and "Waiting for a machine" not in p.inner_text("body"))
gone().locator("select").select_option(label="Style transfer"); until(lambda: node("plain")[EDIT].get("edit") == "style_transfer", "one chosen is saved"); check("and the question goes", gone().count() == 0); s.shot("gone-3-chosen")
until(lambda: "style_transfer:" in node("plain")[EDIT]["prompt"], "its LoRA's word comes with it")
for _ in range(2): p.locator('.history button[aria-label="Undo"]').first.click(); p.wait_for_timeout(1500)
until(lambda: node("plain")[EDIT].get("edit") == "head_swap", "Undo of the word and of the choice has it back"); until(lambda: gone().count() == 1, "and it's asked again")
opened("movie"); s.shot("gone-4-timeline"); say("page:", p.inner_text("body").replace("\n", " ")[:900])
check("the timeline says why it isn't made", "It was Head swap, which MiniMax H3 no longer has." in p.inner_text("body") + " ".join(p.locator("[title]").evaluate_all("(all) => all.map((e) => e.title)")))
if not gone().count(): p.locator('[data-shot-id="s1"]').first.click(); p.wait_for_timeout(1200)
until(lambda: gone().count() == 1, "its shot asks for another"); s.shot("gone-5-shot")
gone().locator("select").select_option(label="Character swap"); until(lambda: node("movie")["video_timeline"]["shots"][0].get("edit_mode") == "character_swap", "one chosen is saved for the shot"); check("and the question goes there, too", gone().count() == 0); p.wait_for_timeout(1500); s.shot("gone-6-shot-chosen")
check("nothing refuses the timeline now", "no longer has" not in p.inner_text("body"))
o = s.p.cozy("run", EDIT, "prompt=His face is a mask.", "edit=head_swap", "--json", timeout=60); say("cozy run edit=head_swap:", o.code, (o.out + o.err)[-700:]); check("cozy run refuses it in words", o.code != 0 and "character_swap|motion_transfer|style_transfer|vfx_edit" in o.out + o.err and "is not one" in o.out + o.err)
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
