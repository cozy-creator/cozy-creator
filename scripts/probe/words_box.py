"""cl-1912 in the page, with real clicks: a model put on a clip, the models' menu, what a box says of its words, its one button, a keyword typed after <, a refusal, another model, a box with shots, a reload."""
import sys as _s
subprocess_ = __import__("subprocess"); subprocess_.run([_s.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True)
from floor_page import *
import imageio_ffmpeg, urllib.request
FF = imageio_ffmpeg.get_ffmpeg_exe()
def film(name, seconds, hue):
    at = T / f"{name}.mp4"
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"gradients=s=640x360:r=24:d={seconds}:c0={hue}:c1=white:speed=0.02", "-vf", "drawbox=x='100+40*t':y=150:w=90:h=60:color=brown:t=fill", "-pix_fmt", "yuv420p", str(at)], check=True); return str(at)
def photo(name, hue):
    at = T / f"{name}.png"; subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"color={hue}:s=640x480", "-frames:v", "1", str(at)], check=True); return str(at)
H3, LTX = "minimax-h3", "ltx-2.5"
s = Page(150); p = s.page; h = s.h
p.set_input_files("input.picker", [film("harbour", 8, "teal"), film("parade", 6, "orange"), photo("keeper", "navy")])
def nodes(): v = (s.p.cozy("get", "--json").json() or {}).get("nodes") or {}; return v if isinstance(v, dict) else {n["name"]: n for n in v}
def node(name): v = (s.p.cozy("get", name, "--json").json() or {}).get("nodes") or {}; return v.get(name, {}) if isinstance(v, dict) else next((n for n in v if n["name"] == name), {})
def tool(name): return next((k for k in node(name) if "/" in k or k in (H3, LTX)), None)
def words(name): n = node(name); return (n.get(tool(name)) or {}).get("prompt")
def until(what, said, limit=30):
    t = time.time(); got = None
    while time.time() - t < limit:
        try:
            got = what()
            if got: break
        except Exception as e: got = str(e)[:200]
        p.wait_for_timeout(300)
    return check(said, got is True or (got and not isinstance(got, str)), got)
def ask(path, body=None, method=None):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); req = urllib.request.Request(f"http://{held['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:400].decode()
PROJECT = lambda: "/v1/projects/" + s.base.split("/p/")[1].split("/")[0]
def runs(name): return next((a.get("runs") for a in ask(PROJECT())[1]["assets"] if a["name"] == name), None)
until(lambda: {"harbour", "parade", "keeper"} <= set(nodes()), "two clips and a picture are in the project", 90); p.wait_for_timeout(2500)
def ready(): p.locator(".canvas-root").wait_for(timeout=30000); p.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=60000); p.wait_for_timeout(1200)
line = lambda: p.locator(".runs-line")
said = lambda: line().first.inner_text().replace("\n", " ") if line().count() else None
def opened(name): p.goto(f"{s.base}/nodes/{name}"); p.locator(".focus-viewport, .video-timeline, [class*=timeline]").first.wait_for(timeout=60000); p.wait_for_timeout(2500)
def undo(): p.locator('.history button[aria-label="Undo"]').first.click(); p.wait_for_timeout(1500)
def menu(): p.locator(".tool-switcher-trigger").first.click(); p.wait_for_timeout(500); return p.locator("[data-tool-option]").evaluate_all("(all) => all.map((e) => [e.dataset.toolOption, e.innerText.split('\\n')[0]])")
def pick(t): menu(); p.locator(f'[data-tool-option="{t}"]').first.click(); p.wait_for_timeout(1500)
tools = ask("/v1/tools")[1]["tools"]; say("models:", [(t["id"], t["makes"]) for t in tools if not t.get("function")]); say("offered:", [t["id"] for t in tools if not t.get("hidden_in_palette")])

p.goto(s.base); ready(); panel = p.locator("aside.tools li[data-entry]"); kinds = panel.evaluate_all("(all) => all.map((e) => e.innerText.trim())"); say("the menu:", kinds); s.shot("words-0-menu")
check("the menu has kinds of boxes only", kinds and not any("MiniMax" in k or "Upscale" in k or "LTX" in k for k in kinds), kinds)
opened("harbour"); new = p.get_by_role("button", name="New Take").first; check("a dropped clip can have a new take", new.count() == 1); new.click()
until(lambda: tool("harbour") == H3, "New Take gives the clip a model"); check("the clip is the one to change", (words("harbour") or "").lower() == "<edit:self.1>", node("harbour")); until(lambda: (runs("harbour") or {}).get("tool") == "minimax-h3/edit", "and an edit runs"); check("its words can be written", p.locator('[contenteditable]:not([contenteditable="false"])').count() >= 1); s.shot("words-1-put-on")
undo(); until(lambda: tool("harbour") is None, "one Undo takes it off"); say("harbour:", node("harbour")); s.shot("words-1b-undone")
for name, held in (("coat", "<harbour:0-96> with a blue coat"), ("moon", "a film like <harbour>, but on the moon"), ("two", "<harbour> then <parade>"), ("fog", "Fog over the pier"), ("dance", "<Motion:harbour> <keeper>"), ("alone", "<Motion:harbour>"), ("sharp", "<Upscale:harbour>"), ("last", "the boat sails on from <harbour:last>")):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps({name: {"kind": "video", "rewriter": "off", H3: {"prompt": held}}}), text=True, capture_output=True)
    check(f"{name}: written with the model as its tool", o.returncode == 0, (o.stdout + o.stderr)[-300:].strip()); say(name, runs(name))
for name, want in (("coat", "minimax-h3/generate"), ("moon", "minimax-h3/generate"), ("fog", "minimax-h3/generate"), ("dance", "minimax-h3/edit"), ("sharp", "minimax-h3/upscale"), ("last", "minimax-h3/generate")): check(f"{name} runs {want}", (runs(name) or {}).get("tool") == want, runs(name))
check("a keyword without what it needs is refused", "also needs" in ((runs("alone") or {}).get("refused") or ""), runs("alone"))

opened("coat"); until(lambda: line().count() == 1, "a box that only mentions a clip says what it's taken for"); say("the line:", said()); check("a new video, with the clip as a reference", "Makes a new video, with <harbour> as a reference." in (said() or ""), said()); s.shot("words-2-the-line")
line().get_by_role("button", name="Change this clip").click(); until(lambda: words("coat") == "<Edit:harbour:0-96> with a blue coat", "one click: the clip itself is changed, trim and all"); check("the line is gone", line().count() == 0, said()); until(lambda: (runs("coat") or {}).get("tool") == "minimax-h3/edit", "and an edit runs"); check("the model is the same", tool("coat") == H3); s.shot("words-3-changed")
undo(); until(lambda: words("coat") == "<harbour:0-96> with a blue coat", "one Undo takes it back")
opts = menu(); say("the model's menu:", opts); s.shot("words-4-models"); ids = [o[0] for o in opts]; check("only models", ids and all("/" not in o or o == "cozy/auto" for o in ids) and H3 in ids and LTX in ids, ids); p.keyboard.press("Escape"); p.mouse.click(5, 5); p.wait_for_timeout(500)
opened("coat"); pick(LTX); until(lambda: tool("coat") == LTX, "another model"); check("the words stay", words("coat") == "<harbour:0-96> with a blue coat", words("coat")); s.shot("words-5-another-model"); pick(H3); until(lambda: tool("coat") == H3 and words("coat") == "<harbour:0-96> with a blue coat", "and back")
opened("two"); check("two clips: both references, no button", "as references" in (said() or "") and line().get_by_role("button").count() == 0, said()); s.shot("words-6-two")
opened("alone"); until(lambda: "also needs" in (said() or ""), "the refusal stands under the box"); say(said()); s.shot("words-7-refused")
opened("dance"); check("the kind that comes with the word is shown", "Motion transfer" in p.locator("body").inner_text() and "VFX edit" not in p.locator("body").inner_text())
for name in ("dance", "sharp", "last"): opened(name); check(f"{name}: nothing to say", line().count() == 0, said()); s.shot(f"words-8-{name}")

opened("fog"); box = p.locator('[contenteditable]:not([contenteditable="false"])').first; box.click(); p.keyboard.press("Control+End"); p.keyboard.type(" as in <Mo", delay=60); p.wait_for_timeout(1000)
offers = lambda: p.locator(".name-menu li").evaluate_all("(all) => all.map((e) => e.innerText.replace(/\\n/g, ' '))"); say("offered after <Mo:", offers()); check("the model's keyword is offered, on the clips alone", "Motion harbour" in offers() and not any("keeper" in o or "Motion:last" in o for o in offers()), offers()); s.shot("words-9-offered")
p.locator(".name-menu li").filter(has_text=re.compile(r"Motion\s*harbour")).first.dispatch_event("mousedown"); p.wait_for_timeout(800); p.keyboard.type("<kee", delay=60); p.wait_for_timeout(800); say("offered after <kee:", offers()); p.keyboard.press("Enter"); p.wait_for_timeout(500); p.mouse.click(5, 300); p.wait_for_timeout(2000)
until(lambda: "<Motion:harbour>" in (words("fog") or ""), "chosen, it's in the words"); p.wait_for_timeout(5000); check("and nothing else is", (words("fog") or "").rstrip().endswith("<Motion:harbour> <keeper>"), words("fog")); say("fog:", words("fog"), runs("fog")); s.shot("words-10-typed"); p.reload(); p.wait_for_timeout(4000); check("after a reload too", "<Motion:harbour>" in (words("fog") or "") and p.locator('[data-mention="Motion:harbour"]').count() >= 1, words("fog")); s.shot("words-11-reload")
plan = {"version": 2, "fps": {"num": 24, "den": 1}, "frames": 120, "shots": [{"id": "s1", "frames": 120, "prompt": "Fog over <harbour>"}], "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}]}
say("shots:", ask(f"{PROJECT()}/assets/moon", {"fields": {"video_timeline": plan}}, "PATCH")[0]); opened("moon"); check("a box with shots says nothing of its own words", line().count() == 0, said()); s.shot("words-12-shots")
for asked in (["run", H3, "<Motion:harbour> <keeper>", "--no-enhance"], ["run", H3, "a fox crosses a frozen lake"], ["run", H3, "<Motion:harbour>"], ["run", H3, "<Orbit:keeper>"]):
    o = s.p.cozy(*asked, "--json", timeout=60); say("cozy", " ".join(asked), "→", o.code, (o.out + o.err)[-700:])
say("boxes:", {n: (tool(n), words(n)) for n in nodes()})
check("no 5xx", not s.bad, s.bad); check("no console errors", not s.errors, s.errors[:5]); s.end()
