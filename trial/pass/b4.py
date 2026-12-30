"""b4.py <cozy> <folder>: what came in last, for the first time together on a card (T alone): the director's loop over two shots (#6463, #6506) while words with a size are typed into another box (#6239, #6394), whose rewrite waits in
the queue (#6391) and whose render goes ahead of it; then an edit that keeps its picture's size to the pixel. All in the real page. ON: the machine (`local`; `mock-gpu` in the trial).
WRONG: something refuses, fails, hangs, or doesn't do what was asked. LOOK: what somebody has to see with their own eyes; Qwen4 not content with a film is one of these, no fault of this row."""
from common import *
import struct
ON, HERE, PW = os.environ.get("ON", "local"), Path(__file__).parent, "/opt/room/pw"; bad = []
def wrong(*a): bad.append(1); say("WRONG", *a)
def is_(what, ok, more=""): say("ok    ", what, more) if ok else wrong(what, more)
def words(s): return f"integrated_multimodal_description:\n[Shot 1] [0:00] {s} Every visible person remains silent with lips closed.\noverall_soundscape:\nQuiet surroundings.\nnon_diegetic_music:\nN/A"
WHO = "Wanda"; SHOTS = ["Wanda, a woman in her fifties with a silver pixie cut, a teal quilted coat and a long yellow scarf, unlocks a small glasshouse full of lemon trees and turns to the camera, medium shot.",
                        "Wanda sits on an upturned crate in front of a brick wall and peels a lemon, medium close-up from the front, the camera stands still."]
SAYS = f"Please propose a director loop for both shots, with one second try each. It has to be the very same {WHO} in both. Once s1 is good, take {WHO} over from its film into s2 before you render s2, so that H3 sees it. Leave both scripts as they are. I'm easy to please otherwise."
def size(f): # of a picture, without anything installed
    p = subprocess.run(["python3", "-I", "-c", "import sys; from PIL import Image; print(*Image.open(sys.argv[1]).size)", str(f)], capture_output=True, text=True); return tuple(map(int, p.stdout.split())) if p.returncode == 0 else (0, 0)
say(cozy("--version", at=OUT).stdout.strip(), f"{left():.0f} s"); cozy("config", "set", "machine.models_budget", "500GB", "-y", at=OUT, quiet=True)
ID = new(); P = OUT / "project"; cozy("machine", "use", ON); A = f"/v1/projects/{ID}/assets"
subprocess.run(["python3", "-I", "-c", "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').resize((1003, 757)).save(sys.argv[2])", str(given("scene")), str(OUT / "odd.png")], check=True)
plan = {"version": 2, "fps": {"num": 24, "den": 1}, "frames": 240, "shots": [{"id": f"s{i+1}", "label": f"Shot {i+1}", "frames": 120, "prompt": words(s), "seed": 3400 + i} for i, s in enumerate(SHOTS)], "clips": [{"id": f"c{i+1}", "shot_id": f"s{i+1}", "track": "V1", "at": 120 * i, "in": 0, "out": 120} for i in range(2)]}
(OUT / "boxes.json").write_text(json.dumps({"Scene": {"kind": "image", "takes": [{"file": str(OUT / "odd.png")}]}, "Poster": {"kind": "image", FN.get("klein_box", FN["klein"]): {"prompt": "", "seed": 3410}}, "Retouch": {"kind": "image", FN.get("klein_box", FN["klein"]): {"prompt": "<edit:Scene> Make the cardigan dark red. Keep the exact size of the original picture.", "seed": 3411}}}))
is_("the boxes", cozy("apply", "-f", OUT / "boxes.json").returncode == 0); is_("the film's box", http("POST", A, {"name": "Film", "exact": True, "kind": "video", "tool": FN.get("film_box", FN["film"]), "fields": {"turbo": True, "video_timeline": plan}}) is not None)
def loop(): return (http("GET", A + "/Film/director", most=30) or {}).get("loop_state") or {}
def runs(): return [r for v in lines(cozy("run", "ls", "--all", "--limit", "0", "--json", quiet=True).stdout) for r in (v.get("runs") or [])]
def picture(box): # its newest take: file and size
    v = dig(lines(cozy("get", box, "--takes", "--full", "--json").stdout), "takes") or {}; f = [x for x in re.findall(r'"(?:file|path)": ?"([^"]+\.(?:webp|png|jpg))"', json.dumps(v))]; f = [P / x if not x.startswith("/") else Path(x) for x in f]; f = [x for x in f if x.exists()]; return (f[-1], size(f[-1])) if f else (None, (0, 0))
(OUT / "words.txt").write_text(SAYS); said = cozy("open", "--port", "8977", "--json", at=P).stdout; url = next(iter(re.findall(r'"url": ?"(http[^"]+)"', said)), ""); url or wrong("no page:", said[-300:])
log = open(OUT / "page.txt", "w"); page = subprocess.Popen([f"{PW}/node/bin/node", str(HERE / "page.js"), url, str(OUT), str(int(left() - 60)), ON], stdout=log, stderr=log, env={**ENV, "PLAYWRIGHT_BROWSERS_PATH": f"{PW}/browsers"})
def told(): return (OUT / "page.txt").read_text(errors="replace")
last, asked, poster, done, a0 = None, None, None, {}, time.time()
while left() > 75: # follow the loop, and render the other box as soon as its words are typed
    if page.poll() is not None: wrong("the page ended early:", told()[-500:].replace("\n", " ")); break
    if not (OUT / "started").exists(): time.sleep(.5); continue
    s = loop(); now = (s.get("status"), s.get("current_shot_id"), s.get("renders_used"), s.get("status_message"))
    if now != last: say("loop ·", *[str(x)[:200] for x in now]); last = now
    if not (OUT / "making").exists() and any(FN["film"].split("/")[0] in r.get("target", "") and r.get("status") != "queued" for r in runs()): (OUT / "making").touch(); say("the first shot is being made")
    if (OUT / "typed").exists() and asked is None:
        time.sleep(4); q = [(r.get("target"), r.get("status"), r.get("waiting")) for r in runs() if r.get("status") in ("queued", "in_progress")]; say("SHOWN  in the queue 4 s after the last word:", json.dumps(q)[:500]); asked = time.time()
        poster = subprocess.Popen([COZY, "render", "Poster", "--on", ON, "--json", "-y"], cwd=P, env=ENV, stdin=subprocess.DEVNULL, stdout=open(OUT / "poster.txt", "w"), stderr=subprocess.STDOUT)
    if poster and "poster" not in done and poster.poll() is not None: done["poster"] = time.time() - asked; say(f"the poster's render ended with {poster.returncode} after {done['poster']:.0f} s, the loop is at", s.get("current_shot_id"), s.get("status"))
    if s.get("status") not in ("running", "pausing", "proposed", None) and "loop" not in done: done["loop"] = s; say(f"the loop is over after {time.time() - a0:.0f} s")
    if "loop" in done and "poster" in done: break
    time.sleep(1)
(OUT / "enough").touch(); s = done.get("loop") or loop(); t = http("GET", A + "/Film/director") or {}; (OUT / "thread.json").write_text(json.dumps(t, indent=1)); films = {f.get("shot") for f in ((http("GET", A + "/Film") or {}).get("asset") or {}).get("films") or []}
is_("the loop came to an end of its own", s.get("status") in ("completed", "needs_choice", "budget_reached"), f"{s.get('status')}: {s.get('status_message')}, {s.get('renders_used')} renders, {json.dumps(s.get('attempts_by_shot'))}"); s.get("status") == "completed" or say("LOOK   Qwen4 wasn't content, or it stopped:", str(s.get("status_message"))[:300])
is_("a film of each shot", films >= {"s1", "s2"}, str(films)); seen = json.dumps(plan) != json.dumps(((dig(http("GET", A + "/Film"), "video_timeline") or {}).get("video_timeline"))); shots = (dig(http("GET", A + "/Film"), "video_timeline") or {}).get("video_timeline", {}).get("shots") or []; over = [[r.get("label"), r.get("subject")] for x in shots[1:] for r in x.get("refs") or []]; say("SHOWN  taken over into the second shot:", json.dumps(over)[:300]); over or say("LOOK   nobody was taken over, though it was asked for")
is_("the poster is made", poster is not None and poster.poll() == 0, (OUT / "poster.txt").read_text()[-300:].replace("\n", " ") if poster and poster.poll() else ""); f, (w, h) = picture("Poster"); is_("it has the size and shape that its words ask for: 1 to 2, about 2 megapixels", bool(h) and abs(w / h - .5) < .04 and 1.6e6 < w * h < 2.4e6, f"{w} x {h}")
if left() > 40:
    p = cozy("render", "Retouch", "--on", ON, "--json", "-y"); (OUT / "retouch.txt").write_text(p.stdout + p.stderr); f, got = picture("Retouch"); is_("the edit is made and keeps its picture's size to the pixel", p.returncode == 0 and got == (1003, 757), f"{got[0]} x {got[1]}")
try: page.wait(max(5, min(45, left())))
except subprocess.TimeoutExpired: page.kill(); wrong("the page didn't come to its end")
print(told(), flush=True); "WRONG" in told() and bad.append(1)
R = runs(); (OUT / "runs.json").write_text(json.dumps(R, indent=1)); say("SHOWN  the runs:", json.dumps([[r.get("number"), r.get("target", "").split("@")[0], r.get("status"), r.get("machine"), round(((r.get("settled_at_ms") or 0) - (r.get("started_at_ms") or 0)) / 1000, 1)] for r in sorted(R, key=lambda r: r.get("number") or 0)]))
broken = [r for r in R if r.get("status") == "failed"]; is_("no run failed", not broken, json.dumps([[r.get("target"), r.get("reason") or r.get("failure")] for r in broken])[:400]); left_ = [r for r in R if r.get("status") in ("queued", "in_progress")]; is_("nothing is left in the queue", not left_, json.dumps([[r.get("target"), r.get("status"), r.get("waiting")] for r in left_])[:300]); is_("all of it ran on " + ON, {r.get("machine") for r in R if r.get("machine")} <= {ON}, str({r.get("machine") for r in R}))
e = errors(); is_("nothing broke in the logs", not [x for x in e if "panicked" in x or "emory" in x], json.dumps(e)[:500]); say("LOOK at: page-*.png, the films in project/files,", str(f)); say("B4 IS WHOLE" if "loop" in done and "poster" in done else "it was cut short")
