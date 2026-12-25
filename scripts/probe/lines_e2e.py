"""cl-1614: a package writes many lines and a picture; the machine is restarted in the middle, or not. Is the picture there, and each line once?"""
import hashlib, re, threading
from lib import *
h = Home("home-mine", os.environ["COZY_MINE"]); h.start()
d = T / "lines"; d.mkdir(); shutil.copy(Path(os.environ["COZY_MINE"]).parent / "hero_shot_workflow.wasm", d / "module.wasm")
(d / "cozy.toml").write_text('''[package]
name = "journeys/lines"
version = "0.1.0"
summary = "Writes lines and a picture"

[[functions]]
name = "lines"
accelerator = false
[functions.request]
fields = [
  { name = "lines", type = "int", wire = "required" },
  { name = "pause", type = "int", wire = "required" },
  { name = "at", type = "int", wire = "required" },
  { name = "tag", type = "int", wire = "required" },
]
[functions.result]
fields = [{ name = "said", type = "int" }]
''')
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
src = (HERE / "lines.rs").read_text(); body = src[src.index("= &[") + 4:src.index("];")]
PICTURE = bytes(ord(x[2]) if x.startswith("b'") else int(x, 0) for x in re.findall(r"b'.'|0x[0-9a-f]+|\d+", body)); say("the picture:", len(PICTURE), "bytes", PICTURE[:8])

TAG = 0
def go(p, lines, pause, at, then=None, after=0):
    global TAG; TAG += 1
    q = p.h.popen("run", f"{d}/module.wasm/lines", f"lines={lines}", f"pause={pause}", f"at={at}", f"tag={TAG}", "--json", cwd=p.dir); late = threading.Timer(120, q.kill); late.start(); seen, rid, last, beside = [], None, None, None
    for l in q.stdout:
        try: v = json.loads(l)
        except ValueError: say("  not JSON:", l[:200]); continue
        r = v.get("run"); last = r if isinstance(r, dict) else last; rid = rid or (r or {}).get("id") if isinstance(r, dict) else rid
        seen += re.findall(r"line (\d{4})", l) if "delta" not in str(v.get("type")) and not isinstance(r, dict) else []
        if then and not beside and len(seen) >= after: beside = threading.Thread(target=then); beside.start()
    q.wait(); late.cancel(); beside and beside.join(); err = q.stderr.read()[-400:].strip()
    return q.returncode, seen, last or {}, err

def look(p, tag, number, whole, lines, seen):
    show = p.cozy("run", "show", number, "--json").json() or {}; show = show.get("run", show); full = p.cozy("run", "show", number, "--full"); kept = re.findall(r"info: line (\d{4})", full.out)
    outputs = show.get("output") or show.get("outputs") or []; mine = PICTURE + b"%08d" % TAG; same = lambda root: [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file() and f.stat().st_size == len(mine) and f.read_bytes() == mine]; files = same(p.dir)
    to = T / f"out-{TAG}"; to.mkdir(); p.cozy("run", "show", number, "--output", to); got = same(to)
    ok = show.get("status") == ("completed" if whole else "failed") and len(outputs) == 1 and len(files) >= 1 and len(got) == 1 and kept == [f"{n:04}" for n in range(len(kept))] and (len(kept) == lines if whole else len(kept) > 0) and len(set(seen)) == len(seen)
    return ok, f"{show.get('status')}, {len(outputs)} outputs in `run show`, in the project's folder as {files[:2]}, {len(got)} written by `--output`, {len(kept)} lines kept, {len(set(kept))} of them different, {len(seen)} followed, {len(set(seen))} different; reason {str(show.get('reason'))[:160]}", show

for kind, plain in (("plain", True), ("encrypted", False)):
    p = Project(h, "lines-" + kind, plain)
    def killed(): say("  killed", h.kill()); time.sleep(0.5); h.start(); plain or say("  unlock", p.unlock().code)
    def restarted(): o = h.cozy("restart", timeout=90); say("  cozy restart:", o.code, (o.out + o.err)[-200:].strip()); plain or say("  unlock", p.unlock().code)
    for name, then in (("killed", killed), ("restarted", restarted)):
        code, seen, last, err = go(p, 400, 10, 60, then, 150); time.sleep(2)
        for _ in range(30):
            runs = p.runs(); mine = max(runs, key=lambda r: r.get("number") or 0) if runs else {}
            if mine.get("status") in ("completed", "failed", "canceled"): break
            time.sleep(1)
        ok, what, show = look(p, name, mine.get("number"), mine.get("status") == "completed", 400, seen); say(f"{kind}, the machine {name} in the middle: exit {code}; {what}; {err[-200:]}")
        check(f"{kind}, the machine {name} in the middle: the picture is there, each line once", ok, json.dumps(show)[:1500])
    for name, times, lines, pause, at in (("without a restart", 1, 400, 10, 200), ("the picture before the last line", 12, 40, 0, 39), ("in the middle, no pause", 12, 400, 0, 200), ("near the end, 1 ms", 12, 60, 1, 57)):
        good, bad = 0, []
        for _ in range(times):
            code, seen, last, err = go(p, lines, pause, at); number = last.get("number") or max(r.get("number") or 0 for r in p.runs()); ok, what, show = look(p, name, number, True, lines, seen); good += ok; ok or bad.append(f"exit {code}; {what}; {err[-200:]}")
        say(f"{kind}, {name}: {good} of {times}; the last: {what}"); check(f"{kind}, {name}: the picture is there, each line once, {times} times", good == times, bad[:3])
finish()
