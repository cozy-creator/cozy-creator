"""cl-1659: the computer goes off after each commit that a question makes in its project's database, from before it's asked until its answer is there. Is it answered exactly once after the start, with nothing said of a fault? With the engine's and Calcifer's own lists as they were before the question, and as they are at its end: they can be behind the project, or ahead of it."""
import sqlite3
from pathlib import Path
source = (Path(__file__).with_name("enc_many.py")).read_text(); os_environ = __import__("os").environ; os_environ.update(KINDS="none")
exec(source.split("(T / \"projects\").mkdir(exist_ok=True); image")[0]); (T / "projects").mkdir(exist_ok=True)
SIDE = os.environ.get("SIDE", "rc"); h = HOMES[SIDE]; import wasmtime
(d/"module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE/"paint.wat").read_text()))); TOOL = "journeys/talk/paint"
(d/"cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Paints"

[[functions]]
name = "paint"
accelerator = false
tool = { label = "Paint" }
[functions.request]
fields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]
[functions.result]
fields = [{ name = "image", type = { asset = "image" } }]
''')
o = h.cozy("package", "build", d, "--json"); check("the painting package builds", o.code == 0, o); shutil.copy(d/"manifest.json", d/"interface.json")
h.start(); p = Project(h, "asks", True); installed(h, p)
o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'chat:\n  kind: image\n  {TOOL}:\n    prompt: "SAY 30 4"\n', text=True, capture_output=True); check("its box", o.returncode == 0, o)
NAME = "chat"
def got(): return p.cozy("get", NAME, "--takes", "--json").json() or {}
def takes(node):
    """How many answers the box has, and what it says."""
    text = json.dumps(node); box = node.get("nodes", node); box = box[0] if isinstance(box, list) and box else box; box = box.get(NAME, box) if isinstance(box, dict) else {}
    all_ = box.get("takes") or box.get("versions") or []; return len(all_) if isinstance(all_, list) else all_, text
def settled(limit=60):
    t = time.time(); calm = 0
    while time.time() - t < limit:
        runs = p.runs(); going = [r for r in runs if r.get("status") not in ("completed", "failed", "canceled")]; calm = 0 if going else calm + 1
        if calm >= 6: return runs
        time.sleep(.25)
    return runs
r = p.cozy("render", "chat", "--json"); say("a first answer:", r.code, (r.out + r.err)[-400:]); settled(); say("the box:", json.dumps(got())[:1500]); first = takes(got())[0]; say("answers:", first)
h.kill(signal.SIGTERM); before = T / "before"; shutil.copytree(h.dir, before / "home", symlinks=True); shutil.copytree(p.dir, before / "project", symlinks=True)
h.start(); p.cozy("status", "--json"); time.sleep(1); log = p.dir / "project.db-wal"; began = log.stat().st_size if log.exists() else 0
def commits(b):
    """Where each commit of a log ends."""
    page = int.from_bytes(b[8:12], "big"); at, out = 32, []
    while len(b) > 32 and at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24] and b[at:at + 4] != b"\0" * 4:
        end = b[at + 4:at + 8] != b"\0" * 4; same = out and end and b[at:at + 24 + page] == b[at - 24 - page:at]; at += 24 + page
        if end: out[-1:] = [at] if same else (out[-1:] + [at])
    return out
had = commits(log.read_bytes()) if log.exists() else []
subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'asked:\n  kind: image\n  {TOOL}:\n    prompt: "another picture"\n', text=True, capture_output=True); asked = len(commits(log.read_bytes()))
r = p.cozy("render", "asked", "--json"); say("the question:", r.code, (r.out + r.err)[-300:]); done = settled(); time.sleep(1); h.kill(); whole = log.read_bytes(); ends = commits(whole); after = T / "after"; shutil.copytree(h.dir, after / "home", symlinks=True); shutil.copytree(p.dir, after / "project", symlinks=True)
say(f"the log has {len(ends)} commits: {len(had)} as the project was opened, {asked} once the box had its new words; {len(done)} runs"); check("the log wasn't begun anew meanwhile", len(ends) > asked >= len(had), (len(had), asked, len(ends)))
def restore(tree, to): shutil.rmtree(to, ignore_errors=True); shutil.copytree(tree, to, symlinks=True)
ANSWERS = {}; NAME = "asked"; first = 0
for lists in ("before", "after"):
    for k in range(asked, len(ends) + 1):
        restore(T / lists / "home", h.dir); restore(after / "project", p.dir); log.write_bytes(whole[:ends[k - 1]] if k else b""); (p.dir / "project.db-shm").unlink(missing_ok=True)
        c = sqlite3.connect(T / "look.db"); c.close()
        h.start(); p.cozy("status", "--json"); time.sleep(1); runs = settled(); painted = len(list((p.dir / "files").glob("*"))) if (p.dir / "files").exists() else 0; node = got(); n, text = takes(node); warned = (p.cozy("status", "--json").json() or {}).get("warnings"); bad = [x for x in runs if x.get("status") != "completed"]
        ANSWERS[lists, k] = (n, len(runs)); say(f"{lists}, {k} of {len(ends)} commits: {n - first} new answer(s), {len(runs)} runs, {painted} files, not well {[(x.get('number'), x.get('status'), x.get('reason')) for x in bad]}, warnings {str(warned)[:200]}")
        h.kill()
for lists in ("before", "after"):
    row = [ANSWERS[lists, k][0] - first for k in range(asked, len(ends) + 1)]; check(f"{lists}: never answered twice, and from the commit on that takes the question always once", all(x in (0, 1) for x in row) and row == sorted(row) and row[-1] == 1, row); say(f"{lists}: answers after each cut {row}")
finish()
