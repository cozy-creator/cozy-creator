"""cl-1614: a package writes many lines and a picture; the machine is restarted in the middle, or not. Is the picture there, and each line once?"""
import re, threading
from lib import *
import struct, wasmtime, zlib
chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
picture = lambda tag: b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\0" + struct.pack(">I", tag)[1:])) + chunk(b"IEND", b"")
TAG = 0
SIDES = ("mine", "rc")

def go(p, lines, pause, at, then=None, after=0):
    """One run of a package of its own, as `cozy package build` makes it: its exit, the lines its follower printed, its last word."""
    global TAG; TAG += 1; d = T / f"lines-{TAG}"; d.mkdir(); png = picture(TAG); text = (HERE / "lines.wat").read_text()
    for name, value in (("PICTURE", "".join(f"\\{b:02x}" for b in png)), ("LENGTH", len(png)), ("TURNS", int(pause * 11000)), ("LINES", lines), ("(i32.const AT)", f"(i32.const {at})")): text = text.split("(component", 1)[0] + "(component" + text.split("(component", 1)[1].replace(name, str(value))
    (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm(text)))
    (d / "cozy.toml").write_text('[package]\nname = "journeys/lines"\nversion = "0.1.0"\nsummary = "Writes lines and a picture"\n\n[[functions]]\nname = "lines"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [{ name = "input", type = "str" }]\n')
    o = h.cozy("package", "build", d, "--json"); o.code == 0 or check("the package builds", False, o); shutil.copy(d / "manifest.json", d / "interface.json")
    q = p.h.popen("run", f"{d}/module.wasm/lines", "input=x", "--json", cwd=p.dir); late = threading.Timer(120, q.kill); late.start(); seen, last, beside = [], None, None
    for l in q.stdout:
        try: v = json.loads(l)
        except ValueError: say("  not JSON:", l[:200]); continue
        r = v.get("run"); last = r if isinstance(r, dict) else last
        seen += re.findall(r"line (\d{4})", l) if not isinstance(r, dict) else []
        if then and not beside and len(seen) >= after: beside = threading.Thread(target=then); beside.start()
    q.wait(); late.cancel(); beside and beside.join(); err = q.stderr.read()[-400:].strip()
    return q.returncode, seen, last or {}, err

def look(p, tag, number, whole, lines, seen):
    show = p.cozy("run", "show", number, "--json").json() or {}; show = show.get("run", show); full = p.cozy("run", "show", number, "--full"); kept = re.findall(r"info: line (\d{4})", full.out)
    outputs = show.get("output") or show.get("outputs") or []; mine = picture(TAG); same = lambda root: [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file() and f.stat().st_size == len(mine) and f.read_bytes() == mine]; files = same(p.dir)
    to = T / f"out-{TAG}"; to.mkdir(); wrote = p.cozy("run", "show", number, "--output", to); got = same(to); whole or say("  `run show --output` of it:", wrote.code, (wrote.out + wrote.err)[-300:].strip())
    ok = show.get("status") == ("completed" if whole else "failed") and len(outputs) == 1 and len(files) >= 1 and (len(got) == 1 or not whole) and kept == [f"{n:04}" for n in range(len(kept))] and (len(kept) == lines if whole else len(kept) > 0) and len(set(seen)) == len(seen)
    return ok, f"{show.get('status')}, {len(outputs)} outputs in `run show`, in the project's folder as {files[:2]}, {len(got)} written by `--output`, {len(kept)} lines kept, {len(set(kept))} of them different, {len(seen)} followed, {len(set(seen))} different; reason {str(show.get('reason'))[:160]}", show

for side in SIDES:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); h.start()
    for kind, plain in (("plain", True), ("encrypted", False)):
        p = Project(h, f"{side}-lines-{kind}", plain)
        def killed(): say("  killed", h.kill()); time.sleep(0.5); h.start(); plain or say("  unlock", p.unlock().code)
        def restarted(): o = h.cozy("restart", timeout=90); say("  cozy restart:", o.code, (o.out + o.err)[-200:].strip()); plain or say("  unlock", p.unlock().code)
        for name, then in (("killed", killed), ("restarted", restarted)):
            code, seen, last, err = go(p, 400, 10, 60, then, 150); time.sleep(2)
            for _ in range(30):
                runs = p.runs(); mine = max(runs, key=lambda r: r.get("number") or 0) if runs else {}
                if mine.get("status") in ("completed", "failed", "canceled"): break
                time.sleep(1)
            ok, what, show = look(p, name, mine.get("number"), mine.get("status") == "completed", 400, seen); say(f"{side}, {kind}, the machine {name} in the middle: exit {code}; {what}; {err[-200:]}")
            check(f"{side}, {kind}, the machine {name} in the middle: the picture is there, each line once", ok, json.dumps(show)[:1500])
        for name, times, lines, pause, at in (("without a restart", 1, 400, 10, 200), ("the picture before the last line", 12, 40, 0, 39), ("in the middle, no pause", 12, 400, 0, 200), ("near the end, 1 ms", 12, 60, 1, 57)):
            good, bad = 0, []
            for _ in range(times):
                code, seen, last, err = go(p, lines, pause, at); number = last.get("number") or max(r.get("number") or 0 for r in p.runs()); ok, what, show = look(p, name, number, True, lines, seen); good += ok; ok or bad.append(f"exit {code}; {what}; {err[-200:]}")
            say(f"{side}, {kind}, {name}: {good} of {times}; the last: {what}"); check(f"{side}, {kind}, {name}: the picture is there, each line once, {times} times", good == times, bad[:3])
    h.kill()
example = Path(os.environ.get("COZY_RC") or os.environ["COZY_MINE"]).parent / "hero_shot_workflow.wasm"
if example.exists(): say("the SDK's example imports", sorted(set(re.findall(rb"(?:wasi|cozy):[a-z]+/[a-z-]+@[0-9.]+", example.read_bytes()))))
finish()
