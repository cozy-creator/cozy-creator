"""commands.py <cozy> <commands.jsonl>...: does the real build take each command's input? On a machine without a card, so a run is stopped once it fetches weights: its target, fields, models and lanes are settled by then.
A model checks a value's limits only when it runs, so they are held against what this build says of itself (`--describe`).
A line: {"from": …, "args": ["run", …], "input": {…}, "bad": true}; `bad` ones have to be refused, or this check says nothing. INPUT, OUT, PICTURE, VIDEO (17 frames with sound) and PROJECT (a new folder) in args stand for paths, RUN for the last run. What isn't an endpoint's run has to end without an error. `limits` as first argument: only the limits, nothing is run."""
import json, os, pathlib, re, select, shutil, signal, struct, subprocess, sys, tempfile, time, zlib
ONLY = sys.argv[1] == "limits"; ARGS = sys.argv[1 + ONLY:]
COZY, W, MOST = ARGS[0], pathlib.Path(tempfile.mkdtemp()), 60
def png(p, w=1024, h=1024): c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d)); p.write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"".join(b"\0" + bytes((x ^ y) & 255 for x in range(w) for _ in "rgb") for y in range(h)))) + c(b"IEND", b""))
png(W / "picture.png")
def cozy(*a, most=60, cwd=None):
    p = subprocess.run([COZY, *a], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd or W, timeout=most); return p.returncode, p.stdout
def until(a, cwd, stop):
    """Its output until it ends or a line matches `stop`."""
    p = subprocess.Popen([COZY, *a], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd, start_new_session=True); t = time.time(); out = b""; how = "still running"
    while time.time() - t < MOST:
        if select.select([p.stdout], [], [], 1)[0]:
            b = os.read(p.stdout.fileno(), 65536)
            if not b: how = f"exit {p.wait()}"; break
            out += b
            if stop.search(out.decode(errors="replace")): how = "fetches weights"; break
    if p.poll() is None: os.killpg(p.pid, signal.SIGKILL); p.wait()
    return how, out.decode(errors="replace"), round(time.time() - t, 1)
def wrong_type(t, v):
    if isinstance(t, str): return not {"null": v is None, "bool": isinstance(v, bool), "int": isinstance(v, int) and not isinstance(v, bool), "float": isinstance(v, (int, float)) and not isinstance(v, bool), "str": isinstance(v, str)}.get(t, True)
    return False
def limits(name, t, v, cons=None):
    """What this build's own description has against the value."""
    if isinstance(t, dict) and "union" in t:
        each = [limits(name, u, v, cons) for u in t["union"]]; return [] if [] in each else max(each, key=len)
    if v is None: return [] if t == "null" else [f"{name} is null"]
    if wrong_type(t, v): return [f"{name}={v!r} isn't {t}"]
    bad = []; cons = cons or {}
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        for k, ok in (("ge", lambda x: v >= x), ("gt", lambda x: v > x), ("le", lambda x: v <= x), ("lt", lambda x: v < x)):
            if k in cons and not ok(cons[k]): bad.append(f"{name}={v} isn't {k} {cons[k]}")
    if isinstance(v, (str, list)) and not (isinstance(t, dict) and "prompt" in t):
        if len(v) > cons.get("max_length", len(v)) or len(v) < cons.get("min_length", 0): bad.append(f"{name} has {len(v)}, allowed {cons}")
    if isinstance(t, dict):
        if "literal" in t and v not in t["literal"]: bad.append(f"{name}={v!r} isn't one of {t['literal']}")
        if "list" in t: bad += [b for i, x in enumerate(v) for b in limits(f"{name}.{i}", t["list"], x)] if isinstance(v, list) else [f"{name} isn't a list"]
        if "fields" in t: bad += fields(t["fields"], v, name + ".") if isinstance(v, dict) else [f"{name} isn't an object"]
    return bad
def fields(known, given, at=""):
    known = {f["name"]: f for f in known} | {a: f for f in known for a in f.get("extra", {}).get("aliases", [])}; bad = [f"no field {at}{k}" for k in given if k not in known]
    return bad + [b for k, v in given.items() if k in known for b in limits(at + k, known[k]["type"], v, known[k].get("constraints"))]
def loose(s):
    try: return json.loads(s)
    except ValueError: return s
described = {}
def described_as(target):
    if target not in described:
        code, out = cozy("run", target, "--describe", "--json")
        try: described[target] = json.loads(out)["fields"]
        except (ValueError, KeyError): described[target] = None; print(f"{target} can't be described: {out[:300]}")
    return described[target]
def against(target, args, given):
    known = described_as(target)
    if known is None: return [f"{target} has no description"]
    given = dict(given or {}); text = {}; i = 0
    while i < len(args):
        if args[i] in ("--model", "--lane", "--on", "-o", "--input", "--file"): i += 2; continue
        m = re.match(r"([a-z_]+)(:?=)(.*)", args[i], re.S); i += 1
        if m: (given if m[2] == ":=" else text)[m[1]] = json.loads(m[3]) if m[2] == ":=" else m[3]
    bad = fields(known, given)
    for k, s in text.items(): bad += min((fields(known, {k: v}) for v in (loose(s), s)), key=len)
    return bad
REFUSED = re.compile(r'"error":\{.{0,400}|error\[.{0,300}|"status":"failed".{0,900}|error: .{0,300}', re.S); HERE = re.compile(r"no (GPU|card|accelerator|CUDA|machine)|no_gpu|cuda_unavailable|libcuda", re.I)
FETCHES = re.compile(r'"stage":"waiting for [^"]* to download"')
wrong = []; count = 0; last = "RUN"
if not ONLY: print(cozy("--version")[1].strip()); print(cozy("new", "p", "--unencrypted", "--no-open", most=120)); P = W / "p"
for f in ARGS[1:]:
    for n, line in enumerate(l for l in open(f) if l.strip()):
        c = json.loads(line); count += 1; (W / "in.json").write_text(json.dumps(c.get("input") or {})); a = [str(W / "in.json") if x == "INPUT" else str(W / f"out{count}") if x == "OUT" else str(W / f"p{count}") if x == "PROJECT" else last if x == "RUN" else x.replace("PICTURE", str(W / "picture.png")).replace("VIDEO", str(pathlib.Path(__file__).resolve().with_name("clip.mp4"))) for x in c["args"]]
        if a[0] != "run" or a[1] in ("show", "watch", "wait", "ls"):
            if ONLY: continue
            how, out, took = until(a, P, re.compile(r"(?!)")); ok = how in ("exit 0", "still running") or a[0] == "run" and out.startswith('{"id":"run-'); ok or wrong.append(f"{pathlib.Path(f).stem} {n} ({c['from']})")
            print(f"{'ok ' if ok else 'BAD'} {pathlib.Path(f).stem} {n} {c['from']}: {' '.join(c['args'])}\n    {how}, {took} s\n    " + out.strip()[-(200 if ok else 1500):].replace("\n", "\n    "), flush=True); continue
        if c.get("input") is not None and "--input" not in a: a += ["--input", str(W / "in.json")]
        a += ["--json"] * ("--json" not in a) + ["--on", "local"] * ("--on" not in a); said = against(a[1], a[2:], c.get("input")); how = took = None; out = ""
        if not ONLY:
            how, out, took = until(a, P, FETCHES); m = REFUSED.search(out)
            if m and not HERE.search(m[0]): said.append(m[0][:900])
            elif how == "still running": print("    not settled in time: its last lines follow")
            for r in set(re.findall(r"run-[0-9a-f]{24}", out)): last = r; print("    cancelled:", cozy("run", "cancel", r, "-y", cwd=P)[1].strip()[:160])
        ok = bool(said) == bool(c.get("bad")) and (ONLY or bool(said) or how != "still running"); ok or wrong.append(f"{pathlib.Path(f).stem} {n} ({c['from']})")
        print(f"{'ok ' if ok else 'BAD'} {pathlib.Path(f).stem} {n} {c['from']}: {' '.join(c['args'])[:200]}\n    {how or 'limits only'}{f', {took} s' if took else ''}" + "".join(f"\n    refused: {s}" for s in said) + ("" if ok or ONLY else "\n    " + "\n    ".join(l[:600] for l in out.strip().splitlines()[-6:])), flush=True)
J = pathlib.Path(COZY).with_name("cozy-journeys")
if not ONLY and J.exists():  # #5702's checks start here; without a card they come as far as the first question
    for e in ("qwen4/ask", "qwen3.5/ask"):
        COZY, keep = str(J), COZY; how, out, took = until(["chat", "--on", "local", "--function", e, "--check", "1", "--artifacts", str(W / "j")], P, re.compile(r"(?!)")); COZY = keep
        ok = how == "still running" or "doesn't answer on local" in out; ok or wrong.append(f"cozy-journeys chat, {e}"); print(f"{'ok ' if ok else 'BAD'} cozy-journeys chat, {e}: {how}, {took} s\n    " + out.strip()[-1200:].replace("\n", "\n    "), flush=True)
print(f"\n{shutil.disk_usage(W).free >> 30} GiB free on the disk")
print(f"\nRULE: {'no: ' + '; '.join(wrong) if wrong else f'yes, all {count}: every command is taken, every bad one refused'}"); sys.exit(bool(wrong))
