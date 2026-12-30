"""What B1 to B5 share: the program, its runs, the card's memory, the rows. END: when it has to be over (Unix s)."""
import hashlib, json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request, uuid
from pathlib import Path
COZY, OUT = os.path.abspath(sys.argv[1]), Path(sys.argv[2]).absolute(); PARTS = sys.argv[3:]
T0, END, HOME, ARM = time.time(), float(os.environ["END"]), Path.home(), os.environ.get("ARM", "?"); ENV = {**os.environ, "NO_COLOR": "1"}; GIVEN = HOME / "given"; GIVEN.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
NAMES = json.loads((Path(__file__).parent / "names.json").read_text()); FN = {**NAMES[""], **NAMES.get(ARM, {})} # what each side calls its functions
KINDS = (".webp", ".png", ".jpg", ".avif", ".mp4")
def left(): return END - time.time()
def say(*a): print(f"{time.time() - T0:7.1f} {ARM}", *a, flush=True)
def cozy(*a, at=None, most=900, quiet=False):
    try: p = subprocess.run([COZY, *map(str, a)], cwd=at or (OUT / "project" if (OUT / "project").exists() else OUT), text=True, capture_output=True, env=ENV, stdin=subprocess.DEVNULL, timeout=max(5, min(most, left() - 5)))
    except subprocess.TimeoutExpired: say("!! no time left for: cozy", *[str(x)[:50] for x in a[:3]]); return subprocess.CompletedProcess(a, 124, "", "cut off by the row's end" if os.environ.get("CUT") else "HANGS: it wasn't over in this start's time")
    if p.returncode and not quiet: say("!! cozy", *[str(x)[:50] for x in a[:3]], "->", p.returncode, (p.stderr + p.stdout)[-500:].replace("\n", " "))
    return p
def lines(text):
    got = []
    for l in text.splitlines():
        try: v = json.loads(l)
        except ValueError: continue
        if isinstance(v, dict): got.append(v)
    if not got:
        try: v = json.loads(text); got = [v] if isinstance(v, dict) else []
        except ValueError: pass
    return got
USED = []
def card():
    if not shutil.which("nvidia-smi"): return
    for l in subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True).stdout:
        if l.strip().isdigit(): USED.append((time.time(), int(l)))
threading.Thread(target=card, daemon=True).start()
def peak(a, b): return max((m for t, m in USED if a <= t <= b), default=0)
def files(folder): return [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and f.suffix in KINDS]
def row(what, **k): k = dict(what=what, arm=ARM, start=OUT.name, **k); open(OUT / "rows.jsonl", "a").write(json.dumps(k) + "\n"); say("ROW", json.dumps(k)); return k
def why(p): # what a run that failed says of itself
    said = p.stdout + p.stderr; m = re.findall(r'"code":\s?"([a-z_0-9]+)"', said); return (m[-1] if m else "?") + ": " + said[-300:].replace("\n", " ")
def makes(what, target, *ask, needs=60, keep=None, on="local"):
    """One run, its files kept. The time is the run's own (`execution_ms`), so without the command's start."""
    if left() < needs: return row(what, not_run=f"{left():.0f} s left")
    to = OUT / re.sub(r"[^a-z0-9]+", "-", what.lower()); a = time.time(); p = cozy("run", target, *ask, "--on", on, "--json", "--full", "-y", "-o", to); b = time.time(); last = {}
    (OUT / f"{to.name}.txt").write_text(p.stdout + p.stderr)
    for v in lines(p.stdout): last = v.get("run") or last
    got = files(to); r = row(what, ok=p.returncode == 0 and bool(got), ran=round((last.get("execution_ms") or 0) / 1000, 2), wall=round(b - a, 2), mib=peak(a, b), sha=[hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in got], **({"why": why(p)} if p.returncode or not got else {}))
    if keep and got: shutil.copy(got[0], GIVEN / f"{keep}{got[0].suffix}")
    return r
def given(name): return next(iter(sorted(GIVEN.glob(f"{name}.*"))), GIVEN / f"{name}.missing")
def refs(text, *who): return ["prompt:=" + json.dumps(dict(text=text, references=[dict(key="abcd"[i], type="image", **({"role": role} if role else {})) for i, (_, role) in enumerate(who)]))] + [x for i, (name, _) in enumerate(who) for x in ("--file", f"prompt.references.{i}.file={given(name)}")]
def dig(v, *keys): # the first dict in `v` that has all of `keys`
    if isinstance(v, dict):
        if all(k in v for k in keys): return v
        v = list(v.values())
    for x in v if isinstance(v, list) else []:
        if (d := dig(x, *keys)) is not None: return d
def new(name="project", *how):
    p = cozy("new", OUT / name, *(how or ("--unencrypted",)), "--no-open", "--json", at=OUT); v = dig(lines(p.stdout), "id") or {}; return v.get("id")
def http(how, path, body=None, most=600):
    who = json.loads(next(f for d in (HOME / ".cozy", Path(os.environ.get("XDG_RUNTIME_DIR") or "/nowhere")) if d.exists() for f in d.rglob("calcifer.lock.holder")).read_text())
    r = urllib.request.Request(f"http://{who['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {who['token']}", "Idempotency-Key": str(uuid.uuid4())}, method=how)
    try: return json.loads(urllib.request.urlopen(r, timeout=max(5, min(most, left() - 5))).read() or b"{}")
    except urllib.error.HTTPError as e: say("!!", how, path[-60:], e.code, e.read()[:600]); return None
    except (urllib.error.URLError, OSError) as e: say("!!", how, path[-60:], str(e)[:200]); return None
def errors():
    seen = {}
    for d in (".cozy", ".cache/cozy"):
        for f in (HOME / d).rglob("*.log*") if (HOME / d).exists() else []:
            for l in open(f, errors="replace") if f.is_file() else []:
                l = re.sub(r"\x1b\[[0-9;]*m", "", l)
                if re.search(r"panicked|\bERROR\b|out of memory|OutOfMemory", l) and "INFO strassen::exec::executor: something idle left the card" not in l: seen[re.sub(r"^\S+\s*", "", l).strip()[:200]] = 1 # making room isn't a failure
    return list(seen)[:8]
