import base64, json, os, random, shutil, signal, subprocess, sys, time
from pathlib import Path

T = Path(os.environ["PROBE_DIR"])
HERE = Path(__file__).resolve().parent
RESULTS = []
FAILS = []

def say(*a): print(f"{time.time()-T0:8.2f}", *a, flush=True)
T0 = time.time()

def check(what, ok, detail=""):
    RESULTS.append((what, bool(ok), str(detail)))
    if not ok: FAILS.append(what)
    say("PASS" if ok else "FAIL", what, "" if ok else str(detail)[:3000])
    return ok

class Out:
    def __init__(s, args, code, out, err, ms): s.args, s.code, s.out, s.err, s.ms = args, code, out, err, ms
    def json(s):
        try: return json.loads(s.out)
        except Exception:
            for line in reversed(s.out.splitlines()):
                try: return json.loads(line)
                except Exception: pass
        return None
    def __str__(s): return f"exit {s.code} in {s.ms:.0f} ms: cozy {' '.join(s.args)}\n  out: {s.out[-1500:]}\n  err: {s.err[-1500:]}"

class Home:
    """One isolated home (HOME, never COZY_HOME) and the binary it runs."""
    def __init__(s, name, binary):
        s.dir = T / name; s.binary = binary
        for d in ("run", "cache", "config"): (s.dir / d).mkdir(parents=True, exist_ok=True)
        s.port = random.randint(20000, 40000)
    def env(s):
        e = {k: v for k, v in os.environ.items() if k != "COZY_HOME"}
        e.update(HOME=str(s.dir), XDG_RUNTIME_DIR=str(s.dir/"run"), XDG_CACHE_HOME=str(s.dir/"cache"), XDG_CONFIG_HOME=str(s.dir/"config"))
        return e
    def cozy(s, *args, cwd=None, stdin=None, timeout=240):
        args = [str(a) for a in args]; t = time.time()
        try:
            p = subprocess.run([s.binary, *args], cwd=cwd or s.dir, env=s.env(), input=stdin, text=True, capture_output=True, timeout=timeout)
            return Out(args, p.returncode, p.stdout, p.stderr, (time.time()-t)*1e3)
        except subprocess.TimeoutExpired as x:
            return Out(args, "timeout", (x.stdout or b"").decode(errors="replace") if isinstance(x.stdout, bytes) else str(x.stdout), str(x.stderr), (time.time()-t)*1e3)
    def popen(s, *args, cwd=None):
        return subprocess.Popen([s.binary, *map(str, args)], cwd=cwd or s.dir, env=s.env(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    def start(s):
        o = s.cozy("open", "--port", s.port, "--json")
        if o.code != 0: check(f"{s.dir.name}: Calcifer starts", False, o)
        return o
    def pid(s):
        try: pid = json.loads((s.dir/".cozy/run/calcifer.lock.holder").read_text())["pid"]
        except Exception: return None
        return pid if alive(pid) else None
    def kill(s, sig=signal.SIGKILL):
        pid = s.pid()
        if not pid: return None
        t = time.time(); os.kill(pid, sig)
        while alive(pid):
            if time.time() - t > 60: check("Calcifer ends", False, pid); break
            time.sleep(0.002)
        return pid

def alive(pid):
    try: return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except Exception: return False

def processes(*words):
    found = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try: cmd = (p/"cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception: continue
        if all(w in cmd for w in words) and int(p.name) != os.getpid(): found.append((int(p.name), cmd.strip()))
    return found

class Project:
    def __init__(s, home, name, plain=False):
        s.h = home; s.dir = T / "projects" / name; s.dir.parent.mkdir(exist_ok=True)
        s.passfile = T / f"{name}.pass"; s.passfile.write_text(f"probe-{os.urandom(8).hex()}")
        s.recovery = T / f"{name}.recovery"
        o = home.cozy("new", s.dir, "--unencrypted", "--no-open", "--json") if plain else home.cozy("new", s.dir, "--passphrase-file", s.passfile, "--recovery-out", s.recovery, "--no-open", "--json")
        s.new = o; s.info = o.json()
        if o.code != 0: check(f"{name}: created", False, o)
    def cozy(s, *a, **k): return s.h.cozy(*a, cwd=s.dir, **k)
    def echo(s, text, fn="echo", *more): return s.cozy("run", f"{T}/pkg/module.wasm/{fn}", f"input={text}", "--json", *more)
    def lock(s): return s.cozy("lock", "--json")
    def unlock(s): return s.cozy("unlock", "--passphrase-file", s.passfile, "--json")
    def vault(s): return s.cozy("vault", "status", "--json").json() or {}
    def view(s):
        v = s.vault().get("view"); return Path(v) if v else None
    def runs(s):
        o = s.cozy("run", "ls", "--limit", "0", "--json"); j = o.json()
        if j is None or "error" in j: say("run ls", o); return []
        return j.get("runs", j) if isinstance(j, dict) else j
    def snapshot(s):
        """Every record of every run, as `show` and `watch --once` (its logs) give it."""
        snap = {}
        for r in s.runs():
            n = str(r.get("number") or r.get("id"))
            show, watch = s.cozy("run", "show", n, "--json"), s.cozy("run", "watch", n, "--once", "--json")
            for o in (show, watch):
                if o.json() is None or "error" in (o.json() or {}): check(f"run {n} is readable", False, o)
            snap[n] = {"ls": r, "show": [show.code, show.json()], "watch": [watch.code, watch.out]}
        return snap

def leaks(root, *needles):
    """Files under `root` with a needle in them, as it is or in base64 at any alignment."""
    want = []
    for n in needles:
        raw = n.encode(); want.append(raw)
        for skip in range(3):
            b = base64.b64encode(raw[skip:]); b = b[: len(b) // 4 * 4 - 4]
            if len(b) >= 8: want.append(b) # Four letters stand in a certificate of 12,000 now and then by chance.
    hit, seen = [], 0
    for d, _, files in os.walk(root):
        for f in files:
            try: data = open(os.path.join(d, f), "rb").read()
            except Exception: continue
            seen += 1
            found = next((w for w in want if w in data), None)
            if found: hit.append(os.path.join(d, f)); say(f"    needle {want.index(found)}, {len(found)} bytes, in", os.path.join(d, f)) if len(hit) < 9 else None # Never itself: the runner writes its log to its disk, which fit_trace searches.
    return hit, seen

def differ(a, b, at=""):
    if type(a) != type(b): return [f"{at}: {str(a)[:200]} != {str(b)[:200]}"]
    if isinstance(a, dict): return [d for k in sorted(set(a) | set(b)) for d in (differ(a[k], b[k], f"{at}.{k}") if k in a and k in b else [f"{at}.{k}: only in {'first' if k in a else 'second'}: {str(a.get(k, b.get(k)))[:200]}"])]
    if isinstance(a, list):
        if len(a) != len(b): return [f"{at}: {len(a)} items != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differ(x, y, f"{at}[{i}]")]
    return [] if a == b else [f"{at}: {str(a)[:200]} != {str(b)[:200]}"]

def package(h):
    """A package `cozy package build` makes of a module, run as `cozy run pkg/module.wasm/<function> input=<text>`: no GPU, no Hub."""
    import wasmtime
    d = T / "pkg"; d.mkdir(exist_ok=True)
    (d/"module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE/"echo.wat").read_text())))
    fn = lambda n: f'[[functions]]\nname = "{n}"\naccelerator = false\n[functions.request]\nfields = [{{ name = "input", type = "str", wire = "required" }}]\n[functions.result]\nfields = [{{ name = "input", type = "str" }}]\n\n'
    (d/"cozy.toml").write_text('[package]\nname = "journeys/echo"\nversion = "0.1.0"\nsummary = "Answers its request"\n\n' + fn("echo") + fn("spin"))
    o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o)
    shutil.copy(d/"manifest.json", d/"interface.json"); say((d/"interface.json").read_text())

def finish():
    say("=" * 60)
    for what, ok, detail in RESULTS: print(("PASS " if ok else "FAIL ") + what)
    print(f"{len(RESULTS)-len(FAILS)} of {len(RESULTS)} passed")
    sys.exit(1 if FAILS else 0)
