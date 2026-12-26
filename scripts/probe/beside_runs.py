"""cr-571 (#5819): runs on a machine's own engine beside Calcifer, as journey J8 makes one: what it flushes for each, and what is left of a run when that engine is killed at any moment. Its journal is only in its memory between two flushes, so a kill takes what a power loss takes."""
import collections, hashlib, re, socket, sqlite3
from lib import *
import wasmtime
SIDE = os.environ["SIDE"]; h = Home("home-" + SIDE, os.environ[f"COZY_{SIDE.upper()}"]); h.start()
subprocess.run(["sudo", "swapoff", "-a"], check=True)
subprocess.run("sudo apt-get -qq install -y strace > /dev/null 2>&1; strace -V | head -1", shell=True)
d = T / "pkg"; d.mkdir(); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "paints.wat").read_text())))
(d / "cozy.toml").write_text('[package]\nname = "journeys/paint"\nversion = "0.1.0"\nsummary = "Paints"\n\n[[functions]]\nname = "paint"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [{ name = "image", type = { asset = "image" } }]\n')
o = h.cozy("package", "build", d, "--json"); check("the package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "dilithium-py"], check=True)
from dilithium_py.ml_dsa import ML_DSA_65
owner = h.dir / ".cozy/keys/owner.pem"; der = base64.b64decode("".join(l for l in owner.read_text().splitlines() if not l.startswith("---")))
at = der.find(b"\x80\x20"); at = at + 2 if at >= 0 else der.find(b"\x04\x20") + 2; public, _ = ML_DSA_65.key_derive(der[at:at + 32])
R = T / "rental"; (R / "root/var/lib/cozy/machine").mkdir(parents=True); (R / "root/var/lib/cozy/engine/update").mkdir(parents=True); (R / "tmp").mkdir(); (R / ".cozy").mkdir()
(R / ".cozy/config.toml").write_text(f'[machine]\nroot = "{R}/root"\n'); (R / "root/var/lib/cozy/machine/lease.json").write_text(json.dumps(dict(keys=[base64.urlsafe_b64encode(public).rstrip(b"=").decode()]))); (R / "root/var/lib/cozy/engine/update/manual-engine-override").write_text("")
with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
crt = R / "root/run/cozy/bootstrap/tls.crt"; ENV = dict(PATH=os.environ["PATH"], HOME=str(R), TMPDIR=str(R / "tmp"), COZY_WORKER_ID="w-journey", COZY_WORKER_INTERNAL_PORT=str(port), TENSORHUB_ORIGIN="https://hub.invalid")
def serve():
    p = subprocess.Popen([h.binary, "machine", "serve", "--rental"], cwd=R, env=ENV, stdin=subprocess.DEVNULL, stdout=open(R / "serve.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(600):
        with socket.socket() as s:
            if crt.exists() and s.connect_ex(("127.0.0.1", port)) == 0: return p
        time.sleep(0.05)
    check("the machine is up", False, (R / "serve.log").read_text()[-1500:]); finish()
def kill(p): os.killpg(p.pid, signal.SIGKILL); p.wait()
machine = serve(); pin = hashlib.sha256(base64.b64decode("".join(crt.read_text().splitlines()[1:]).split("---")[0])).digest(); address = f"127.0.0.1:{port}"
h.kill(signal.SIGTERM); db = sqlite3.connect(h.dir / ".cozy/calcifer/state.db", timeout=30); db.execute("INSERT INTO machines (name, kind, hub, rental_id, worker_id, address, pin, key, state, served, created_at, addresses) VALUES ('beside', 'rental', 'https://hub.invalid', 'r-journey', 'w-journey', ?, ?, ?, 'ready', 1, 0, ?)", (address, pin, str(owner), json.dumps([address]))); db.commit(); db.close(); h.start()
p = Project(h, "film", plain=True); PAINT = (f"{T}/pkg/module.wasm/paint", "--on", "beside", "--json")
def paint(n): return h.popen("run", PAINT[0], f"input=picture {n} of {SIDE}", *PAINT[1:], cwd=p.dir)
def last(out):
    """The run as the command last said it."""
    run = None
    for l in out.splitlines():
        try: v = json.loads(l)
        except Exception: continue
        v = v.get("run", v) if isinstance(v, dict) else None
        if isinstance(v, dict) and v.get("id") and v.get("status"): run = v
    return run or {}
def file_of(run):
    """The bytes of its picture, wherever in the project they are."""
    want = next((i.get("sha256") for i in run.get("output", []) if i.get("sha256")), None)
    return want and any("sha256:" + hashlib.sha256(f.read_bytes()).hexdigest() == want for f in p.dir.rglob("*") if f.is_file() and f.stat().st_size < 4096 and f.suffix == ".png")
took = []
for n in range(3):
    t = time.time(); q = paint(n); out, err = q.communicate(timeout=120); took.append(time.time() - t); run = last(out); check(f"run {n} on the machine beside", run.get("status") == "completed" and run.get("machine") == "beside" and file_of(run), (out[-1500:], err[-800:]))
if FAILS: print((R / "serve.log").read_text()[-3000:]); finish()
say("a run takes", [round(t, 2) for t in took])
# What that engine flushes for a run.
trace = T / "trace.txt"; tracer = subprocess.Popen(["sudo", "strace", "-f", "-y", "-ttt", "-e", "trace=fsync,fdatasync,sync_file_range,rename,renameat,renameat2", "-o", str(trace), "-p", str(machine.pid)], stderr=subprocess.DEVNULL); time.sleep(2)
spans = []
for n in range(10, 18):
    t = time.time(); q = paint(n); out, err = q.communicate(timeout=120); check(f"run {n}, traced", last(out).get("status") == "completed", out[-600:]); time.sleep(1.5); spans.append((t, time.time()))
subprocess.run(["sudo", "pkill", "-INT", "strace"]); tracer.wait(); subprocess.run(["sudo", "chmod", "a+r", str(trace)])
kinds = lambda path: "the journal, whole" if ".journal.tmp" in path else "idle.json" if "idle" in path else "a sealed file" if "/sealed" in path else re.sub(r"[0-9a-f-]{8,}", "*", path.replace(str(R), ""))[-70:]
per = [collections.Counter() for _ in spans]
for l in trace.read_text(errors="replace").splitlines():
    m = re.match(r"\d+\s+([\d.]+) (fsync|fdatasync)\(\d+<([^>]*)>", l)
    if m:
        for i, (a, b) in enumerate(spans):
            if a <= float(m[1]) < b: per[i][kinds(m[3])] += 1
print(f"== {SIDE}: flushes of the machine's engine for each run: {[sum(c.values()) for c in per]}")
for kind in sorted({k for c in per for k in c}): print(f"   {[c[kind] for c in per]} {kind}")
# Killed at any moment of a run.
bound = 1.4 * max(took); seen = collections.Counter(); ROUNDS = int(os.environ.get("ROUNDS", 60)); random.seed(571)
for n in range(100, 100 + ROUNDS):
    wait = random.uniform(0, bound); q = paint(n); time.sleep(wait); kill(machine); machine = serve()
    try: out, err = q.communicate(timeout=120)
    except subprocess.TimeoutExpired: q.kill(); out, err = q.communicate(); check(f"round {n}, killed after {wait:.2f} s: the run ends", False, (out[-1500:], err[-500:]))
    run = last(out); number = str(run.get("number") or run.get("id")); show = p.cozy("run", "show", number, "--json", "--full"); kept = (show.json() or {}); kept = kept.get("run", kept); painted = p.cozy("run", "watch", number, "--once", "--json").out.count("it paints")
    status, why = kept.get("status"), (kept.get("reason") or {}).get("code", ""); whole = bool(file_of(kept)); seen[(status, why, f"computed {painted} times", "its file is here" if whole else "no file")] += 1
    ok = status in ("completed", "failed") and status == run.get("status") and painted <= 1 and (whole or status != "completed") and (why or status == "completed")
    if not ok: check(f"round {n}, killed after {wait:.2f} s", False, (run.get("status"), status, why, painted, whole, out[-900:], err[-400:]))
print(f"== {SIDE}: {ROUNDS} runs, their engine killed at any moment:")
for what, times in seen.most_common(): print(f"   {times} times: {', '.join(w for w in what if w)}")
left = [r for r in p.runs() if r.get("status") not in ("completed", "failed", "canceled")]; check("no run is left going", not left, left)
q = paint(999); out, err = q.communicate(timeout=120); check("the next run goes well", last(out).get("status") == "completed", (out[-900:], err[-400:]))
kill(machine); h.kill(signal.SIGTERM); finish()
