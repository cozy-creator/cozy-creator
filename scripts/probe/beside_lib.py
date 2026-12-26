"""Throwaway (cl-1743): a machine of its own beside Calcifer (as journey J8 makes one), which outlives it, and what a project has."""
import hashlib, re, socket, sqlite3
from fit_lib import *
subprocess.run(["sudo", "swapoff", "-a"], check=True)  # An encrypted project's work goes to no machine whose memory may leave it.
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--break-system-packages", "dilithium-py"], check=True)
from dilithium_py.ml_dsa import ML_DSA_65
b64 = lambda raw: base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
owner = h.dir / ".cozy/keys/owner.pem"; der = base64.b64decode("".join(l for l in owner.read_text().splitlines() if not l.startswith("---")))
at = der.find(b"\x80\x20"); at = at + 2 if at >= 0 else der.find(b"\x04\x20") + 2; seed = der[at:at + 32]; public, _ = ML_DSA_65.key_derive(seed); say("the owner's key", len(der), at, len(public))
R = T / "rental"; (R / "root/var/lib/cozy/machine").mkdir(parents=True); (R / "root/var/lib/cozy/engine/update").mkdir(parents=True); (R / "tmp").mkdir(); (R / ".cozy").mkdir()
(R / ".cozy/config.toml").write_text(f'[machine]\nroot = "{R}/root"\n'); (R / "root/var/lib/cozy/machine/lease.json").write_text(json.dumps(dict(keys=[b64(public)]))); (R / "root/var/lib/cozy/engine/update/manual-engine-override").write_text("")
with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
serve = subprocess.Popen([h.binary, "machine", "serve", "--rental"], cwd=R, env=dict(PATH=os.environ["PATH"], HOME=str(R), TMPDIR=str(R / "tmp"), COZY_WORKER_ID="w-journey", COZY_WORKER_INTERNAL_PORT=str(port), TENSORHUB_ORIGIN="https://hub.invalid"), stdin=subprocess.DEVNULL, stdout=open(R / "serve.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
crt = R / "root/run/cozy/bootstrap/tls.crt"
for _ in range(300):
    if crt.exists() and socket.socket().connect_ex(("127.0.0.1", port)) == 0: break
    time.sleep(0.3)
check("the machine is up", crt.exists(), (R / "serve.log").read_text()[-1500:])
pem = "".join([l for l in crt.read_text().splitlines()][1:]).split("---")[0]; pin = hashlib.sha256(base64.b64decode(pem)).digest(); address = f"127.0.0.1:{port}"
db = sqlite3.connect(h.dir / ".cozy/calcifer/state.db", timeout=30); db.execute("INSERT INTO machines (name, kind, hub, rental_id, worker_id, address, pin, key, state, served, created_at, addresses) VALUES ('beside', 'rental', 'https://hub.invalid', 'r-journey', 'w-journey', ?, ?, ?, 'ready', 1, 0, ?)", (address, pin, str(owner), json.dumps([address]))); db.commit(); db.close()
h.kill(signal.SIGTERM); h.start(); time.sleep(3); say("machines:", h.cozy("machine", "ls").out.strip()[-600:])
def rows(p):
    view = p.dir if (p.dir / "project.db").exists() else p.view(); c = sqlite3.connect(f"file:{view}/project.db?mode=ro", uri=True, timeout=20)
    try: c.isolation_level = None; c.execute("BEGIN"); got = [json.loads(r[0]) for r in c.execute("SELECT record FROM versions WHERE key = 'chat' ORDER BY number")]; walk = json.loads((c.execute("SELECT record FROM walk").fetchone() or ["{}"])[0])
    finally: c.close()
    return got, walk
new = lambda: "project-" + os.urandom(16).hex()
def ask(method, path, body):
    """As the CLI asks: by the bearer in Calcifer's own record. (status, answer), or None: none came."""
    import urllib.request, urllib.error, uuid
    try:
        holder = json.loads((h.dir / ".cozy/run/calcifer.lock.holder").read_text())
        r = urllib.request.Request(f"http://{holder['address']}{path}", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {holder['token']}", "Idempotency-Key": str(uuid.uuid4())}, method=method)
        with urllib.request.urlopen(r, timeout=30) as a: return a.status, a.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()
    except Exception as e: return None
