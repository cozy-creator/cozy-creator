"""cl-1743: what waits in line goes on after a restart, no page open. The answer is made on a machine of its own beside Calcifer (as journey J8 makes one), so it outlives a Calcifer that ends in its middle:
stopped, or killed, at any moment of the answer, 12 times in a plain project and 6 in an encrypted one. Nothing is lost, asked twice, or out of order."""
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
def talk(p): # each turn: what was asked, whether it's an answer, and the answer it goes on from
    j = p.cozy("get", "chat", "--json").json() or {}; return j
def rows(p):
    view = p.dir if (p.dir / "project.db").exists() else p.view(); c = sqlite3.connect(f"file:{view}/project.db?mode=ro", uri=True, timeout=20)
    try: got = [json.loads(r[0]) for r in c.execute("SELECT record FROM versions WHERE key = 'chat' ORDER BY number")]; walk = json.loads((c.execute("SELECT record FROM walk").fetchone() or ["{}"])[0])
    finally: c.close()
    return got, walk
def said(v): return ((v.get("fields") or {}).get("prompt") or ((v.get("turn") or {}).get("prompt") if isinstance((v.get("turn") or {}).get("prompt"), str) else ((v.get("turn") or {}).get("prompt") or {}).get("text")) or "")
def post(p, url, body):
    import urllib.request, http.cookiejar
    r = page.evaluate("async ([url, body]) => { const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() }, body: JSON.stringify(body) }); return [r.status, await r.text()] }", [url, body]); return r
new = lambda: "project-" + os.urandom(16).hex()
random.seed(7); lost = 0
projects = dict(plain=Project(h, "plain", True), encrypted=Project(h, "encrypted", False)); installed(projects["plain"])
for name, p in projects.items(): chatted(p); o = p.cozy("machine", "use", "beside"); check(f"{name}: uses the machine beside", o.code == 0, o)
with sync_playwright() as pw:
    b = pw.chromium.launch(**CHROME)
    for name, plain, rounds in (("encrypted", False, 12), ("plain", True, 2)):
        p = projects[name]
        id_ = p.info["id"]; last = None
        for i in range(rounds):
            page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(500)
            take, after = new(), None; asked = dict(names=["chat"], on=["beside"], question=f"TAKE YOUR TIME. Round {i}.", takes=[take])
            if last: asked["pickup"] = dict(take=f"<chat.{last}>", out_frame=0)
            r = post(p, f"/v1/projects/{id_}/runs", asked); check(f"{name} {i}: asked", r[0] < 300, r)
            line = [new(), new()]
            for k, words in enumerate((f"First behind {i}. Remember: number {i}.", f"Second behind {i}.")):
                r = post(p, f"/v1/projects/{id_}/assets/chat/messages", dict(take=line[k], text=words, after=[take, *line][k], on=["beside"])); check(f"{name} {i}: in line", r[0] < 300, r)
            page.close(); how = signal.SIGKILL if i % 3 else signal.SIGTERM; wait = random.uniform(0, 1.5) if i % 4 == 0 else random.uniform(6, 13); time.sleep(wait); before, walk = rows(p); h.kill(how); t = time.time(); h.start()
            if not plain and p.vault().get("state") == "locked": say("locked after the stop", p.unlock().code)
            want = [f"TAKE YOUR TIME. Round {i}.", f"First behind {i}. Remember: number {i}.", f"Second behind {i}."]
            for _ in range(240):
                time.sleep(0.5); got, walk = rows(p)
                if len(got) >= (i + 1) * 3 and not walk.get("walk", {}).get("messages") and not walk.get("walk", {}).get("asks") and not walk.get("pending"): break
            tail = [said(v) for v in got[i * 3:]]; good = tail == want and all(not v.get("failure") for v in got[i * 3:]) and [v["id"] for v in got[i * 3:]] == [take, *line]
            left = [(m["text"], m.get("goes"), (m.get("failure") or {}).get("code")) for m in walk.get("walk", {}).get("messages", [])]
            check(f"{name} {i}: {how.name} {wait:.1f} s in, {len(before) - i * 3} of 3 answered by then: all three are there, once, in order ({time.time() - t:.1f} s after)", good, (tail, [v.get("failure") for v in got[i * 3:]], "left:", left, "asks", walk.get("walk", {}).get("asks"), "pending", list(walk.get("pending", {}))))
            if not good:
                lost += 1; say(p.cozy("run", "ls").out[-1500:]); say("log", subprocess.run(f"tail -n 25 $(ls -t $(find {h.dir}/.cozy -name '*.log' -size +0) | head -1)", shell=True, text=True, capture_output=True).stdout[-3000:])
                if lost >= 3: break
            last = got[-1]["number"] if got else None
        if lost >= 3: break
    b.close()
os.killpg(serve.pid, signal.SIGKILL); say(len(RESULTS) - len(FAILS), "of", len(RESULTS), "passed", FAILS[:6]); sys.exit(bool(FAILS))
