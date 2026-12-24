"""Item 4: runs of the RC's build, opened by this one; again killed in the middle of the move."""
import base64, collections, hashlib, os, sqlite3
from lib import *
rc, mine = os.environ["COZY_RC"], os.environ["COZY_MINE"]
# One path for both, as an update replaces the installed file: Calcifer always runs the path its home records.
cozy = T / "cozy"; shutil.copy(rc, cozy)
h = Home("home", str(cozy)); say(h.cozy("--version").out.strip()); h.start()
def replaced(): shutil.copy(mine, T / "cozy.new"); os.replace(T / "cozy.new", cozy)
def runs_mine(): check("4 Calcifer runs this build", hashlib.sha256(open(f"/proc/{h.pid()}/exe", "rb").read()).digest() == hashlib.sha256(open(mine, "rb").read()).digest())
package(h)
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"
p = Project(h, "old"); q = Project(h, "plain", plain=True)
RUNS = int(os.environ.get("RUNS", "30"))
for i in range(RUNS):
    o = p.echo(word(f"old{i}"))
    if o.code: check("4 the RC runs it", False, o); finish()
for i in range(3): q.echo(word(f"plain{i}"))
p.echo(word("going"), "spin", "--detach"); time.sleep(3); [p.cozy("run", "cancel", str(r["number"]), "--json") for r in p.runs()[:1]]; time.sleep(2)
area = lambda proj: (proj.view() if proj is p else q.dir) / ".vault-machine"
def files(at):
    try: return len(os.listdir(at / "journal"))
    except FileNotFoundError: return 0
say("the RC's area", sorted(os.listdir(area(p))), "journal files", files(area(p)), "plain", files(area(q)))
before, plain = p.snapshot(), q.snapshot()
again = p.snapshot(); check("4 the RC itself reads its runs the same twice", not differ(before, again), differ(before, again)[:5])
def held(at):
    """What the engine holds of its runs, by context: from the RC's files, or from a copy of the database (its owner keeps it locked)."""
    if (at / "journal").is_dir() and files(at): return sorted((j["context"], hashlib.sha256(base64.b64decode(j["payload"])).hexdigest()) for f in (at / "journal").iterdir() for j in [json.loads(f.read_text())])
    copy = T / "copy"; shutil.rmtree(copy, ignore_errors=True); copy.mkdir()
    for f in at.glob("objects.sqlite3*"): shutil.copy(f, copy)
    db = sqlite3.connect(copy / "objects.sqlite3"); return sorted((c, hashlib.sha256(b).hexdigest()) for c, b in db.execute("select context, body from payloads"))
old_p, old_q = held(area(p)), held(area(q)); say("payloads", len(old_p), len(old_q), old_p[:3])
p.lock(); h.kill(signal.SIGTERM)
kept = T / "kept"; kept.mkdir(); 
def put(src, dst):
    if dst.exists(): shutil.rmtree(dst)
    subprocess.run(["cp", "-a", str(src), str(dst)], check=True)
put(h.dir, kept / "home"); put(T / "projects", kept / "projects")
replaced()

def opened(tag, proj=p, was=before, had=None):
    if proj is p: u = p.unlock(); check(f"{tag}: it unlocks", u.code == 0, u)
    now = proj.snapshot(); d = differ(was, {k: v for k, v in now.items() if k in was}); check(f"{tag}: every record of {len(was)} runs reads the same before a run", not d, d[:8]); say("files still there", files(area(proj)))
    w = word("new"); o = proj.echo(w); check(f"{tag}: it runs", o.code == 0 and w in o.out, o)
    check(f"{tag}: journal/ is gone", not (area(proj) / "journal").exists(), files(area(proj)))
    have = collections.Counter(held(area(proj))); lost = collections.Counter(had) - have; check(f"{tag}: all {len(had)} of the engine's payloads are in the database, byte for byte ({sum(have.values())} now)", not lost, list(lost)[:5])
    now = proj.snapshot(); d = differ(was, {k: v for k, v in now.items() if k in was}); check(f"{tag}: every record reads the same after it", not d, d[:8])
    if proj is p: l = p.lock(); check(f"{tag}: it locks", l.code == 0, l)
h.start(); say(h.cozy("--version").out.strip()); runs_mine(); opened("4 opened by this build", had=old_p); opened("4 a plain project", q, plain, old_q)
h.kill(signal.SIGTERM)

def killed(tag, when):
    """The move cut short by SIGKILL once `when(files left, files at first)`."""
    put(kept / "home", h.dir); put(kept / "projects", T / "projects"); h.start()
    r = h.popen("unlock", "--passphrase-file", p.passfile, "--json", cwd=p.dir)
    t, at, first, left = time.time(), None, None, None
    pid = h.pid()
    runtime = p.dir / ".vault-runtime"
    while time.time() - t < 20:
        if at is None:
            for d in runtime.glob("*/*"):
                if (d / ".vault-machine/journal").is_dir(): at = d / ".vault-machine"
            if at is None:
                time.sleep(0.002); continue
            first = files(at); began = time.time()
            reader = None
            r.communicate(); reader = h.popen("run", f"{T}/pkg/module.wasm/echo", "input=cut", "--json", cwd=p.dir); began = time.time()
        left = files(at); wal = 0
        try: wal = (at / "objects.sqlite3-wal").stat().st_size
        except OSError: pass
        if when(left, first, wal, time.time() - began): os.kill(pid, signal.SIGKILL); break
        if left == 0: break
    reader and reader.communicate(); time.sleep(0.2)
    say(f"{tag}: killed with {left} of {first} files left, WAL {wal}, {1e3*(time.time()-began):.0f} ms after the view opened; still there:", files(at) if at.exists() else "view gone")
    h.start(); say("vault", p.vault()); p.lock(); opened(tag, had=old_p); h.kill(signal.SIGTERM)
    return left, first
mid = 0
for frac in (0.95, 0.6, 0.2):
    left, first = killed(f"4 killed with {frac:.0%} of the files left", lambda l, f, w, s: l <= f * frac); mid += 0 < (left or 0) < (first or 0)
check("4 at least one kill was in the middle of the removal", mid)
killed("4 killed as the copy is written", lambda l, f, w, s: w > 0)
killed("4 killed before anything moved", lambda l, f, w, s: s > 0.02)
finish()
