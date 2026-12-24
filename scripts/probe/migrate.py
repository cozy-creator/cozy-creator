"""Item 4: runs of the RC's build, opened by this one; again killed in the middle of the move."""
import os, threading
from lib import *
rc, mine = os.environ["COZY_RC"], os.environ["COZY_MINE"]
h = Home("home", rc); say(h.cozy("--version").out.strip()); h.start()
pkg = package(); h.cozy("package", "build", pkg, "--json")
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"
p = Project(h, "old"); q = Project(h, "plain", plain=True)
RUNS = int(os.environ.get("RUNS", "40"))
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
p.lock(); h.kill(signal.SIGTERM)
kept = T / "kept"; kept.mkdir(); 
def put(src, dst):
    if dst.exists(): shutil.rmtree(dst)
    subprocess.run(["cp", "-a", str(src), str(dst)], check=True)
put(h.dir, kept / "home"); put(T / "projects", kept / "projects")
h.binary = mine

def opened(tag):
    u = p.unlock(); check(f"{tag}: it unlocks", u.code == 0, u)
    now = p.snapshot(); check(f"{tag}: every record of {len(before)} runs reads the same", not differ(before, now), differ(before, now)[:8])
    check(f"{tag}: journal/ is gone", not (area(p) / "journal").exists(), files(area(p)))
    w = word("new"); o = p.echo(w); check(f"{tag}: it runs", o.code == 0 and w in o.out, o)
    l = p.lock(); check(f"{tag}: it locks", l.code == 0, l)
h.start(); say(h.cozy("--version").out.strip()); opened("4 opened by this build")
now = q.snapshot(); check("4 a plain project's records read the same", not differ(plain, now), differ(plain, now)[:8]); check("4 plain: journal/ is gone", not (q.dir / ".vault-machine/journal").exists())
h.kill(signal.SIGTERM)

def killed(tag, when):
    """The move cut short by SIGKILL once `when(files left, files at first)`."""
    put(kept / "home", h.dir); put(kept / "projects", T / "projects"); h.start()
    r = h.popen("unlock", "--passphrase-file", p.passfile, "--json", cwd=p.dir)
    t, at, first, left = time.time(), None, None, None
    pid = h.pid()
    runtime = p.dir / ".vault-runtime"
    while time.time() - t < 60:
        if at is None:
            for d in runtime.glob("*/*"):
                if (d / ".vault-machine/journal").is_dir(): at = d / ".vault-machine"
            if at is None:
                time.sleep(0.002); continue
            first = files(at); began = time.time()
            reader = h.popen("run", "ls", "--limit", "0", "--json", cwd=p.dir)
        left = files(at); wal = 0
        try: wal = (at / "objects.sqlite3-wal").stat().st_size
        except OSError: pass
        if when(left, first, wal, time.time() - began): os.kill(pid, signal.SIGKILL); break
        if left == 0: break
    r.communicate(); time.sleep(0.2)
    say(f"{tag}: killed with {left} of {first} files left, WAL {wal}, {1e3*(time.time()-began):.0f} ms after the view opened; still there:", files(at) if at.exists() else "view gone")
    h.start(); say("vault", p.vault()); p.lock(); opened(tag); h.kill(signal.SIGTERM)
    return left, first
mid = 0
for frac in (0.95, 0.6, 0.2):
    left, first = killed(f"4 killed with {frac:.0%} of the files left", lambda l, f, w, s: l <= f * frac); mid += 0 < (left or 0) < (first or 0)
check("4 at least one kill was in the middle of the removal", mid)
killed("4 killed as the copy is written", lambda l, f, w, s: w > 0)
killed("4 killed before anything moved", lambda l, f, w, s: s > 0.005)
finish()
