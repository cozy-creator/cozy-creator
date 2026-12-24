"""Item 4 again: thousands of the RC's journal files, one damaged on the disk and one cut short, moved in by this build."""
import base64, hashlib, os, re, statistics
from lib import *
rc, mine = os.environ["COZY_RC"], os.environ["COZY_MINE"]
cozy = T / "cozy"; shutil.copy(rc, cozy)
h = Home("home", str(cozy)); say(h.cozy("--version").out.strip()); h.start(); package(h)
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"
MANY, RUNS = int(os.environ.get("MANY", "4000")), 20
p, q, other = Project(h, "locked"), Project(h, "plain", plain=True), Project(h, "other", plain=True)
for proj in (p, q):
    for i in range(RUNS):
        o = proj.echo(word(f"old{i}"))
        if o.code: check("the RC runs it", False, o); finish()
o = other.echo(word("other")); check("the RC runs it in a third project", o.code == 0, o)
area = lambda proj: (p.view() if proj is p else proj.dir) / ".vault-machine"
def fill(proj):
    """Copies of its own runs' files, under names and contexts of their own, up to MANY."""
    at = area(proj) / "journal"; real = [f.read_bytes() for f in at.iterdir()]
    say(f"{proj.dir.name}: {len(real)} files of {RUNS} runs, {statistics.mean(map(len, real)):.0f} bytes on average, {max(map(len, real))} at most")
    for i in range(MANY - len(real)):
        j = json.loads(real[i % len(real)]); j["context"] = f"copy{i // len(real)}:{j['context']}"
        (at / f"{os.urandom(16).hex()}.blob").write_text(json.dumps(j, separators=(",", ":")))
    say(f"{proj.dir.name}: now {len(os.listdir(at))} files, {sum(f.stat().st_size for f in at.iterdir()) / 1e6:.1f} MB")
fill(p); fill(q)
def backing(): return {Path(d) / f for d, dirs, files in os.walk(p.dir) for f in files if ".vault-runtime" not in d}
was = backing(); at = area(p) / "journal"
hurt = f"{os.urandom(16).hex()}.blob"; (at / hurt).write_text(json.dumps({"format": 1, "project_id": "x", "generation": 1, "context": "hurt", "payload": base64.b64encode(os.urandom(30000)).decode()}))
fd = os.open(at / hurt, os.O_RDONLY); os.fsync(fd); os.close(fd); os.sync(); new = sorted(backing() - was, key=lambda f: -f.stat().st_size); say("its ciphertext", [(str(f.relative_to(p.dir)), f.stat().st_size) for f in new])
torn = f"{os.urandom(16).hex()}.blob"
for proj in (p, q): (area(proj) / "journal" / torn).write_bytes(next(f for f in (area(proj) / "journal").iterdir()).read_bytes()[:200])
before = {proj: proj.snapshot() for proj in (p, q)}
p.lock(); h.kill(signal.SIGTERM)
check("one file on the disk is the damaged one's", len(new) >= 1)
data = bytearray(new[0].read_bytes()); 
for i in range(len(data) // 2, len(data) // 2 + 64): data[i] ^= 0xff
new[0].write_bytes(data)
shutil.copy(mine, T / "cozy.new"); os.replace(T / "cozy.new", cozy); h.start(); say(h.cozy("--version").out.strip())
u = p.unlock(); check("it unlocks", u.code == 0, u)
try: (area(p) / "journal" / hurt).read_bytes(); check("the damaged file can't be read", False, "it was read")
except OSError as e: check("the damaged file can't be read", True); say("reading it:", e)
warm = [other.echo(word("warm")).ms for _ in range(4)]; say("a run in a third project", [round(x) for x in warm])
for proj, left in ((p, {hurt, torn}), (q, {torn})):
    name = proj.dir.name; at = area(proj) / "journal"; w = word("new"); t = time.time()
    first = h.popen("run", f"{T}/pkg/module.wasm/echo", f"input={w}", "--json", cwd=proj.dir); beside = []
    while first.poll() is None and len(beside) < 200: beside.append(round(other.echo(word("beside")).ms))
    out, err = first.communicate(); ms = (time.time() - t) * 1e3
    check(f"{name}: it runs with {MANY} files to move", first.returncode == 0 and w in out, (out[-800:], err[-800:]))
    say(f"{name}: that first run ended within {ms:.0f} ms; runs in the third project meanwhile", beside)
    second = [proj.echo(word("again")) for _ in range(3)]; check(f"{name}: and runs again", all(o.code == 0 for o in second), second[-1]); say(f"{name}: the next ones", [round(o.ms) for o in second])
    stay = set(os.listdir(at)) if at.is_dir() else set(); check(f"{name}: only what can't be read stays", stay == left, (len(stay), sorted(stay)[:5], sorted(left)))
    now = proj.snapshot(); d = differ(before[proj], {k: v for k, v in now.items() if k in before[proj]}); check(f"{name}: every record of its {len(before[proj])} earlier runs reads the same", not d and len(before[proj]) == RUNS, d[:8])
logs = "\n".join(f.read_text(errors="replace") for f in (h.dir / ".cozy").rglob("*.log*") if f.is_file())
for l in logs.splitlines():
    if "earlier journal files moved" in l or "stays where it is" in l: say("log:", l[:400])
check("each file left is named in the log", hurt in logs and torn in logs)
check("nothing it couldn't move says what it held", "CANARY" not in "\n".join(l for l in logs.splitlines() if "stays" in l))
o = p.lock(); check("it locks", o.code == 0, o); u = p.unlock(); o = p.echo(word("later")); check("unlocked again, it runs", u.code == 0 and o.code == 0, o)
finish()
