"""cl-1531, aimed at the switch: the power fails (ext4 is shut down hard) seconds after a project is made encrypted, or an existing one is encrypted: is it still there?"""
import http.client, os, queue, threading
from lib import *
ENC = os.environ.get("KIND") == "encrypted"
say(next(l for l in open("/proc/cpuinfo") if l.startswith("model name")).strip(), os.cpu_count())
HOMES = {side: Home("home-" + side, os.environ[f"COZY_{side.upper()}"]) for side in ("rc", "mine")}
h = HOMES["rc"]; h.start(); package(h)
d = T / "talk"; d.mkdir(exist_ok=True); shutil.copy(T / "pkg/module.wasm", d / "module.wasm")
(d/"cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Says words"

[[functions]]
name = "talk"
accelerator = false
tool = { label = "Talk" }
[functions.request]
fields = [
  { name = "prompt", type = { prompt = ["image"] }, wire = "required" },
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }] } }, default = [], wire = "optional" },
]
[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }]
''')
o = h.cozy("package", "build", d, "--json"); check("the talking package builds", o.code == 0, o)
shutil.copy(d/"manifest.json", d/"interface.json"); say((d/"interface.json").read_text())
TOOL = "journeys/talk/talk"
N, MS = int(os.environ.get('WORDS', 300)), 11
full = "".join(f"w{i:05} " for i in range(N))


from playwright.sync_api import sync_playwright
def installed(h, p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

(T / "projects").mkdir(exist_ok=True); image = T / "disk.ext4"  # Cozy keeps 1 GB of a disk free: on less, no run starts
subprocess.run(f"truncate -s 4G {image} && mkfs.ext4 -q -m 0 {image} && sudo mount -o loop {image} {T / 'projects'} && sudo chown $(id -u) {T / 'projects'}", shell=True, check=True)
def most(kept, got):
    """`kept` is what was `got`, but for its last 256 bytes or an eighth of it; the one word under way when it was cut comes on top of the eighth."""
    kept, got = " ".join(kept.split()), " ".join(got.split()); gone = len(got) - len(kept)
    return bool(kept) and (kept.startswith(got) or got.startswith(kept)) and gone <= min(256, len(kept) // 8 + 7)

def started(side, name):
    """An encrypted project, and a plain one from which the package is installed."""
    installed(HOMES[side], Project(HOMES[side], "plain-" + name, True)); p = Project(HOMES[side], name); p.id = p.info.get("id") or p.info["project"]["id"]; say(p.vault()); return p
def back(h, p):
    """Calcifer is started again after a kill, and the project unlocked."""
    h.start(); o = p.unlock(); say("unlock:", o.code, o.err[-200:].strip())
h.kill(signal.SIGTERM)


import collections, sqlite3, threading
def watchdog(limit):
    """A script that hangs, or a disk or a memory that fills, leaves no log on GitHub: this says what is going on, and ends it."""
    was = {}
    def look():
        while True:
            time.sleep(3); free = shutil.disk_usage("/").free >> 20; mem = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) >> 10
            if time.time() - T0 < limit and free > 4000 and mem > 1500: continue
            say(f"STOPPED BY ITS WATCHDOG: free disk {free} MB, free memory {mem} MB")
            for f in sorted((f for f in T.rglob("*") if f.is_file()), key=lambda f: -f.stat().st_size)[:12]: say(f.stat().st_size >> 10, "KB", f)
            for h in HOMES.values():
                for f in h.dir.rglob("*.log*"): say(f, "\n" + subprocess.run(["tail", "-n", "25", str(f)], text=True, capture_output=True).stdout[-5000:])
            say(subprocess.run(["ps", "-eo", "pid,stat,etimes,cputimes,rss,args", "--sort=-cputimes"], text=True, capture_output=True).stdout[:3500]); os._exit(3)
    threading.Thread(target=look, daemon=True).start()
import re
N2 = 1200; whole = "".join(f"w{i:05} " for i in range(N2)); LONGEST = {}; P = {}
def lock(path, seconds=5):
    c = sqlite3.connect(path, isolation_level=None, timeout=20); c.execute("BEGIN IMMEDIATE"); t = time.time()
    time.sleep(seconds); c.execute("ROLLBACK"); c.close(); say(f"held {path.name} {time.time() - t:.2f} s")
def project_db(p): return p.view() / "project.db"
def engine_db(p): return max(p.h.dir.rglob("executions.sqlite3"), key=lambda f: f.stat().st_mtime)
def asked(p, tag, at, then, bound=75):
    """An answer read to its end, `then(run)` begun beside it at its `at`th piece: what came, the gaps, how it ended."""
    q = p.h.popen("run", TOOL, f"prompt=SAY {N2} {MS}", "--json", cwd=p.dir); got, times, beside, end, rid = "", [], None, None, None; late = threading.Timer(bound, q.kill); late.start(); began = time.time()
    for l in q.stdout:
        v = json.loads(l); r = v.get("run")
        if isinstance(r, dict): rid = rid or r["id"]; end = r if r.get("status") in ("completed", "failed", "canceled") else end
        if str(v.get("type")).endswith("output_text.delta"):
            got += v["delta"]; times.append(time.time())
            if len(times) == at: beside = threading.Thread(target=then, args=(rid,)); beside.start()
    q.wait(); late.cancel()
    if beside: beside.join()
    gaps = [b - a for a, b in zip(times, times[1:])] or [0]; top = max(gaps) * 1e3
    say(f"{tag}: {len(times)} pieces, longest gap {top:.1f} ms after word {gaps.index(max(gaps)) + 1}, median {sorted(gaps)[len(gaps) // 2] * 1e3:.1f}, {time.time() - began:.1f} s | {(end or {}).get('status')} {(end or {}).get('reason')} | {q.stderr.read()[-300:]}")
    check(f"{tag}: it ended by itself", end, f"still going {bound} s after it was asked"); return got, end or {}, rid, top
def text(p, rid):
    v = p.cozy("run", "show", rid, "--json", "--full").json() or {}; v = v.get("run", v); return v.get("status"), (v.get("result") or {}).get("text") or ""
def goes_on(p, side, name, at, then):
    got, end, rid, top = asked(p, f"{side}, {name}", at, then); LONGEST.setdefault(name, {}).setdefault(side, []).append(round(top, 1))
    check(f"{side}, {name}: every word came, once", got == whole, (len(got), got[-40:])); status, kept = text(p, rid); check(f"{side}, {name}: it completed whole", status == "completed" and kept == whole, (status, len(kept)))
def logs(h):
    for f in h.dir.rglob("*.log*"):
        for l in open(f, errors="replace"):
            if re.search("can't be written|isn't on the disk|wasn't written|panicked|not written|couldn't save", l): say(f.name, l.strip()[:300])


def fill(rid=None, seconds=5):
    f = os.open(T / "projects/fill", os.O_CREAT | os.O_WRONLY)
    os.posix_fallocate(f, 0, shutil.disk_usage(T / "projects").free - (8 << 20)); os.lseek(f, 0, os.SEEK_END)
    for size in (1 << 20, 4096, 512):
        try:
            while os.write(f, b"x" * size): pass
        except OSError as e: why = e
    os.close(f); say("the project's disk:", why, shutil.disk_usage(T / "projects").free, "bytes free"); time.sleep(seconds); (T / "projects/fill").unlink(); say("room again")

def state(p, tag):
    """Every way in: the CLI's, and each file of the database read whole, by another program."""
    v = p.view()
    for a in (("run", "ls", "--json"), ("get", "--json"), ("vault", "status", "--json")):
        o = p.cozy(*a, timeout=40); say(f"  {tag}: cozy {' '.join(a)}: {o.code} {o.ms:.0f} ms", (o.err or o.out)[-260:].strip() if o.code else "ok")
    for f in sorted(v.glob("project.db*")) + sorted((v / ".vault-machine").glob("objects.sqlite3*")) if v else []:
        bad, n = [], 0
        try:
            with open(f, "rb", buffering=0) as r:
                size = f.stat().st_size
                for at in range(0, size, 4096):
                    r.seek(at)
                    try: n += len(r.read(4096))
                    except OSError as e: bad.append((at, e.errno))
            say(f"  {tag}: {f.name}: {size} bytes, {n} read, blocks that can't be read: {len(bad)} {bad[:4]}")
        except OSError as e: say(f"  {tag}: {f.name}: {e}")
def edit(p, tag):
    o = subprocess.run([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), input=f'note{int(time.time() * 10)}:\n  kind: text\n  {TOOL}:\n    prompt: "{"x" * 3000}"\n', text=True, capture_output=True, timeout=60); say(f"  {tag}: an edit:", o.returncode, (o.stdout + o.stderr)[-260:].strip()); return o.returncode
def run(p, tag, bound=30):
    q = p.h.popen("run", TOOL, "prompt=SAY 20 5", "--json", cwd=p.dir); late = threading.Timer(bound, q.kill); late.start(); out, err = q.communicate(); late.cancel(); say(f"  {tag}: a run: exit {q.returncode}", out.strip().splitlines()[-1][-330:] if out.strip() else "", err[-300:].strip()); return q.returncode

def under(p, name):
    """The encrypted file of `name` in the project's folder, by its size: 16 bytes, then 12 + 16 more for each 4096."""
    size = (p.view() / name).stat().st_size; want = 16 + size + 28 * -(-size // 4096)
    found = [f for f in p.dir.rglob("*") if ".vault-runtime" not in f.parts and f.is_file() and f.stat().st_size == want]; say(f"  {name}: {size} bytes, {want} encrypted:", *[f.relative_to(p.dir) for f in found]); return found, size
def leave(n):
    """The disk filled but for `n` bytes, till `room`."""
    f = os.open(T / "projects/fill", os.O_CREAT | os.O_WRONLY); os.posix_fallocate(f, 0, shutil.disk_usage(T / "projects").free - n); os.close(f); say("  free:", shutil.disk_usage(T / "projects").free)
def room(): (T / "projects/fill").unlink(); say("  room again")
def works(p, what):
    o = p.unlock(); a = p.cozy("get", "--json", timeout=40); ok = o.code == 0 and a.code == 0; say(f"  {what}: unlock {o.code}, get {a.code}", "" if ok else (a.err or a.out)[-330:].strip()); return ok
def begun(name):
    p = started(side, name)
    q = h.popen("run", TOOL, "prompt=SAY 6000 5", "--json", cwd=p.dir); time.sleep(2); say("  the journal while a run goes:", *[f"{f.name} {f.stat().st_size}" for f in sorted(p.view().glob("project.db*"))]); return p, q
def end(p, q):
    h.kill(signal.SIGTERM); q.kill(); q.wait(); h.start()

import fcntl, struct, tarfile
watchdog(2000); SEEN = {}; KEEP = T / "damaged"; KEEP.mkdir(exist_ok=True)
def sudo(*a): return subprocess.run(["sudo", *map(str, a)], capture_output=True, text=True)
CUT = "import fcntl, os, struct, sys; f = os.open(sys.argv[1], os.O_RDONLY); fcntl.ioctl(f, 0x8004587d, struct.pack('I', 2))"
def cut(): return sudo(sys.executable, "-c", CUT, T / "projects")
def boxes(p):
    o = p.cozy("get", "--json", timeout=60); return [n["name"] for n in (o.json() or {}).get("nodes", [])] if o.code == 0 else None, (o.err or o.out)[-260:].strip()
def note(p, name, size=600):
    o = subprocess.run([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), input=f'{name}:\n  kind: text\n  {TOOL}:\n    prompt: "{"x" * size}"\n', text=True, capture_output=True, timeout=60); return o.returncode, (o.stdout + o.stderr)[-200:].strip()
def unreadable(root):
    bad = {}
    for f in sorted(root.rglob("*")):
        try:
            if not f.is_file(): continue
            with open(f, "rb", buffering=0) as r:
                for at in range(0, f.stat().st_size, 4096):
                    r.seek(at)
                    try: r.read(4096)
                    except OSError as e: bad.setdefault(str(f.relative_to(root)), []).append(at)
        except OSError as e: bad[str(f.relative_to(root))] = str(e)
    return bad

AGES = {}; OLD = {"old0", "old1", "old2"}; KINDS = ("a new project", "an existing one encrypted", "a new key", "decrypted")
def ready(side, name, kind):
    """What the change starts from, on the disk whole: nothing, a plain project, or an encrypted one."""
    if kind == KINDS[0]: return None
    p = Project(HOMES[side], name, kind == KINDS[1]); made = [note(p, f"old{n}", 3000) for n in range(3)]; check(f"{name}: it has its boxes", not any(c for c, _ in made), made) if any(c for c, _ in made) else None
    (p.dir if kind == KINDS[1] else p.view()).joinpath("footage.bin").write_bytes(os.urandom(2 << 20)); return p
def change(side, name, kind, p):
    """The change itself, and whether it said it was done."""
    try:
        if kind == KINDS[0]: p = Project(HOMES[side], name); return p, p.new.code == 0 and note(p, "old0", 3000)[0] == 0
        o = p.cozy("vault", *(["decrypt"] if kind == KINDS[3] else [("encrypt", "rotate")[KINDS.index(kind) - 1], "--passphrase-file", p.passfile, "--recovery-out", T / f"{name}.new"]), "--json", timeout=120)
        if o.code: say(f"  {name}: {kind}: {o.code}", (o.err or o.out)[-250:].strip())
        return p, o.code == 0
    except Exception as e: say(f"  {name}: {kind}: {e!r}"[:300]); return p, False
# Watches the project's folder as root and cuts the disk off `delay` s after the switch to the new copy began: the first file of the
# original has moved aside. For a new project: its folder has something in it.
AIMED = """import fcntl, glob, os, struct, sys, time
root, new, delay = sys.argv[1], sys.argv[2] == 'new', float(sys.argv[3]); f = os.open(sys.argv[4], os.O_RDONLY); print('ready', flush=True); was = time.time()
def begun():
    try:
        if new: return bool(os.listdir(root))
        return any(os.listdir(d) for d in glob.glob(root + '/.cozy-project-source-*'))
    except OSError: return False
while not begun():
    if time.time() - was > 60: print('never', flush=True); sys.exit(1)
t = time.perf_counter()
while time.perf_counter() - t < delay: pass
fcntl.ioctl(f, 0x8004587d, struct.pack('I', 2)); print('cut', flush=True)
"""
def tree(d): return {f.name + ("/" if f.is_dir() else ""): sorted(g.name for g in f.iterdir())[:9] if f.is_dir() and f.name.startswith(".cozy-") else "" for f in sorted(d.iterdir())} if d.is_dir() else "no folder"
LANDED = {}
for side in os.environ.get("SIDES", "rc").split():
    h = HOMES[side]; h.start(); installed(h, Project(h, f"plain-{side}", True))
    e = T / "projects/empty"; e.mkdir()
    for a in (("open", e, "--no-open", "--json"), ("get", "--json"), ("ls", "--json"), ("vault", "status", "--json"), ("new", e, "--unencrypted", "--no-open", "--json")):
        o = subprocess.run([h.binary, *map(str, a)], cwd=e, env=h.env(), text=True, capture_output=True, timeout=60); say(f"an empty folder: cozy {' '.join(map(str, a))}: {o.returncode}", (o.stdout + o.stderr)[-500:].strip(), sorted(f.name for f in e.iterdir()))
    for i in range(int(os.environ.get("REPEATS", 100))):
        kind = KINDS[i % 4]; name = f"{side}-aim-{i}"; h.start(); first = ready(side, name, kind); subprocess.run(["sync"]); r = {}
        delay = random.choice([random.uniform(0, 0.004), random.uniform(0, 0.03), random.uniform(0, 0.6)]) if kind != KINDS[0] else random.uniform(0, 0.7)
        w = subprocess.Popen(["sudo", sys.executable, "-c", AIMED, str(T / "projects" / name), "new" if kind == KINDS[0] else "switch", str(delay), str(T / "projects")], stdout=subprocess.PIPE, text=True); w.stdout.readline()
        t = threading.Thread(target=lambda: r.update(done=change(side, name, kind, first)[1])); t.start(); said = w.stdout.readline().strip(); h.kill(); t.join(130)
        for pid, cmd in processes("securefs", str(T / "projects")) + processes("__cozy_vault_supervisor"):
            try: os.kill(pid, signal.SIGKILL)
            except OSError: pass
        time.sleep(0.3)
        for l in reversed([l.split()[1] for l in open("/proc/mounts") if l.split()[1].startswith(str(T / "projects") + "/")]): sudo("umount", "-l", l)
        for _ in range(20):
            o = sudo("umount", T / "projects")
            if o.returncode == 0: break
            sudo("fuser", "-km", T / "projects"); time.sleep(0.3)
        if o.returncode: say("the disk stays busy", o.stderr); break
        m = sudo("mount", "-o", "loop", image, T / "projects"); p = first
        if p is None: p = Project.__new__(Project); p.h, p.dir, p.passfile = h, T / "projects" / name, T / f"{name}.pass"
        there = tree(p.dir); h.start()
        if kind == KINDS[0]:
            tries = []
            for a in (("open", p.dir, "--no-open", "--json"), ("get", "--json"), ("unlock", "--passphrase-file", p.passfile, "--json"), ("get", "--json")):
                o = subprocess.run([h.binary, *map(str, a)], cwd=p.dir if p.dir.is_dir() else T, env=h.env(), text=True, capture_output=True, timeout=60); tries.append((a[0], o.returncode, (o.stderr or o.stdout)[-300:].strip() if o.returncode else "ok"))
            say(f"  {side} {i}, a new project, cut {delay * 1e3:.1f} ms after its folder had something ({said}, it said done: {r.get('done')}): {there} |", *tries)
        else:
            # A cut before the new keybag is in needs the old passphrase, one after it the new.
            tries = []; ok = False; names = big = err = None; enc = (p.dir / "project.vault.keys.json").exists() or any(p.dir.glob(".cozy-*"))
            if enc: o = p.unlock(); tries.append((o.code, (o.err or o.out)[-250:].strip() if o.code else "ok"))
            names, err = boxes(p)
            if names is not None:
                try: big = len(((p.view() if p.view() else p.dir) / "footage.bin").read_bytes()) == 2 << 20
                except Exception as x: big = repr(x)[:120]
            ok = names is not None and OLD <= set(names) and big is True; moved = [k for k in there if k.startswith(".cozy-project-source")]
            where = "after the switch" if not moved else "in the switch" if there[moved[0]] and any(k.startswith(".cozy-vault-stage") and [x for x in there[k] if x != ".vault-runtime"] for k in there) else "with the new one in place" if there[moved[0]] else "before the switch"
            LANDED.setdefault((side, kind, where), []).append(ok); say(f"  {side} {i}, {kind}, cut {delay * 1e3:.1f} ms after the switch began ({said}): {where}: {'it opens whole' if ok else 'LOST: ' + str(tries) + str(err)} | {names} {big} | {there} | then {tree(p.dir)}")
            if enc: p.lock()
        h.kill(signal.SIGTERM); shutil.rmtree(p.dir, ignore_errors=True)
for (side, kind, where), oks in sorted(LANDED.items()): say(f"{side}, {kind}, cut {where}: {sum(oks)} of {len(oks)} open whole"); check(f"{side}, {kind}, cut {where}: none is lost", all(oks))
finish()
