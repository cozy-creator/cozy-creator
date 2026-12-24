"""cl-1527: an encrypted project on a disk that fills at random moments, or that is cut off as by a power loss (ext4's own shutdown), many times: does it open, take an edit and run, and can every file in it be read?"""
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
    if True:
        page = CHROME.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); page.close()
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
def judge(p, side, kind, i, asked, saved, restart):
    """What is left: does it open, are the saved edits there, is a new one saved, does it run, can each file be read?"""
    r = {}
    if restart: o = p.unlock(); r["unlock"] = o.code == 0; why = "" if o.code == 0 else (o.err or o.out)[-260:].strip()
    else: why = ""
    names, err = boxes(p); r["opens"] = names is not None; missing = [n for n in saved if n not in (names or [])]; r["all saved edits are there"] = names is not None and not missing
    c, said = note(p, f"after{i}{int(restart)}{int(time.time() * 100)}"); r["a new edit is saved"] = c == 0; v = p.view(); bad = unreadable(v) if v and v.is_dir() else {"": "no view"}; left = {f: at for f, at in bad.items() if ".damaged-" in f or "/uses/" in f or f.endswith("owner.lock") or "/tmp/" in f or "/staging/" in f}; r["every other file can be read"] = not {f for f in bad if f not in left}
    r["it runs"] = run(p, f"{side} {kind} {i}", 40) == 0; going = None
    for _ in range(20):
        going = [(x.get("number"), x.get("status")) for x in p.runs() if x.get("status") not in ("completed", "failed", "canceled")] if names is not None else ["?"]
        if not going: break
        time.sleep(1)
    r["no run is left going"] = not going; kept = p.vault().get("kept") or []; told = [k[:120] for k in kept if "couldn't be read" in k]
    if left or told: say(f"  {side} {kind} {i}{' started again' if restart else ''}: told {told} | left unreadable {left}")
    for k, ok in r.items(): SEEN.setdefault((side, kind, "started again" if restart else "the same Calcifer"), {}).setdefault(k, []).append(ok)
    if not all(r.values()): say(f"  {side} {kind} {i}{' started again' if restart else ''}: {r} | {why} | {err if names is None else ''} | {said if c else ''} | missing {[saved.index(m) for m in missing]} of {len(saved)} | unreadable {bad}")
    return all(r.values())
def again(p, side, kind, i):
    """Locked and unlocked once more, so all of its logs are in their databases: is each file readable, and each database sound?"""
    p.lock(); o = p.unlock(); r = {"unlock": o.code == 0}; v = p.view(); bad = unreadable(v) if v and v.is_dir() else {"": "no view"}
    r["every other file can be read"] = not [f for f in bad if not (".damaged-" in f or "/uses/" in f or f.endswith("owner.lock") or "/tmp/" in f or "/staging/" in f)]; said = {}
    for name in ("project.db", ".vault-machine/objects.sqlite3"):
        try: c = sqlite3.connect(v / name, timeout=20); said[name] = c.execute("PRAGMA integrity_check").fetchall()[:3]; c.close()
        except Exception as e: said[name] = repr(e)
        r[f"{name.split('/')[-1]} is sound"] = said[name] == [("ok",)]
    for k, ok in r.items(): SEEN.setdefault((side, kind, "locked and unlocked again"), {}).setdefault(k, []).append(ok)
    if not all(r.values()): say(f"  {side} {kind} {i} locked and unlocked again: {r} | {'' if o.code == 0 else (o.err or o.out)[-300:].strip()} | {said} | unreadable {bad}")
def keep(p, tag):
    if len(list(KEEP.iterdir())) < 6: subprocess.run(["tar", "czf", str(KEEP / f"{tag}.tgz"), "--exclude=.vault-runtime", "-C", str(p.dir.parent), p.dir.name], capture_output=True); shutil.copy(p.passfile, KEEP / f"{tag}.pass")
# A block of a log breaks under a Calcifer that runs: the one that holds the end of the last commit, which the next one begins in.
def last_block(f):
    """The block the log's last frame ends in: the frames that carry the log's own salts."""
    b = f.read_bytes(); page = int.from_bytes(b[8:12], "big"); at = 32
    while at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24]: at += 24 + page
    return at, (at - 1) // 4096
def broken(p, name):
    if not (p.view() / name).is_file(): say(f"  {name} isn't there"); return False
    try: last_block(p.view() / name)
    except OSError as e: say(f"  {name} can't be read already: {e}"); return False
    view = p.view() / name; size = view.stat().st_size; end, block = last_block(view); want = 16 + size + 28 * -(-size // 4096)
    found = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]
    if len(found) != 1: say(f"  {name}: {size} bytes, {len(found)} files are as long"); return False
    with open(found[0], "r+b") as f: f.seek(16 + block * 4124 + 12 + (end - 1) % 4096 // 2); old = f.read(8); assert len(old) == 8; f.seek(-8, 1); f.write(bytes(x ^ 255 for x in old)); f.flush(); os.fsync(f.fileno())
    say(f"  {name}: {size} bytes, its commits end at {end}: block {block} broken"); return True
PW = sync_playwright().start(); CHROME = PW.chromium.launch(channel="chrome") # an open page keeps the project's database open
def wal(p, name):
    for _ in range(50):
        try:
            if (p.view() / name).stat().st_size > 32: return
        except OSError: pass
        time.sleep(0.2)
    say(f"  {name} isn't there")
for side in os.environ.get("SIDES", "rc mine").split():
    h = HOMES[side]
    for i in range(int(os.environ.get("REPEATS", 6))):
        h.start(); p = started(side, f"{side}-break-{i}"); saved = []
        for n in range(4): c, said = note(p, f"b{n}", 2000); c == 0 and saved.append(f"b{n}")
        page = CHROME.new_page(); page.goto(p.cozy("open", "--json").json()["url"]); page.wait_for_timeout(1500)
        for n in range(4, 7): c, said = note(p, f"b{n}", 2000); c == 0 and saved.append(f"b{n}")
        run(p, "before"); wal(p, "project.db-wal")
        if broken(p, "project.db-wal"):
            tries = [note(p, f"t{n}", 2000) for n in range(4)]; say(f"  {side} {i}: four edits after it:", [c for c, _ in tries], next((why for c, why in tries if c), "")); saved += [f"t{n}" for n, (c, _) in enumerate(tries) if c == 0]
            SEEN.setdefault((side, "break", "project.db, the same Calcifer"), {}).setdefault("the second edit is saved", []).append(tries[1][0] == 0); judge(p, side, "break", i, 0, saved, False)
        HOLD = "import sqlite3, sys; d = sqlite3.connect(sys.argv[1]); d.execute('SELECT COUNT(*) FROM sqlite_master').fetchall(); print('held', flush=True); sys.stdin.read()"
        other = subprocess.Popen([sys.executable, "-c", HOLD, str(p.view() / "project.db")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); other.stdout.readline(); c, _ = note(p, "held", 2000); c == 0 and saved.append("held")
        if broken(p, "project.db-wal"):
            names = lambda: sorted((f.name, f.stat().st_ino) for f in p.view().glob("project.db*")); was = names(); tries = [note(p, f"h{n}", 2000) for n in range(3)]; now = names(); other.stdin.close(); other.wait(); after = [note(p, f"r{n}", 2000) for n in range(2)]
            saved += [f"h{n}" for n, (c, _) in enumerate(tries) if c == 0] + [f"r{n}" for n, (c, _) in enumerate(after) if c == 0]
            say(f"  {side} {i}: another program has it open: three edits", [c for c, _ in tries], next((why for c, why in tries if c), ""), "| files", was, now, "| once it's closed:", [c for c, _ in after], next((why for c, why in after if c), ""), names())
            row = SEEN.setdefault((side, "break", "project.db, another program has it open"), {}); row.setdefault("nothing is touched meanwhile", []).append(was == now); row.setdefault("the second edit after it's closed is saved", []).append(after[1][0] == 0)
        else: other.stdin.close(); other.wait()
        if broken(p, ".vault-machine/objects.sqlite3-wal"):
            runs = [run(p, f"{side} {i}: run {n} after it", 40) for n in range(3)]; SEEN.setdefault((side, "break", "objects.sqlite3, the same Calcifer"), {}).setdefault("the second run works", []).append(runs[1] == 0); say(f"  {side} {i}: three runs after it:", runs)
        judge(p, side, "break", i, 0, saved, False); page.close(); h.kill(signal.SIGTERM); h.start(); judge(p, side, "break", i, 0, saved, True); again(p, side, "break", i); p.lock(); h.kill(signal.SIGTERM); shutil.rmtree(p.dir, ignore_errors=True)
for (side, kind, when), r in SEEN.items(): say(f"{side}, a block broken, {when}:", ", ".join(f"{k} {sum(v)} of {len(v)}" for k, v in r.items()))
for (side, kind, when), r in SEEN.items(): check(f"{side} {kind}, {when}: all of it", all(all(v) for v in r.values()))
finish()
