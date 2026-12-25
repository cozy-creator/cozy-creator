"""cl-1518, with the fix: another program reads a project's records or writes to them, as a run starts, goes and ends."""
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


HOLD = """
import sqlite3, sys, time
c = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=0.2); t = time.time()
while True:
    try:
        if sys.argv[2] == "write": c.execute("BEGIN IMMEDIATE")
        else: c.execute("BEGIN"); c.execute("SELECT count(*) FROM payloads").fetchone()
        break
    except sqlite3.OperationalError as e:
        try: c.execute("ROLLBACK")
        except sqlite3.OperationalError: pass
        if time.time() - t > 5: print("refused:", e, flush=True); sys.exit(1)
        time.sleep(0.05)
print("held", flush=True); sys.stdin.read()
"""
def hold(path, how):
    """Another process with the file: its own connection, in a transaction, till `drop`."""
    q = subprocess.Popen([sys.executable, "-c", HOLD, str(path), how], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); said = q.stdout.readline().strip(); return q, said
def drop(q):
    try: q.stdin.close()
    except OSError: pass
    q.wait()
def records(p): return (p.view() if p.enc else p.dir) / ".vault-machine/objects.sqlite3"
def up(p):
    p.h.start()
    if p.enc: o = p.unlock(); say("unlock:", o.code, o.err[-200:].strip())
TAIL = []  # From each run's last word to its end.
def ask(p, tag, bound, release=None, after=20):
    """One short answer: when its first word came, what its reader was told before, and how it ended. `release`d `after` s."""
    t = time.time(); q = p.h.popen("run", TOOL, "prompt=SAY 20 5", "--json", cwd=p.dir); late = threading.Timer(bound, q.kill); late.start(); first, end, told, rid, let, last = None, None, [], None, [], None
    if release: threading.Timer(after, lambda: (let.append(time.time() - t), drop(release))).start()
    for l in q.stdout:
        v = json.loads(l); r = v.get("run")
        if isinstance(r, dict): rid = rid or r["id"]; end = r if r.get("status") in ("completed", "failed", "canceled") else end
        if str(v.get("type")).endswith("output_text.delta"): last = time.time() - t; first = first or last
        elif first is None:
            m = v.get("reason") or v.get("message") or (isinstance(v.get("log"), dict) and v["log"].get("text")) or (isinstance(r, dict) and r.get("waiting"))
            if m and (not told or told[-1][1] != m): told.append((round(time.time() - t, 1), m))
    q.wait(); late.cancel(); say(f"{tag}: first word after {first and round(first * 1e3)} ms, let go at {let}, {(end or {}).get('status')} {(end or {}).get('reason')}, over at {time.time() - t:.1f} s, {round(time.time() - t - last, 2) if last else None} s after its last word"); TAIL.append(round(time.time() - t - last, 2) if last else None); [say("   told", *x) for x in told[:14]]; err = q.stderr.read().strip(); err and say("   stderr", err[-400:]); return first, end, told, let
def health(h, since):
    for f in h.dir.rglob("health.log*"):
        for l in open(f, errors="replace"):
            if re.search("panicked|stop_late|slow request", l) and l not in since: since.add(l); say("   health:", l.strip()[:260])
watchdog(2400); FIRST = {}; enc = ENC; kind = "encrypted" if enc else "plain"; P2 = {}
def project(side):
    h = HOMES[side]
    if enc: p = started(side, f"rec-{side}")
    else: p = Project(h, f"rec-plain-{side}", True); p.id = p.info.get("id") or p.info["project"]["id"]; installed(h, p)
    p.enc = enc; return p
# The first word, both sides in turns.
for side in ("rc", "mine"): HOMES[side].start(); P2[side] = project(side); ask(P2[side], f"{side}, the first", 60); HOMES[side].kill(signal.SIGTERM)
for turn in range(3):
    for side in ("rc", "mine"):
        p = P2[side]; up(p); ask(p, "warm", 60); FIRST.setdefault(side, []).extend(ask(p, "again", 60)[0] for _ in range(8)); p.h.kill(signal.SIGTERM)
say(kind, "first word, ms:", {k: sorted(round((x or 0) * 1e3) for x in v) for k, v in FIRST.items()})
p = P2["mine"]; h = p.h; up(p); f = records(p); since = set(); ask(p, "warm", 60)
# Another project on the same machine, which nothing may hold up.
q2 = Project(h, "beside", True); q2.id = q2.info.get("id") or q2.info["project"]["id"]; installed(h, q2); ask(q2, "beside, nothing held", 60)
def told_of(a): return [(s, m) for s, m in a[2] if "objects.sqlite3 is open in another program" in m]
def ended(p, rid, bound=30):
    """How run `rid` ended, and after how many s."""
    t = time.time()
    while time.time() - t < bound:
        v = p.cozy("run", "show", rid, "--json").json() or {}; v = v.get("run", v)
        if v.get("status") in ("completed", "failed", "canceled"): return v["status"], v.get("reason"), round(time.time() - t, 1)
        time.sleep(0.3)
    return v.get("status"), v.get("reason"), None
def free(p, tag, bound=10):
    """The last run has ended: another program writes again."""
    t = time.time(); q, said = hold(records(p), "write"); drop(q); check(f"{kind}, {tag}: another program can write again", said == "held", (said, time.time() - t))
def runs(tag, q, how, after):
    """A run asked while `q` holds the file, for `after` s, and one of another project meanwhile."""
    beside = []; late = threading.Timer(3, lambda: beside.append(ask(q2, f"beside, {tag}", 60)[0])); late.start()
    a = ask(p, tag, after + 60, q, after); late.join(); check(f"{kind}, {tag}: the run completes", (a[1] or {}).get("status") == "completed", a[1])
    check(f"{kind}, {tag}: another project's run waits for nothing", beside[0] and beside[0] < 3, beside)
    if how == "read": check(f"{kind}, {tag}: it waits for nothing", a[0] and a[0] < 3, a[0])
    else:
        check(f"{kind}, {tag}: its reader is told which file, within 8 s", told_of(a) and told_of(a)[0][0] < 8, a[2]); check(f"{kind}, {tag}: nobody blames the machine", not any("hasn't answered" in m for _, m in a[2]), a[2])
        check(f"{kind}, {tag}: it goes on within 12 s of the file's release", a[0] and a[3] and a[0] - a[3][0] < 12, (a[0], a[3]))
    free(p, tag); health(h, since)
for how, after in (("read", 12), ("write", 12), ("write", 45)):
    q, said = hold(f, how); check(f"{kind}, open: another program gets its {how}", said == "held", said); runs(f"a {how} of {after} s begun while it's open", q, how, after); drop(q)
for how, after in (("read", 12), ("write", 30)):
    h.kill(signal.SIGTERM); up(p); q, said = hold(f, how); check(f"{kind}, just started: another program gets its {how}", said == "held", said); runs(f"a {how} of {after} s begun before", q, how, after); drop(q)
# Tried in the middle of a run: a read is let in, a write isn't, and the run goes on as if neither were there.
for how in ("read", "write"):
    was = []
    def then(rid):
        q, said = hold(f, how); was.append(said); time.sleep(4); drop(q)
    got, end, rid, top = asked(p, f"{kind}, a {how} tried in the middle", 300, then); status, kept = text(p, rid); LONGEST[how] = round(top, 1)
    check(f"{kind}, a {how} tried in the middle: " + ("it's let in" if how == "read" else "it's refused as locked"), was and (was[0] == "held") == (how == "read") and (how == "read" or "locked" in was[0]), was)
    check(f"{kind}, a {how} tried in the middle: every word came, and it completed whole", got == whole and status == "completed" and kept == whole, (len(got), status, len(kept), end)); free(p, f"a {how} tried in the middle"); health(h, since)
def sent(p, prompt): o = p.cozy("run", TOOL, prompt, "--detach", "--json"); v = o.json() or {}; v = v.get("run", v); check("a run is sent", v.get("id"), o); return v.get("id")
# Stop: of a run the machine hasn't taken yet, as a program writes, and of one that says its words, with another waiting behind it.
q, said = hold(f, "write"); rid = sent(p, "prompt=SAY 20 5"); time.sleep(5); o = p.cozy("run", "cancel", rid, "--json"); was = ended(p, rid); check(f"{kind}, a write held: a run waiting for it can be stopped", was[0] == "canceled" and was[2] is not None and was[2] < 5, (o, was)); drop(q)
one = sent(p, f"prompt=SAY {N2} {MS}"); time.sleep(3); two = sent(p, "prompt=SAY 20 5"); three = sent(p, "prompt=SAY 20 5"); p.cozy("run", "cancel", two, "--json"); p.cozy("run", "cancel", one, "--json")
was = [ended(p, x)[0] for x in (one, two, three)]; check(f"{kind}, stopped as it runs and as it waits, and the one behind them completes", was == ["canceled", "canceled", "completed"], was); free(p, "runs stopped"); health(h, since)
# A reader keeps one snapshot through many runs: how the log grows, and that it begins again after.
wal = Path(str(f) + "-wal"); size = lambda: wal.stat().st_size if wal.exists() else 0
q, said = hold(f, "read"); sizes = [size()]
for i in range(12): ask(p, "under a reader", 60); sizes.append(size())
n = sent(p, f"prompt=SAY {N2} {MS}"); ended(p, n, 60); sizes.append(size()); drop(q); after = [size()]
for i in range(12): ask(p, "after the reader", 60); after.append(size())
say(f"{kind}, the log's KiB: under a reader", [x >> 10 for x in sizes], "after it", [x >> 10 for x in after]); check(f"{kind}, once the reader is gone the log doesn't grow on", after[-1] <= sizes[-1] + (1 << 20), (sizes, after))
# A program that writes whenever it's let in, a second each time, through many runs: it comes between them, never into one.
GREEDY = """
import sqlite3, sys, time
c = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=0); n = 0; go = time.time() + float(sys.argv[2])
while time.time() < go:
    try: c.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError: time.sleep(0.004); continue
    n += 1; time.sleep(1); c.execute("ROLLBACK"); time.sleep(0.3)
print(n)
"""
q = subprocess.Popen([sys.executable, "-c", GREEDY, str(f), "60"], stdout=subprocess.PIPE, text=True); did = []; TAIL.clear()
while q.poll() is None: a = ask(p, "beside one that writes whenever it can", 60); did.append((a[1] or {}).get("status"))
say(f"{kind}, from the last word to the end beside it, s:", TAIL); check(f"{kind}, a program that writes whenever it can: each run ends within 2 s of its last word", all(x is not None and x < 2 for x in TAIL), TAIL)
n = int(q.stdout.read()); check(f"{kind}, a program that writes whenever it can: every run completes, and it gets in too", n > 3 and len(did) > 3 and set(did) == {"completed"}, (n, did)); health(h, since)
# Stopped just after its last word, beside the same program: the run ends at once, one way or the other, and the next one goes on.
q = subprocess.Popen([sys.executable, "-c", GREEDY, str(f), "45"], stdout=subprocess.PIPE, text=True)
for i in range(6):
    r = h.popen("run", TOOL, "prompt=SAY 20 5", "--json", cwd=p.dir); rid, words = None, 0
    for l in r.stdout:
        v = json.loads(l); rid = rid or (v.get("run") or {}).get("id"); words += str(v.get("type")).endswith("output_text.delta")
        if words >= 20: break
    t = time.time(); o = p.cozy("run", "cancel", rid, "--json"); was = ended(p, rid); r.kill(); r.wait(); say(f"  stopped {i} just after its last word: cancel {o.code} in {o.ms:.0f} ms, then {was}"); check(f"{kind}, stopped just after its last word beside a writer, {i}: it ends within 3 s", was[2] is not None and was[2] < 3, (o, was))
a = ask(p, "after those stops", 60); check(f"{kind}, after those stops the next run completes", (a[1] or {}).get("status") == "completed", a[1]); q.kill(); q.wait(); health(h, since)
# Another program checks, repairs and empties the log of the records of an open project without a run.
c = sqlite3.connect(f, isolation_level=None, timeout=5); did = [c.execute(x).fetchall() for x in ("PRAGMA integrity_check", "REINDEX", "VACUUM", "PRAGMA wal_checkpoint(TRUNCATE)")]; c.close(); a = ask(p, "after another program's repair", 60)
check(f"{kind}, open and without a run: another program checks, repairs and packs the file, and the next run completes", did[0] == [("ok",)] and (a[1] or {}).get("status") == "completed", (did, a[1]))
# Killed with a run under way, while a reader is there; then with a writer in between the kill and the next start.
for how in ("read", "write"):
    rid = sent(p, f"prompt=SAY {N2} {MS}"); time.sleep(4); q, said = hold(f, "read") if how == "read" else (None, None); h.kill()
    if how == "write": q, said = hold(f, "write"); say("after the kill:", said)
    up(p); beside = ask(q2, f"beside, after a kill, a {how} held", 60); check(f"{kind}, killed, a {how} held: another project's run goes on", (beside[1] or {}).get("status") == "completed" and beside[0] < 5, beside[:2])
    if how == "write":
        a = ask(p, "a new run after a kill, the file still held", 90, q, 10); check(f"{kind}, killed, a write still held: a new run waits, and completes after", (a[1] or {}).get("status") == "completed" and a[0] and a[3] and a[0] - a[3][0] < 12, a); check(f"{kind}, killed, a write still held: its reader is told which file", bool(told_of(a)), a[2]); drop(q)
    was = ended(p, rid, 90); say(f"{kind}, killed, a {how} held: the run", was); check(f"{kind}, killed, a {how} held: the interrupted run ends", was[2] is not None, was)
    if how == "read": drop(q)
    a = ask(p, f"after the kill, a {how}", 60); check(f"{kind}, killed, a {how} held: the next run completes", (a[1] or {}).get("status") == "completed", a[1]); free(p, f"killed, a {how} held"); health(h, since)
# Calcifer stops with a run waiting for the file, and starts again.
q, said = hold(f, "write"); r = h.popen("run", TOOL, "prompt=SAY 20 5", "--json", cwd=p.dir); time.sleep(8); t = time.time(); h.kill(signal.SIGTERM); gone = time.time() - t; r.kill(); r.wait(); drop(q); check(f"{kind}, a write held: Calcifer stops", gone < 15, gone); health(h, since)
up(p); ask(p, "after it all", 60)
h.kill(signal.SIGTERM); up(p); c = sqlite3.connect(f, timeout=20); check(f"{kind}, the records are sound", c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]); c.close(); h.kill(signal.SIGTERM); logs(h); health(h, since); say(LONGEST)
finish()
