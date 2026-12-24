"""cl-1500, an encrypted project: the longest wait between two words while something else has its database: the RC and mine."""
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

watchdog(900)
for side in ("rc", "mine", "mine", "rc"):
    h = HOMES[side]; h.start()
    if side not in P: P[side] = started(side, "held-" + side)
    else: P[side].unlock()
    p = P[side]
    def edit(rid):
        beside = threading.Thread(target=lock, args=(project_db(p),)); beside.start(); time.sleep(0.2)
        o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'note{int(time.time())}:\n  kind: text\n  {TOOL}:\n    prompt: "x"\n', text=True, capture_output=True, timeout=60); beside.join(); say("the edit that waited:", o.returncode, (o.stdout + o.stderr)[-200:])
    for name, at, then in (("nothing held", 300, lambda rid: None), ("project.db held 5 s", 300, lambda rid: lock(project_db(p))), ("project.db held 5 s, an edit waiting", 300, edit),
                           ("project.db held as it ends", 1000, lambda rid: lock(project_db(p))), ("the machine's runs held as it ends", 1000, lambda rid: lock(engine_db(p)))):
        goes_on(p, side, name, at, then)
    for name, db in (("nothing held", None), ("project.db held", project_db), ("the machine's runs held", engine_db)):
        def cancel(rid):
            if db: beside = threading.Thread(target=lock, args=(db(p),)); beside.start(); time.sleep(0.5)
            o = h.cozy("run", "cancel", rid, cwd=p.dir, timeout=60); say("cancel:", o.code, f"{o.ms:.0f} ms", o.err[-200:].strip())
            if db: beside.join()
        got, end, rid, top = asked(p, f"{side}, canceled, {name}", 300, cancel); status, kept = text(p, rid); say(f"{side}, canceled, {name}: read {len(got)}, kept {len(kept)}, {status}")
        if side == "mine": check(f"{side}, canceled, {name}: every word read is kept", status == "canceled" and kept.startswith(got) and got, (status, len(kept), len(got)))
    if side == "mine":
        def then(rid): lock(project_db(p)); time.sleep(0.5); h.kill(); back(h, p)
        got, end, rid, top = asked(p, "mine, held, then killed half a second after", 300, then); status, kept = text(p, rid); say(f"read {len(got)}, kept {len(kept)}, {status}"); check("held, then killed: what waited was written down", most(kept, got), (len(kept), len(got)))
        def then(rid): threading.Thread(target=lock, args=(project_db(p),)).start(); time.sleep(4); h.kill(); time.sleep(1.5); back(h, p)
        got, end, rid, top = asked(p, "mine, killed while it is held", 300, then); status, kept = text(p, rid); say(f"read {len(got)}, kept {len(kept)}, {status}"); check("killed while it is held: what was written before is kept", kept and got.startswith(kept.rstrip()[:-1]), (len(kept), len(got)))
    logs(h); h.kill(signal.SIGTERM)
for name, sides in LONGEST.items(): say("longest gap, ms:", name, sides)
finish()
