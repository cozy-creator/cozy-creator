"""cl-1500, an encrypted project: a second attempt that goes on past the first, and what is left of a run's words once it ends."""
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


def rows(db, what="SELECT count(*) FROM run_words"):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=20); n = c.execute(what).fetchone()[0]; c.close(); return n
def sealed(p):
    d = p.view() / ".vault-journal"; return [json.loads(f.read_bytes()) for f in d.iterdir()] if d.is_dir() else []
def ask(p, tag, prompt, then=None, at=0):
    """An answer asked for on whatever machine takes it, and all its reader is told: each attempt's words, the thoughts, the end."""
    q = p.h.popen("run", TOOL, f"prompt={prompt}", "--json", cwd=p.dir); late = threading.Timer(90, q.kill); late.start(); heard, thought, rid, end, beside = {}, "", None, None, None
    for l in q.stdout:
        v = json.loads(l); r = v.get("run"); k = str(v.get("type"))
        if isinstance(r, dict): rid = rid or r["id"]; end = r if r.get("status") in ("completed", "failed", "canceled") else end
        if k.endswith("output_text.delta"):
            n = v.get("attempt"); heard[n] = heard.get(n, "") + v["delta"]
            if then and not beside and len("".join(heard.values())) >= at: beside = threading.Thread(target=then, args=(rid,)); beside.start()
        elif k.endswith("reasoning_text.delta"): thought += v["delta"]
    q.wait(); late.cancel(); beside and beside.join(); shown = p.cozy("run", "show", rid, "--json", "--full").json() or {}; shown = shown.get("run", shown)
    say(f"{tag}: read {({n: len(t) for n, t in heard.items()})} by attempt, {len(thought)} thought |", shown.get("status"), shown.get("reason"), "attempt", shown.get("attempt"), "retry", shown.get("retry")); return heard, thought, rid, shown
watchdog(900); MINE = {}
for side in ("mine", "rc"): # rc is here the head before: sealed pieces
    h = HOMES[side]; h.start(); p = started(side, "again-" + side); state = h.dir / ".cozy"; own = [f for f in state.rglob("*") if f.is_file() and f.read_bytes()[:15] == b"SQLite format 3" and "machine/var" not in str(f)]; say("Calcifer's own databases:", *own)
    ask(p, "a first one", "SAY 20 5"); before = len(sealed(p)); during = {}
    def look(rid):
        during["rows"] = rows(p.view() / "project.db"); c = sqlite3.connect(f"file:{p.view() / 'project.db'}?mode=ro", uri=True); during["as they are"] = c.execute("SELECT count(*) FROM run_words WHERE text LIKE '%w00001%' OR text LIKE '%zq00001%'").fetchone()[0]; c.close()
        during["own"] = sum(rows(f) for f in own if rows(f, "SELECT count(*) FROM sqlite_master WHERE name = 'run_words'")); during["own files with its words"] = leaks(state, "w00001 w00002", "zq00001 zq00002")[0]
    heard, thought, rid, shown = ask(p, f"{side}: an answer of 8,400 characters", "SAY 1200 5 THINK 100", look, 6000); after = len(sealed(p)); left = [r["context"] for r in sealed(p) if "words" in r["context"]]
    say(f"{side}: while it goes: {during}; files in .vault-journal: {before} before, {after} after, {len(left)} of them its words; thought {len(thought)}")
    check(f"{side}: its words are in its project's journal while it goes", during.get("rows"), during); check(f"{side}: and in nothing of Calcifer's own", during.get("own") == 0 and not during.get("own files with its words"), during)
    check(f"{side}: no file of its words is left", not left, len(left)); check(f"{side}: no row of its words is left", rows(p.view() / "project.db") == 0)
    texts = [base64.b64decode(r["data"]).decode(errors="replace") for r in sealed(p)]; check(f"{side}: what it thought is in none of the project's sealed records", not any("zq000" in t for t in texts), sum("zq000" in t for t in texts))
    # The first attempt fails as its machine's GPU does; the second says the same and goes on, and is canceled past where the first stopped.
    for name, fault, at in (("just past where the first stopped", 300, 300 * 7 * 2 + 40 * 7), ("far past it", 301, 301 * 7 + 900 * 7), ("before the first stopped", 302, None)):
        def cancel(rid): say("cancel:", h.cozy("run", "cancel", rid, cwd=p.dir).code)
        def lose(rid): # canceled as its second attempt begins, before it says anything new
            t = time.time()
            while time.time() - t < 30:
                v = p.cozy("run", "show", rid, "--json").json() or {}
                if v.get("run", v).get("retry"): break
                time.sleep(0.02)
            cancel(rid)
        at = {300: 300 * 7 + 40 * 7, 301: 301 * 7 + 600 * 7}.get(fault); fault += 10 * (side == "rc") # each fails once on this computer
        heard, _, rid, shown = ask(p, f"{side}: a second attempt, canceled {name}", f"SAY 1200 5 FAULT {fault}", cancel if at else lose, at or 1); got = "".join(heard.values()); kept = (shown.get("result") or {}).get("text") or ""
        say(f"{side}, {name}: read {len(got)}, kept {len(kept)}"); check(f"{side}, a second attempt, canceled {name}: it was one", (shown.get("attempt") or 0) == 2 or shown.get("retry"), shown.get("attempt"))
        check(f"{side}, a second attempt, canceled {name}: every word read is kept", shown.get("status") == "canceled" and got and kept.startswith(got) and whole.startswith(kept), (shown.get("status"), len(got), len(kept)))
    check(f"{side}: no row is left after them", rows(p.view() / "project.db") == 0); left = [r["context"] for r in sealed(p) if "words" in r["context"]]; check(f"{side}: nor any file", not left, len(left))
    texts = p.view(); raw = {f.name: f.read_bytes().count(b"zq000") for f in texts.glob("project.db*")}; say(f"{side}: bytes of its thoughts still inside the encrypted database's files, open: {raw}")
    p.lock(); h.kill(signal.SIGTERM); time.sleep(1); raw = {f.name: f.read_bytes().count(b"zq000") for f in texts.glob("project.db*")} if texts.is_dir() else "locked"; say(f"{side}: locked, and Calcifer stopped: {raw}")
    hit, seen = leaks(T / "projects" / f"again-{side}", "w00001 w00002", "zq00001 zq00002"); check(f"{side}: nothing of it can be read in the project's folder itself", not hit and seen, (hit, seen))
finish()
