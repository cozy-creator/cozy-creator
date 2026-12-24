"""cl-1500: what writing each word down costs: Calcifer's CPU, the project's database and its log, for answers of 10,000 words."""
import http.client, os, queue, threading
from lib import *
h = Home("home", os.environ["COZY_MINE" if os.environ.get("SIDE", "mine") == "mine" else "COZY_RC"])
say(h.cozy("--version").out.strip()); h.start(); package(h)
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
N, MS = int(os.environ.get('WORDS', 10000)), 11
full = "".join(f"w{i:05} " for i in range(N))


from playwright.sync_api import sync_playwright
def installed(p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) * 1000 / os.sysconf("SC_CLK_TCK")
def wrote(pid): return int(next(l for l in open(f"/proc/{pid}/io") if l.startswith("write_bytes")).split()[1])
for plain in (True, False):
    kind = "plain" if plain else "encrypted"
    p = Project(h, kind, plain); p.id = p.info.get("id") or p.info["project"]["id"]
    if plain: installed(p)
    home = Path(p.info.get("view") or p.info["path"]); dbs = [f for f in home.rglob("*.db") if "project" in f.name] or list(home.rglob("project.db"))
    say(kind, "databases", dbs); db = dbs[0]; wal = Path(str(db) + "-wal")
    size = lambda f: f.stat().st_size if f.exists() else 0
    pid = h.pid()
    for turn in range(3):
        n = N if turn < 2 else 300
        top, rows, c0, w0, db0, t0 = 0, 0, cpu(pid), wrote(pid), size(db), time.time()
        q = h.popen("run", TOOL, f"prompt=SAY {n} {MS}", "--json", cwd=p.dir); got, at, last = "", [], 0
        for l in q.stdout:
            v = json.loads(l)
            if str(v.get("type")).endswith("output_text.delta"): got += v["delta"]; at.append(time.time())
            if time.time() - last > 0.25: top, rows, last = max(top, size(wal)), max(rows, size(db)), time.time()
        code = q.wait(); took = time.time() - t0; gaps = sorted(b - a for a, b in zip(at, at[1:])); time.sleep(2)
        check(f"{kind} {turn + 1}: all of it came", code == 0 and got == "".join(f"w{i:05} " for i in range(n)), (code, len(got)))
        say(f"{kind} {turn + 1}: {n} words in {took:.1f} s, in {len(at)} pieces | Calcifer's CPU {cpu(pid) - c0:.0f} ms = {(cpu(pid) - c0) / n * 1000:.0f} us a word, disk writes {(wrote(pid) - w0) / 1e6:.1f} MB | between pieces ms: median {gaps[len(gaps) // 2] * 1e3:.1f}, p99 {gaps[int(len(gaps) * .99)] * 1e3:.1f}, worst {gaps[-1] * 1e3:.0f} | log at most {top / 1e6:.2f} MB, after {size(wal) / 1e6:.2f} | database {db0 / 1e6:.2f} before, {rows / 1e6:.2f} at most, {size(db) / 1e6:.2f} after")
    logs = []
    for i in range(40):
        o = h.cozy("run", TOOL, "prompt=SAY 20 1", "--json", cwd=p.dir); logs.append(round(size(wal) / 1e6, 2))
        if o.code: check(f"{kind}: a short answer", False, o); break
    say(f"{kind}: the log's MB over 40 short answers:", logs)
h.kill(signal.SIGTERM)
import sqlite3
for kind in ("plain",):
    for db in (T / "projects" / kind).rglob("project.db"):
        c = sqlite3.connect(db); tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        if "run_words" in tables: check(f"{kind}: no words are left in the database", c.execute("SELECT COUNT(*) FROM run_words").fetchone()[0] == 0)
        say(db, "free pages", c.execute("PRAGMA freelist_count").fetchone(), "of", c.execute("PRAGMA page_count").fetchone())
finish()
