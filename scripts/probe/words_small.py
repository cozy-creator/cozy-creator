"""A project on a small or an in-memory disk: which of the two keeps its runs from starting, and where they wait."""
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

def started(side, name, enc=False):
    p = Project(HOMES[side], name, not enc); p.id = p.info.get("id") or p.info["project"]["id"]
    if not enc: installed(HOMES[side], p)
    return p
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
def project_db(p): return next(Path(p.info.get("view") or p.info["path"]).rglob("project.db"))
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


watchdog(600)
subprocess.run("sudo apt-get -qq install -y gdb >/dev/null 2>&1", shell=True)
h = HOMES["rc"]; h.start(); (T / "projects").mkdir(exist_ok=True)
def disk(name, how):
    at = T / "projects" / name; at.mkdir(); size, kind = how
    if kind == "tmpfs": cmd = f"sudo mount -t tmpfs -o size={size} tmpfs {at}"
    else: cmd = f"truncate -s {size} {T}/{name}.img && mkfs.ext4 -q -m 0 {T}/{name}.img && sudo mount -o loop {T}/{name}.img {at}"
    subprocess.run(f"{cmd} && sudo chown $(id -u) {at}", shell=True, check=True)
for name, how in (("tmpfs3g", ("3G", "tmpfs")), ("ext900m", ("900M", "ext4")), ("ext1300m", ("1300M", "ext4")), ("tmpfs96m", ("96M", "tmpfs"))):
    disk(name, how); (T / name).mkdir(exist_ok=True); p = started("rc", f"{name}/p"); free = shutil.disk_usage(p.dir).free >> 20; t = time.time(); why = []
    q = h.popen("run", TOOL, "prompt=SAY 20 11", "--json", cwd=p.dir); late = threading.Timer(35, q.kill); late.start(); end = None; dumped = None
    def dump():
        o = subprocess.run(["sudo", "gdb", "-p", str(h.pid()), "-batch", "-ex", "set pagination off", "-ex", "thread apply all bt 40"], text=True, capture_output=True, timeout=60).stdout
        (T / f"{name}.bt").write_text(o)
    dumper = threading.Timer(22, dump); dumper.start()
    for l in q.stdout:
        v = json.loads(l); r = v.get("run")
        if v.get("type") == "run.waiting": why.append((round(time.time() - t, 1), v.get("reason")))
        if isinstance(r, dict) and r.get("status") in ("completed", "failed", "canceled"): end = r
    late.cancel(); dumper.cancel(); say(f"{name}: {free} MB free, {time.time() - t:.1f} s:", (end or {}).get("status", "STILL WAITING"), (end or {}).get("reason"), why)
    if not end:
        time.sleep(3); bt = (T / f"{name}.bt").read_text() if (T / f"{name}.bt").exists() else ""
        for block in re.split(r"\n(?=Thread )", bt):
            if re.search(r"engine::|calcifer::|tensorfs::|rusqlite|platform::", block) and not re.search(r"park_timeout.*\n.*idle", block): say(block[:3800])
        say("machine ls:", h.cozy("machine", "ls", "--json").out[-1500:]); o = h.cozy("run", "watch", "--once", "1", cwd=p.dir, timeout=20); say("watch --once:", o)
        subprocess.run(["find", str(p.dir), "-maxdepth", "3"])
        h.kill(); h.start()
finish()
