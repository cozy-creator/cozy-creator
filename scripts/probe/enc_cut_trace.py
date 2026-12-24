"""An encrypted project whose journal ends in a block that was only partly written: by a disk that fills, or by a power loss (cut short here by hand)."""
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

watchdog(1500)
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
side = "rc"; h = HOMES[side]; h.start()
def begun(name):
    p = started(side, name); run(p, "before"); edit(p, "before")
    q = h.popen("run", TOOL, "prompt=SAY 6000 5", "--json", cwd=p.dir); time.sleep(2); say("  the journal while a run goes:", *[f"{f.name} {f.stat().st_size}" for f in sorted(p.view().glob("project.db*"))]); return p, q
def end(p, q):
    h.kill(signal.SIGTERM); q.kill(); q.wait(); h.start()
# Why `unlock` fails on a journal cut short, and a read right after doesn't: every call on the database's files, of Calcifer and of the provider.
subprocess.run("command -v strace || sudo apt-get install -y -q strace", shell=True, stdout=subprocess.DEVNULL)
for take in range(3):
    p, q = begun(f"torn-power-{take}"); [edit(p, i) for i in range(3)]; found, size = under(p, "project.db-wal"); view = p.view()
    h.kill(); q.kill(); q.wait()
    for pid, cmd in processes("securefs", str(p.dir)) + processes("vault", str(p.dir)):
        try: os.kill(pid, signal.SIGKILL)
        except OSError: pass
    time.sleep(1); subprocess.run(["fusermount3", "-uz", str(view)], capture_output=True)
    if len(found) != 1: check("the journal's encrypted file is found", False, found); continue
    whole_ = found[0].read_bytes(); os.truncate(found[0], len(whole_) - 100); say(f"take {take}: {size} plain bytes, frames end at {32 + (size - 32) // 4120 * 4120}, last block begins at {size // 4096 * 4096}")
    h.start()
    pids = [pid for pid, cmd in processes(str(h.binary))]; say("  traced:", processes(str(h.binary)))
    out = T / f"trace-{take}.txt"; tr = subprocess.Popen(["sudo", "strace", "-f", "-y", "-ttt", "-e", "trace=openat,pread64,read,pwrite64,ftruncate,unlink,unlinkat,rename,fcntl,close", "-e", "signal=none", "-o", str(out), *[a for pid in pids for a in ("-p", str(pid))]], stderr=subprocess.DEVNULL); time.sleep(1.5)
    o = p.unlock(); say("  unlock:", o.code, (o.err or o.out)[-260:].strip()); t1 = time.time(); time.sleep(0.5); say("  the encrypted journal after it:", found[0].exists() and found[0].stat().st_size)
    for n in range(2): a = p.cozy("get", "--json", timeout=40); say(f"  get {n}:", a.code, "" if a.code == 0 else (a.err or a.out)[-260:].strip(), "| the encrypted journal:", found[0].exists() and found[0].stat().st_size)
    subprocess.run(["sudo", "pkill", "-INT", "strace"]); tr.wait(20); subprocess.run(["sudo", "chmod", "a+r", str(out)])
    lines = [l for l in open(out, errors="replace") if "project.db" in l]; say(f"  {len(lines)} calls on its files; unlock ended at {t1:.3f}")
    keep = [l for l in lines if " = -1" in l or "unlink" in l or "openat" in l or "ftruncate" in l or "pwrite" in l]
    last = None
    for l in lines:
        if "project.db-wal" in l and "pread64" in l: last = l
        elif l in keep and last: keep.insert(keep.index(l), "(the read before) " + last); last = None
    for l in keep[:140]: say("   ", re.sub(r"/home/runner/\S*?/view/", "", l.strip())[:230])
    h.kill(signal.SIGTERM); time.sleep(1); subprocess.run(["fusermount3", "-uz", str(view)], capture_output=True)
finish()
