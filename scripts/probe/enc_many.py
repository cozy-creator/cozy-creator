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
def judge(p, side, kind, i, asked, saved, restart):
    """What is left: does it open, are the saved edits there, is a new one saved, does it run, can each file be read?"""
    r = {}
    if restart: o = p.unlock(); r["unlock"] = o.code == 0; why = "" if o.code == 0 else (o.err or o.out)[-260:].strip()
    else: why = ""
    restart and r["unlock"] and half(p, f"{side} {kind} {i}"); names, err = boxes(p); r["opens"] = names is not None; missing = [n for n in saved if n not in (names or [])]; r["all saved edits are there"] = names is not None and not missing
    c, said = note(p, f"after{i}{int(restart)}{int(time.time() * 100)}"); r["a new edit is saved"] = c == 0; v = p.view(); bad = unreadable(v) if v and v.is_dir() else {"": "no view"}; left = {f: at for f, at in bad.items() if ".damaged-" in f or "/uses/" in f or f.endswith("owner.lock") or "/tmp/" in f or "/staging/" in f or f.startswith(".vault-journal/.") or f.startswith(".vault-machine/objects.sqlite3")}; r["every other file can be read"] = not {f for f in bad if f not in left}
    r["it runs"] = run(p, f"{side} {kind} {i}", 40) == 0; going = None
    for _ in range(20):
        going = [(x.get("number"), x.get("status")) for x in p.runs() if x.get("status") not in ("completed", "failed", "canceled")] if names is not None else ["?"]
        if not going: break
        time.sleep(1)
    r["no run is left going"] = not going; kept = p.vault().get("kept") or []; told = [k[:290] for k in kept if "damaged the end" in k]
    if left or told: say(f"  {side} {kind} {i}{' started again' if restart else ''}: told {told} | left unreadable {left}")
    for k, ok in r.items(): SEEN.setdefault((side, kind, "started again" if restart else "the same Calcifer"), {}).setdefault(k, []).append(ok)
    if not all(r.values()): say(f"  {side} {kind} {i}{' started again' if restart else ''}: {r} | {why} | {err if names is None else ''} | {said if c else ''} | missing {[saved.index(m) for m in missing]} of {len(saved)} | unreadable {bad}")
    return all(r.values())
def copied(p, tag, bad):
    """The project's folder copied by `cp -a`, open and then locked: does the copy work, and does each open on another computer (a home of its own), run, and take edits?"""
    from copy import copy
    if "other" not in HOMES: HOMES["other"] = Home("home-other", h.binary); HOMES["other"].start(); installed(HOMES["other"], Project(HOMES["other"], "plain-other", True))
    other = HOMES["other"]; names, _ = boxes(p)
    for how in ("open", "locked"):
        if how == "locked": p.lock()
        to = T / "copies" / f"{p.dir.name}-{how}"; to.parent.mkdir(exist_ok=True); c = subprocess.run(["cp", "-a", str(p.dir), str(to)], capture_output=True, text=True); lines = c.stderr.strip().splitlines()
        d = subprocess.run(["diff", "-r", str(p.dir), str(to)], capture_output=True, text=True) if how == "locked" else None
        if how == "open":
            clear = [f for f in (to / ".vault-runtime").rglob("project.db")]; say(f"  {tag} copied open: decrypted files in the copy: {len([f for f in (to / '.vault-runtime').rglob('*') if f.is_file()])}, project.db begins with {clear and clear[0].read_bytes()[:15]}"); subprocess.run(["rm", "-rf", str(to / ".vault-runtime")])
        q = copy(p); q.h = other; q.dir = to; u = q.unlock(); there, err = boxes(q); again = run(q, f"{tag} copied {how}", 40) == 0; n, said = note(q, "in-the-copy")
        say(f"  {tag} copied {how}, {len(bad)} files unreadable in it: cp {c.returncode}, {len(lines)} lines: {lines[:3]}; diff {d and d.returncode} {d and (d.stdout + d.stderr)[:200]}; unlock {u.code} {'' if u.code == 0 else (u.err or u.out)[-250:]}; the same edits {there == names}; runs {again}; a new edit {n == 0}")
        for k, ok in {"cp says nothing": c.returncode == 0 and not lines, "the copy unlocks": u.code == 0, "the same edits": there == names, "runs": again, "a new edit": n == 0}.items(): SEEN.setdefault(("copy", how, "elsewhere"), {}).setdefault(k, []).append(ok)
        q.lock()
        if how == "locked": # the same project twice in one home: what does it say?
            two = T / "copies" / f"{p.dir.name}-twice"; subprocess.run(["cp", "-a", str(to), str(two)], check=True); q.dir = two; u = q.unlock(); say(f"  {tag} twice in one home: unlock {u.code}: {(u.out + u.err).strip()[-500:]}; then {q.vault()}; get: {boxes(q)}"); q.lock(); shutil.rmtree(two, ignore_errors=True)
        shutil.rmtree(to, ignore_errors=True)
    p.unlock()
def again(p, side, kind, i):
    """Locked and unlocked once more, so all of its logs are in their databases: is each file readable, and each database sound?"""
    p.lock(); o = p.unlock(); r = {"unlock": o.code == 0}; v = p.view(); bad = unreadable(v) if v and v.is_dir() else {"": "no view"}
    r["every other file can be read"] = not [f for f in bad if not (".damaged-" in f or "/uses/" in f or f.endswith("owner.lock") or "/tmp/" in f or "/staging/" in f or f.startswith(".vault-journal/.") or f.startswith(".vault-inputs/."))]; said = {}
    for name in ("project.db", ".vault-machine/objects.sqlite3"):
        try: c = sqlite3.connect(v / name, timeout=20); said[name] = c.execute("PRAGMA integrity_check").fetchall()[:3]; c.close()
        except Exception as e: said[name] = repr(e)
        r[f"{name.split('/')[-1]} is sound"] = said[name] == [("ok",)]
    for k, ok in r.items(): SEEN.setdefault((side, kind, "locked and unlocked again"), {}).setdefault(k, []).append(ok)
    if os.environ.get("COPY") and bad: copied(p, f"{side} {kind} {i}", bad)
    if not all(r.values()): say(f"  {side} {kind} {i} locked and unlocked again: {r} | {'' if o.code == 0 else (o.err or o.out)[-300:].strip()} | {said} | unreadable {bad}")
def keep(p, tag):
    if len(list(KEEP.iterdir())) < 6: subprocess.run(["tar", "czf", str(KEEP / f"{tag}.tgz"), "--exclude=.vault-runtime", "-C", str(p.dir.parent), p.dir.name], capture_output=True); shutil.copy(p.passfile, KEEP / f"{tag}.pass")
def switch(binary):
    """`binary` from here on: the home records which cozy is its own, and Calcifer is started from that one."""
    f = h.dir / ".cozy/installed"; f.stat(); f.write_text(str(binary))
    h.binary = binary
def ran(want):
    exe = os.readlink(f"/proc/{h.pid()}/exe"); ok = exe == str(want); ok or check(f"Calcifer is {want}", False, exe); return ok
HALF = {}
def raw(f):
    """The file but for the blocks that can't be read, which are zeros."""
    size, out = f.stat().st_size, bytearray(); fd = os.open(f, os.O_RDONLY)
    for at in range(0, size, 4096):
        try: out += os.pread(fd, 4096, at)
        except OSError: out += bytes(min(4096, size - at))
    os.close(fd); return bytes(out)
def half(p, tag):
    """Of each log that is kept because a part of it couldn't be read: what of the save that is cut away is in the database, by pages?"""
    for name in ("project.db", ".vault-machine/objects.sqlite3"):
        for kept in sorted((p.view() / name).parent.glob(Path(name).name + ".damaged-*-wal")):
            b = raw(kept); db = raw(p.view() / name); page = int.from_bytes(b[8:12], "big"); big = b[3] & 1; at, c, seen, cut, commits, end = 32, None, {}, {}, 0, 32
            if not page: say(f"  {tag}: {name}: the log's own beginning can't be read, {len(b)} bytes"); continue
            fmt = (">" if big else "<"); import struct
            c = struct.unpack(">2I", b[24:32])
            while at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24]:
                x, y = c
                for u, v in struct.iter_unpack(fmt + "2I", b[at:at + 8] + b[at + 24:at + 24 + page]): x = (x + u + y) & 0xffffffff; y = (y + v + x) & 0xffffffff
                if (x, y) != struct.unpack(">2I", b[at + 16:at + 24]): break
                c = (x, y); n, whole = struct.unpack(">2I", b[at:at + 8]); cut[n] = b[at + 24:at + 24 + page]; at += 24 + page
                if whole: seen.update(cut); cut = {}; commits += 1; end = at
            there = lambda n: db[(n - 1) * page:n * page]; copied = [n for n, was in cut.items() if there(n) == was and seen.get(n) != was]; mixed = [n for n in copied if n not in seen]
            made = "the log ends there"
            if at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24]:
                n, whole = struct.unpack(">2I", b[at:at + 8]); live = Path(str(p.view() / name) + "-wal"); live = raw(live) if live.exists() else b""; older = [b[k + 24:k + 24 + page] for k in range(32, at, 24 + page) if struct.unpack(">I", b[k:k + 4])[0] == n] + [live[k + 24:k + 24 + page] for k in range(32, len(live) - 23 - page, 24 + page)] + [there(n)]; made = f"the broken frame is page {n}, last of its save: {bool(whole)}, and can't be made whole"
                for old in older:
                    if len(old) < page: continue
                    x, y = c
                    for u, v in struct.iter_unpack(fmt + "2I", b[at:at + 8] + old): x = (x + u + y) & 0xffffffff; y = (y + v + x) & 0xffffffff
                    if (x, y) == struct.unpack(">2I", b[at + 16:at + 24]): made = f"the broken frame is page {n}, last of its save: {bool(whole)}, and is whole again"; break
            zeros = [k for k in range(len(b) // 4096) if not any(b[k * 4096:k * 4096 + 4096])]
            kind = lambda was: {2: "index", 10: "index", 5: "table", 13: "table"}.get(was[0], "other"); say(f"  {tag}: {kept.name}: the cut save's pages, whether a whole save has them too, what they are, and whether the database has them so now:", [(n, n in seen, kind(was), there(n) == was) for n, was in sorted(cut.items())][:12])
            say(f"  {tag}: {name}: {commits} whole saves to {end}, then {len(cut)} pages of one cut away; of those {len(copied)} are in the database, {len(mixed)} with nothing in the log over them: {mixed[:8]}; blocks of zeros {zeros[:3]} of {len(b) // 4096}; {made}"); HALF.setdefault(name, []).append((len(cut), len(copied), len(mixed)))
def change(p, side, kind, i, saved):
    """A new key, then decrypted: both read every file of the project. Is each saved edit still there, and does it run?"""
    r = {}; p.unlock(); s0 = [f.name for f in (p.view() or p.dir).rglob("*.damaged-*")]
    p.passfile.write_text(f"probe-{os.urandom(8).hex()}"); a = p.cozy("vault", "rotate", "--passphrase-file", p.passfile, "--recovery-out", T / f"{p.dir.name}-{time.time_ns()}.again", "--json"); r["a new key"] = a.code == 0; p.unlock(); names, _ = boxes(p); r["then all saved edits are there"] = names is not None and not [n for n in saved if n not in names]
    b = p.cozy("vault", "decrypt", "--json"); r["decrypted"] = b.code == 0; names, _ = boxes(p); r["then the saved edits are there"] = names is not None and not [n for n in saved if n not in names]; r["then it runs"] = run(p, f"{side} {kind} {i} decrypted", 40) == 0
    if s0: say(f"  {side} {kind} {i} changed with these kept: {s0}, after it: {[(f.name, f.stat().st_size) for f in p.dir.rglob('*.damaged-*')]}")
    for k, ok in r.items(): SEEN.setdefault((side, kind, "a new key and decrypted"), {}).setdefault(k, []).append(ok)
    if not all(r.values()): say(f"  {side} {kind} {i} changed: {r} | {a if a.code else ''} | {b if b.code else ''}")
def outside(p):
    """Another SQLite program saves in the project, last: the log then ends within a block."""
    for n in range(6):
        note(p, f"before{n}"); c = sqlite3.connect(p.view() / "project.db", timeout=20); c.execute("PRAGMA wal_autocheckpoint=0"); c.execute("CREATE TABLE IF NOT EXISTS outside(n)"); c.execute("INSERT INTO outside VALUES (1)"); c.commit()
        size = (p.view() / "project.db-wal").stat().st_size; c.close()
        if size % 4096: break
    say(f"  the log after another program's save: {size} bytes, {size % 4096} in its last block")
EARLY = bool(os.environ.get("EARLY")); OUTSIDE = bool(os.environ.get("OUTSIDE")); CHANGE = bool(os.environ.get("CHANGE"))
SEED = os.environ.get("SEED"); LATER = os.environ.get("LATER"); RC = HOMES["rc"].binary # another build opens in the same home what this one's Calcifer left damaged
N3 = int(os.environ.get("REPEATS", 14)); KINDS = os.environ.get("KINDS", "full cut")
for side in os.environ.get("SIDES", "rc mine").split():
    h = HOMES[side]; h.start()
    for i in range(N3 if "full" in KINDS else 0): # the disk fills while edits are saved and a run goes; then room; then a restart
        p = started(side, f"{side}-full-{i}"); OUTSIDE and outside(p); q = h.popen("run", TOOL, f"prompt=SAY {random.choice((60, 200, 500))} 5", "--json", cwd=p.dir); time.sleep(random.uniform(0.1, 1.2)); saved, asked = [], []
        def edits():
            for n in range(12): c, _ = note(p, f"n{i}x{n}", random.choice((50, 600, 3000, 9000))); asked.append(n); c == 0 and saved.append(f"n{i}x{n}")
        t = threading.Thread(target=edits); t.start(); time.sleep(random.uniform(0, 0.15)); f = os.open(T / "projects/fill", os.O_CREAT | os.O_WRONLY); spare = random.choice((0, 1, 2, 5, 11, 40, 200)) * 4096
        for _ in range(50):
            try: os.posix_fallocate(f, 0, os.fstat(f).st_size + shutil.disk_usage(T / "projects").free - spare); break
            except OSError: time.sleep(0.01) # its other writers took some in between
        t.join(); time.sleep(random.uniform(0.2, 3)); os.close(f); (T / "projects/fill").unlink()
        late = threading.Timer(25, q.kill); late.start(); out, err = q.communicate(); late.cancel(); last = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}; ended = (last.get("run") or last).get("status"); SEEN.setdefault((side, "full", "the same Calcifer"), {}).setdefault("the run ends or is refused", []).append(ended in ("completed", "failed", "canceled") or "error" in last); say(f"{side} full {i}: {len(saved)} of {len(asked)} edits saved, the run {ended or out.strip().splitlines()[-1][-200:] if out.strip() else '?'}", (last.get("run") or last).get("reason") or "")
        ok = judge(p, side, "full", i, asked, saved, False); h.kill(signal.SIGTERM); 
        if LATER: subprocess.run(["tar", "czf", str(T / "now.tgz"), "--exclude=.vault-runtime", "-C", str(p.dir.parent), p.dir.name], capture_output=True); shutil.copy(p.passfile, T / "now.pass"); switch(HOMES[LATER].binary)
        elif not ok: keep(p, f"{side}-full-{i}")
        h.start(); LATER and ran(HOMES[LATER].binary); fine = judge(p, side, "full", i, asked, saved, True)
        if LATER and (not fine or any((p.view() or p.dir).rglob("*.damaged-*-*"))): (KEEP / f"{side}-full-{i}.saved").write_text(json.dumps(saved)); shutil.copy(T / "now.tgz", KEEP / f"{side}-full-{i}.tgz"); shutil.copy(T / "now.pass", KEEP / f"{side}-full-{i}.pass")
        again(p, side, "full", i); CHANGE and change(p, side, "full", i, saved); p.lock()
        if LATER: h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
        shutil.rmtree(p.dir, ignore_errors=True)
    h.kill(signal.SIGTERM)
    for i in range(N3 if "cut" in KINDS else 0): # edits are saved and a run goes; the disk's filesystem is cut off; it's mounted again
        h.start(); p = started(side, f"{side}-cut-{i}"); EARLY and p.lock(); subprocess.run(["sync"]); EARLY and p.unlock(); SEED and random.seed(f"{SEED}-{i}"); q = h.popen(*(("run", TOOL, "prompt=SAY 4000 3", "--json") if not EARLY else ("--version",)), cwd=p.dir); saved = []; stop = time.time() + (random.uniform(1, 20) if EARLY else random.uniform(0.5, 7)); n = 0; threading.Timer(max(0, stop - time.time()), cut).start()
        while time.time() < stop + 0.3:
            if EARLY and n: time.sleep(0.1); continue # one edit, and the files of its log and index new
            c, _ = note(p, f"c{i}x{n}", random.choice((50, 600, 3000))); c == 0 and saved.append(f"c{i}x{n}"); n += 1
        h.kill(); q.kill(); q.wait()
        for pid, cmd in processes("securefs", str(p.dir)) + processes("__cozy_vault_supervisor"):
            try: os.kill(pid, signal.SIGKILL)
            except OSError: pass
        time.sleep(0.3)
        for v in p.dir.glob(".vault-runtime/*/view"): subprocess.run(["fusermount3", "-uz", str(v)], capture_output=True)
        for _ in range(20):
            o = sudo("umount", T / "projects")
            if o.returncode == 0: break
            for l in reversed([l.split()[1] for l in open("/proc/mounts") if l.split()[1].startswith(str(T / "projects") + "/")]): sudo("umount", "-l", l)
            sudo("fuser", "-km", T / "projects"); time.sleep(0.3)
        if o.returncode: # another disk for what comes, and this round doesn't count
            say(f"{side} cut {i}: SKIPPED, the disk stays busy:", o.stderr.strip(), sudo("fuser", "-vm", T / "projects").stderr[-600:], "|", [l.strip()[:200] for l in open("/proc/mounts") if "probe" in l], "|", subprocess.run("ps -eo pid,stat,wchan:30,args | grep -v 'ps -eo' | grep -E ' D|cozy|securefs' | cut -c1-200", shell=True, capture_output=True, text=True).stdout[-1500:])
            sudo("umount", "-l", T / "projects"); image = T / f"disk-{i}.ext4"; subprocess.run(f"truncate -s 4G {image} && mkfs.ext4 -q -m 0 {image} && sudo mount -o loop {image} {T / 'projects'} && sudo chown $(id -u) {T / 'projects'}", shell=True, check=True); continue
        m = sudo("mount", "-o", "loop", image, T / "projects"); say(f"{side} cut {i}: {len(saved)} edits saved; unmounted {o.returncode} {o.stderr.strip()}, mounted {m.returncode} {m.stderr.strip()}")
        kept = KEEP / "now.tgz"; subprocess.run(["tar", "czf", str(T / "now.tgz"), "--exclude=.vault-runtime", "-C", str(p.dir.parent), p.dir.name], capture_output=True)
        if LATER: switch(HOMES[LATER].binary)
        h.start(); LATER and ran(HOMES[LATER].binary)
        if not judge(p, side, "cut", i, n, saved, True) and len(list(KEEP.iterdir())) < 12: shutil.copy(T / "now.tgz", KEEP / f"{side}-cut-{i}.tgz"); shutil.copy(p.passfile, KEEP / f"{side}-cut-{i}.pass")
        again(p, side, "cut", i); CHANGE and change(p, side, "cut", i, saved); p.lock(); h.kill(signal.SIGTERM); shutil.rmtree(p.dir, ignore_errors=True)
        if LATER: switch(RC)
    if "index" in KINDS: # a kill leaves the log and its index; one of them is broken, or emptied, as a power loss may leave it
        for i, (name, how) in enumerate([("-shm", "broken"), ("-shm", "emptied"), ("-wal", "emptied")] * N3):
            h.start(); p = started(side, f"{side}-index-{i}"); q = h.popen("run", TOOL, "prompt=SAY 4000 3", "--json", cwd=p.dir); time.sleep(1); saved = [] # the run keeps the project open
            for n in range(5): c, _ = note(p, f"i{i}x{n}", 2000); c == 0 and saved.append(f"i{i}x{n}")
            for file in ("project.db", ".vault-machine/objects.sqlite3"):
                f = p.view() / (file + name)
                if f.is_file(): say(f"  {file + name}: {f.stat().st_size} bytes")
            at = p.view() / ("project.db" + name); found, size = under(p, "project.db" + name); h.kill(); q.kill(); q.wait(); time.sleep(2)
            found = [f for f in found if f.is_file()]
            if len(found) != 1: say(f"{side} index {i}: SKIPPED, {len(found)} files are as long"); continue
            with open(found[0], "r+b") as f:
                if how == "emptied": f.truncate(0)
                else: f.seek(16 + 12); old = f.read(8); f.seek(16 + 12); f.write(bytes(x ^ 255 for x in old))
            if name == "-wal": saved = [] # the edits were only there
            say(f"{side} index {i}: project.db{name} {how}, {found[0].stat().st_size} bytes encrypted"); h.start(); kind = f"project.db{name} {how}"; judge(p, side, kind, i, 0, saved, True); again(p, side, kind, i); p.lock(); h.kill(signal.SIGTERM); shutil.rmtree(p.dir, ignore_errors=True)
    if "half" in KINDS: # the end of a save breaks, and the log is copied until there, as an earlier build does when it closes a project
        for i in range(N3):
            h.start(); p = started(side, f"{side}-half-{i}"); saved = []
            for n in range(3): c, _ = note(p, f"h{i}x{n}", 2000); c == 0 and saved.append(f"h{i}x{n}")
            db = sqlite3.connect(p.view() / "project.db", timeout=20, isolation_level=None); wal = p.view() / "project.db-wal"
            for _ in range(50):
                if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0: break
                time.sleep(0.1)
            q = h.popen("run", TOOL, "prompt=SAY 4000 3", "--json", cwd=p.dir); t = time.time()
            while time.time() < t + 20 and wal.stat().st_size < 4152: time.sleep(0.0005)
            time.sleep(random.choice((0, 0, 0.002, 0.02))); os.kill(h.pid(), signal.SIGSTOP); b = wal.read_bytes(); page = int.from_bytes(b[8:12], "big"); last = 0
            for at in range(32, len(b) - 24 - page + 1, 24 + page):
                if b[at + 8:at + 16] != b[16:24]: break
                if int.from_bytes(b[at + 4:at + 8], "big"): last = at + 24 + page
            want = 16 + len(b) + 28 * -(-len(b) // 4096); found = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]; say(f"{side} half {i}: the last save ends at {last} of {len(b)}")
            if len(found) != 1 or not last: say("  SKIPPED"); os.kill(h.pid(), signal.SIGCONT); q.kill(); q.wait(); db.close(); p.lock(); continue
            with open(found[0], "r+b") as f: f.seek(16 + (last - 1) // 4096 * 4124 + 40); old = f.read(8); f.seek(-8, 1); f.write(bytes(x ^ 255 for x in old)); f.flush(); os.fsync(f.fileno())
            sudo("sh", "-c", "echo 3 > /proc/sys/vm/drop_caches")
            try: say("  copied:", db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
            except sqlite3.Error as e: say("  copied until:", e)
            db.close(); h.kill(); q.kill(); q.wait(); time.sleep(2)
            if LATER: switch(HOMES[LATER].binary)
            h.start(); judge(p, side, "half", i, 0, saved, True); again(p, side, "half", i); CHANGE and change(p, side, "half", i, saved); p.lock(); h.kill(signal.SIGTERM); shutil.rmtree(p.dir, ignore_errors=True)
            if LATER: switch(RC)
for (side, kind, when), r in SEEN.items(): say(f"{side}, {'the disk full' if kind == 'full' else 'cut off' if kind == 'cut' else kind}, {when}:", ", ".join(f"{k} {sum(v)} of {len(v)}" for k, v in r.items()))
for name, all_ in HALF.items(): say(f"{name}: {len(all_)} logs kept; a save was cut away in {sum(c > 0 for c, _, _ in all_)}, a part of it was in the database in {sum(d > 0 for _, d, _ in all_)}, and nothing over it in {sum(m > 0 for _, _, m in all_)}")
for (side, kind, when), r in SEEN.items(): check(f"{side} {kind}, {when}: all of it", all(all(v) for v in r.values()))
finish()
