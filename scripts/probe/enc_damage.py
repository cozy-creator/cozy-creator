"""cl-1535: an encrypted project killed with saves in its log, the log's last save then torn in the encrypted file itself, or on a sector that the disk can't read, or torn in the middle; and the power cut as Cozy puts it right."""
import os, struct
os.environ.update(KINDS="none", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
B, C = 4096, 4124; projects = T / "projects"; h = HOMES["mine"]
def sh(c): r = subprocess.run(c, shell=True, text=True, capture_output=True); r.returncode and say("$", c[:200], "->", r.returncode, (r.stdout + r.stderr).strip()[-400:]); return r.stdout.strip()
sh(f"sudo umount {projects}"); loop = sh(f"sudo losetup -f --show {image}"); sectors = int(sh(f"sudo blockdev --getsz {loop}"))
def load(t, new=False):
    (T / "table").write_text(t)
    sh(f"sudo dmsetup create probe {T / 'table'}" if new else f"sudo dmsetup suspend --noflush probe; sudo dmsetup load probe {T / 'table'}; sudo dmsetup resume probe")
GOOD = f"0 {sectors} linear {loop} 0\n"; load(GOOD, True); sh(f"sudo mount /dev/mapper/probe {projects}; sudo chown $(id -u) {projects}")
def drop(): sh("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null")
def frames(w):
    page, out = int.from_bytes(w[8:12], "big"), []
    for at in range(32, len(w) - 23 - page, 24 + page):
        if w[at + 8:at + 16] != w[16:24]: break
        out.append((int.from_bytes(w[at:at + 4], "big"), int.from_bytes(w[at + 4:at + 8], "big"), at))
    return page, out
def how_often(db, w):
    """If each save in turn were the log's last, and its last block torn: is it whole again, taken out, or does the database look as if it had a part of it?"""
    page, all = frames(w); there = lambda n: db[(n - 1) * page:n * page]; has, saves, one = {}, [], []; said = collections.Counter()
    for f in all:
        one.append(f)
        if f[1]: saves.append(one); one = []
    for s in saves:
        n, _, at = s[-1]; end = at + 24 + page; torn = (end - 1) // B * B; new = lambda at: w[at + 24:at + 24 + page]
        if torn > at + 24 and any(old and len(old) == page and old[torn - at - 24:] == w[torn:end] for old in (has.get(n), there(n))): said["whole again"] += 1
        elif any(has.get(n) != there(n) and there(n) == new(at) for n, _, at in s[:-1]): said["refused: a page is in the database as it is in the save"] += 1
        else: said["taken out"] += 1
        for n, _, at in s: has[n] = new(at)
    return dict(said), len(saves)
def stored(p, size, when):
    want = 16 + size + 28 * -(-size // B); return [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want and f.stat().st_mtime_ns == when]
def left(p): v = p.view(); return sorted(str(f.relative_to(v)) for f in v.rglob("*.damaged-*")) if v else None
def off():
    h.kill()
    for i in range(100):
        if not any(str(p.dir) in l for l in open("/proc/mounts")): return
        # A killed Calcifer leaves its folder mounted, and the next one unmounts it.
        for d in p.dir.glob(".vault-runtime/*/view"): subprocess.run(["fusermount3", "-u" if i < 50 else "-uz", str(d)], capture_output=True)
        time.sleep(0.1)
    say("still mounted", [l for l in open("/proc/mounts") if "probe" in l])
def full(p): o = p.cozy("get", "--json", timeout=60); return [n["name"] for n in (o.json() or {}).get("nodes", [])] if o.code == 0 else None, o.err + o.out
def same(): return all(x.read_bytes() == (T / "saved" / x.relative_to(p.dir)).read_bytes() for x in (f, main))
def back(): off(); load(GOOD); drop(); sh(f"rsync -a --inplace --delete --exclude=.vault-runtime {T / 'saved'}/ {p.dir}/"); drop()
def opened(tag):
    h.start(); o = p.unlock(); names, err = full(p); say(f"{tag}: unlock {o.code} {(o.err or o.out)[-500:].strip() if o.code else ''}, {names and len([n for n in names if n in saved])} of {len(saved)} edits, {err if names is None else ''} kept {left(p)}"); return names, err, o
h.start(); p = started("mine", "damage"); saved = []
# Another program that reads keeps the log from being copied and deleted as Cozy lets go of the project.
reader = subprocess.Popen([sys.executable, "-c", "import sqlite3, sys, time; c = sqlite3.connect(sys.argv[1], isolation_level=None); c.execute('BEGIN'); c.execute('SELECT COUNT(*) FROM sqlite_master').fetchall(); print('reads', flush=True); time.sleep(1e6)", str(p.view() / "project.db")], stdout=subprocess.PIPE, text=True); say("a reader", reader.stdout.readline().strip())
for n in range(40): c, said = note(p, f"n{n}", random.choice((50, 600, 3000, 9000))); c == 0 and saved.append(f"n{n}")
v = p.view(); log = v / "project.db-wal"; about = log.stat(); own = (v / "project.db").stat(); w, db = raw(log), raw(v / "project.db"); page, pages = frames(w); end = max(at + 24 + page for _, last, at in pages if last); block = (end - 1) // B
say(f"{len(saved)} edits; the log {about.st_size} bytes, its last save ends at {end}, in block {block}"); check("how often a torn save would be refused", True); say(how_often(db, w)); h.kill(); reader.kill(); reader.wait(); off(); sh(f"rsync -a --exclude=.vault-runtime {p.dir}/ {T / 'saved'}/")
f = stored(p, about.st_size, about.st_mtime_ns); check("one encrypted file has the log's size and time", len(f) == 1, f); f = f[0]; main = stored(p, own.st_size, own.st_mtime_ns); check("and one the database's", len(main) == 1, main); main = main[0]; at = 16 + block * C
def tear(block, begin=2000):
    with open(f, "r+b") as o: o.seek(16 + block * C + begin); o.write(bytes(C - begin)); o.flush(); os.fsync(o.fileno())
    drop()
back(); names, _, _ = opened("as it was"); check("every edit is there after a kill", names and set(saved) <= set(names))
back(); tear(block); names, err, o = opened("the last save torn"); check("it opens", names is not None, err); check("at most the last edit is missing", names and set(saved[:-1]) <= set(names), names); check("the person is told", any("damaged the end" in str(k) for k in p.vault().get("kept", [])), p.vault())
kept = sorted((p.view() or p.dir).glob("project.db.damaged-*")); check("the database and its log are kept", len(kept) == 2, kept); d = T / "look"; d.mkdir()
for k in kept: shutil.copy(k, d / ("look.db-wal" if k.name.endswith("-wal") else "look.db"))
c = sqlite3.connect(d / "look.db"); check("and open in SQLite", c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]); c.close(); c, said = note(p, "after"); check("a new edit is saved", c == 0, said); l = p.lock(); check("it locks", l.code == 0, l); names, _, _ = opened("unlocked again"); check("with the new edit", names and "after" in names, names)
# As a power cut leaves a log that was growing: it ends in the torn block, in its first page or later.
for rest in (3156, 60):
    back(); os.truncate(f, 16 + block * C + 28 + rest); last = 16 + block * C + 28 + rest
    with open(f, "r+b") as o: o.seek(last - 40); o.write(bytes(40)); o.flush(); os.fsync(o.fileno())
    drop(); names, err, o = opened(f"the log ends in the torn block, after {rest} bytes"); check(f"after {rest} bytes: it opens with all but the last edit at most", names and set(saved[:-1]) <= set(names), err); c, said = note(p, "after"); check(f"after {rest} bytes: a new edit is saved", c == 0, said); l = p.lock(); check("it locks", l.code == 0, l); names, _, _ = opened("unlocked again"); check("with the new edit", names and "after" in names, names)
extents = sh(f"sudo filefrag -v -b4096 {f}")
def on_disk(at):
    for l in extents.splitlines():
        n = [x.strip().rstrip(".") for x in l.replace("..", ":").split(":")]
        if n[0].isdigit() and int(n[1]) <= at // B <= int(n[2]): return (int(n[3]) + at // B - int(n[1])) * 8
for what, byte in (("the end of the last save's block", at + C - 1), ("the begin of it", at + 100)):
    back(); extents = sh(f"sudo filefrag -v -b4096 {f}"); s = on_disk(byte); load(f"0 {s} linear {loop} 0\n{s} 8 error\n{s + 8} {sectors - s - 8} linear {loop} {s + 8}\n"); drop()
    names, err, o = opened(f"the disk can't read {what}"); check(f"the disk can't read {what}: it stays shut", names is None); check("and says which file", "project.db-wal" in err + o.err + o.out, (err, o)); l = p.lock(); check("it locks", l.code == 0, l); off(); load(GOOD); drop(); check("nothing was changed", same()); names, _, _ = opened("the disk reads again"); check("then every edit is there", names and set(saved) <= set(names))
back(); tear(4); drop(); before = f.read_bytes(); names, err, o = opened("torn in the middle"); check("torn in the middle: it stays shut", names is None and ("a later save is there" in err or "more than the last save may be damaged" in err), err); check("its log is as it was", f.read_bytes() == before); l = p.lock(); check("it locks", l.code == 0, l)
# The power goes as soon as the copies are there.
cuts = collections.Counter()
for i in range(int(os.environ.get("REPEATS", 16))):
    back(); tear(block); h.start(); wait = random.uniform(0, 0.012); q = p.h.popen("unlock", "--passphrase-file", p.passfile, "--json", cwd=p.dir); g = h.popen("get", "--json", cwd=p.dir) if i % 2 else None; seen = None; stop = time.time() + 20
    while time.time() < stop and seen is None:
        for d in p.dir.glob(".vault-runtime/*/view"):
            try: seen = seen or next((x for x in os.listdir(d) if ".damaged-" in x), None)
            except OSError: pass
    time.sleep(wait); cut(); q.kill(); q.wait(); g and (g.kill(), g.wait()); off()
    for d in p.dir.glob(".vault-runtime/*/view"): subprocess.run(["fusermount3", "-uz", str(d)], capture_output=True)
    for _ in range(40):
        o = sudo("umount", projects)
        if o.returncode == 0: break
        sudo("fuser", "-km", projects); time.sleep(0.25)
    m = sudo("mount", "/dev/mapper/probe", projects); replaced = not f.exists() or f.read_bytes()[at + 2000:at + C] != bytes(C - 2000) or f.stat().st_size != 16 + about.st_size + 28 * -(-about.st_size // B)
    names, err, o = opened(f"cut {i}, {wait * 1000:.1f} ms after {seen} was seen (unmounted {o.returncode}, mounted {m.returncode}), the log was {'replaced' if replaced else 'as before'}"); cuts["replaced" if replaced else "as before"] += 1; k = left(p) or []
    check(f"cut {i}: it opens with all but the last edit at most", names and set(saved[:-1]) <= set(names), err); check(f"cut {i}: one database and its log are kept", len([x for x in k if x.startswith("project.db.damaged-")]) == 2, k)
say("cuts", dict(cuts)); off(); sh(f"sudo umount {projects}; sudo dmsetup remove probe"); finish()
