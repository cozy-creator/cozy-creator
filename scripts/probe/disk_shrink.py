"""cl-1631: a disk refuses what a checkpoint wrote to a project's database but didn't flush, as a reader kept it from the log's end (device-mapper's `error` target). What is there after a power loss, once the log began anew?"""
import re, sqlite3, struct
from lib import *
from playwright.sync_api import sync_playwright
CHROME = sync_playwright().start().chromium.launch(channel="chrome")
P = T / "projects"; P.mkdir(exist_ok=True); SIDES = os.environ.get("SIDES", "rc mine").split()
def sudo(*a, **k): return subprocess.run(["sudo", *map(str, a)], capture_output=True, text=True, **k)
def must(o): o.returncode and check("the disk is made", False, f"{o.args} {o.stderr}"); return o.stdout.strip()
class Disk:
    def __init__(s, name):
        s.name, image = name, T / f"{name}.ext4"; subprocess.run(["truncate", "-s", "3G", str(image)], check=True); s.loop = must(sudo("losetup", "-f", "--show", image)); s.size = (3 << 30) // 512
        must(sudo("dmsetup", "create", name, "--table", s.table([]))); must(sudo("mkfs.ext4", "-q", "-m", "0", f"/dev/mapper/{name}")); s.mount(); must(sudo("chown", os.getuid(), P))
    def table(s, bad):
        at, rows = 0, []
        for begin, end in sorted(bad): rows += [f"{at} {begin - at} linear {s.loop} {at}"] * (begin > at) + [f"{begin} {end - begin} error"]; at = end
        return "\n".join(rows + [f"{at} {s.size - at} linear {s.loop} {at}"])
    def set(s, bad): # nothing is written out for it, and the filesystem isn't told
        must(sudo("dmsetup", "load", s.name, "--table", s.table(bad))); must(sudo("dmsetup", "suspend", "--noflush", "--nolockfs", s.name)); must(sudo("dmsetup", "resume", s.name))
    def mount(s): must(sudo("mount", f"/dev/mapper/{s.name}", P))
    def end(s): sudo("umount", "-l", P); sudo("dmsetup", "remove", "--force", s.name); sudo("losetup", "-d", s.loop)
def places(f, begin, end):
    """Where the bytes from `begin` to `end` of a file are on its disk, in sectors, by whole 4 KiB pages."""
    found = []
    for l in must(sudo("filefrag", "-e", "-b512", f)).splitlines():
        m = re.match(r"\s*\d+:\s*(\d+)\.\.\s*(\d+):\s*(\d+)\.\.\s*(\d+):", l)
        if m:
            a, b, c, _ = map(int, m.groups()); lo, hi = max(a, begin // 512), min(b + 1, end // 512)
            if hi > lo: found.append((c + lo - a, c + hi - a))
    return found
def ending(log):
    """Where a log's last whole save ends, by its salts."""
    b = log.read_bytes(); page = int.from_bytes(b[8:12], "big"); at = end = 32
    while at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24] and b[at:at + 4] != b"\0" * 4: at += 24 + page; end = at if b[at - 24 - page + 4:at - 20 - page] != b"\0" * 4 else end
    return end, len(b)
def edit(p, name, size=700):
    o = subprocess.run([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), input=f'{name}:\n  kind: text\n  text: "{name} {"x" * size}"\n', text=True, capture_output=True, timeout=90); return o.returncode, "\n".join(l for l in (o.stdout + o.stderr).splitlines() if "COZY_" not in l)[-260:].strip()
def boxes(p):
    o = p.cozy("get", "--json", timeout=60); return [n["name"] for n in (o.json() or {}).get("nodes", [])] if o.code == 0 else None, (o.err or o.out)[-400:].strip()
def cut(h, p): # the computer goes off without Cozy closing anything, but the disk gets all that is still to be written: no power loss
    h.kill()
    for pid, _ in processes("securefs", str(p.dir)) + processes("__cozy_vault_supervisor"):
        try: os.kill(pid, signal.SIGKILL)
        except OSError: pass
    time.sleep(0.3)
    for v in p.dir.glob(".vault-runtime/*/view"): subprocess.run(["fusermount3", "-uz", str(v)], capture_output=True)
    for _ in range(20):
        o = sudo("umount", P)
        if o.returncode == 0: return
        sudo("fuser", "-km", P); time.sleep(0.3)
    check("the disk is let go", False, o.stderr)

for side in SIDES:
    h = Home(f"home-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"])
    for kind in ("encrypted", "encrypted-calm", "plain-calm"):
        tag = f"{side}, {kind}"; disk = Disk(f"b{side}{kind}"); h.start(); p = Project(h, f"{side}-{kind}", kind.startswith("plain")); root = p.dir if kind.startswith("plain") else p.view(); log = root / "project.db-wal"; db = root / "project.db"
        saved, refused, names = [], [], iter(range(10**6))
        def more(size=9000):
            n = f"e{next(names)}"; c, said = edit(p, n, size); (refused if c else saved).append(n); c and say("  refused:", n, said); return n
        page = CHROME.new_page(); page.goto(p.cozy("open", "--json").json()["url"]); time.sleep(2)
        for _ in range(3): more(700)
        # Room in the database that later saves write to in place: only then is it known where on the disk that will be.
        c = sqlite3.connect(db, timeout=20); c.execute("CREATE TABLE room(x)"); c.executemany("INSERT INTO room VALUES (?)", [(b"x" * 1000000,)] * 12); c.commit(); c.execute("DROP TABLE room"); c.commit(); c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall(); c.close()
        more(700); subprocess.run(["sync"])
        while ending(log)[0] < 3 << 20: more()
        reader = sqlite3.connect(db, timeout=20, isolation_level=None); reader.execute("BEGIN"); reader.execute("SELECT COUNT(*) FROM sqlite_schema").fetchall(); at = len(saved)
        subprocess.run(["sync"]); was = db.read_bytes(); salts = log.read_bytes()[16:24]
        for _ in range(200):
            more()
            if db.read_bytes() != was: time.sleep(1); break
        size = db.stat().st_size; copied = sum(a != b for a, b in zip([was[i:i + 4096] for i in range(0, len(was), 4096)], [db.read_bytes()[i:i + 4096] for i in range(0, len(was), 4096)]))
        want = 16 + size // 4096 * 4124; stored = [db] if kind.startswith("plain") else [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]
        bad = places(stored[0], 0, stored[0].stat().st_size // 4096 * 4096) if len(stored) == 1 else []; say(f"{tag}: {len(saved)} edits; the reader sees {at} of them; {copied} pages of the database (of {size // 4096}) were copied; stored as {len(stored)} file(s), refused {len(bad)} pieces, {sum(b - a for a, b in bad) // 8} blocks")
        if not bad or not copied: check(f"{tag}: the place on the disk is found, and a checkpoint copied something", False, stored); reader.close(); cut(h, p); disk.end(); continue
        sudo("dmesg", "-C"); calm = kind.endswith("calm"); calm or disk.set(bad); subprocess.run(["sync"]); time.sleep(1); calm or disk.set([]); say("  the kernel says:", *sudo("dmesg").stdout.splitlines()[-3:]); reader.execute("COMMIT"); reader.close()
        for n in range(60):
            more(); w = log.read_bytes()[16:24] != salts
            if n % 5 == 0 or w:
                shm = (root / "project.db-shm").read_bytes()[:136]; words = struct.unpack("<34I", shm); say(f"    {n}: log {log.stat().st_size >> 20} MB, pages {words[4]}, copied {words[24]}, marks {words[25:30]}, attempted {words[32]}")
            if w: break
        def fsync(at):
            fd = os.open(at, os.O_RDWR)
            try: os.fsync(fd); return "ok"
            except OSError as e: return repr(e)
            finally: os.close(fd)
        if not w:
            say("  fsync of the database, twice:", fsync(db), fsync(db), "of what stores it:", fsync(stored[0]), fsync(stored[0])); ino = db.stat().st_ino; say("  locks:", [l for l in Path("/proc/locks").read_text().splitlines() if f":{ino} " in l or f":{(root / 'project.db-shm').stat().st_ino} " in l][:12])
            for how in ("PASSIVE", "PASSIVE", "RESTART"):
                try: c = sqlite3.connect(db, timeout=5); say(f"  another program's checkpoint, {how}:", c.execute(f"PRAGMA wal_checkpoint({how})").fetchall()); c.close()
                except Exception as e: say(f"  another program's checkpoint, {how}:", repr(e))
            say("  files with logs:", [(str(f.relative_to(h.dir)), f.stat().st_size) for f in h.dir.rglob("*") if f.is_file() and (f.suffix == ".log" or "log" in f.name)][:20])
        say(f"  the log began anew after {n + 1} more edits: {log.read_bytes()[16:24] != salts}; {ending(log)}"); [more(700) for _ in range(2)]
        logs = [l for f in h.dir.rglob("*") if f.is_file() and f.stat().st_size < 50 << 20 and "log" in f.name for l in f.read_text(errors="replace").splitlines() if "checkpoint" in l.lower() or "refused a part" in l]; say("  Cozy's log:", *[l[-300:] for l in logs[-4:]])
        cut(h, p); page.close(); disk.mount(); h.start(); u = None if kind.startswith("plain") else p.unlock(); there, err = boxes(p); missing = [n for n in saved if n not in (there or [])]
        root = p.dir if kind.startswith("plain") else p.view(); sound = "no view"
        try: c = sqlite3.connect(root / "project.db", timeout=20); sound = c.execute("PRAGMA integrity_check").fetchall()[:3]; c.close()
        except Exception as e: sound = repr(e)
        after = edit(p, "after"); say(f"{tag}: opens {there is not None} {err if there is None else ''}; of {len(saved)} edits reported as saved {len(missing)} are missing: {missing[:3]} to {missing[-2:]}; the database is {sound}; a new edit {after}")
cut(h, p); disk.end()
finish()
