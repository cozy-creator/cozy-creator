"""cl-1631, without the computer going off: closed and opened again, killed and started again, or left running until Linux drops the log from memory. A disk refuses writes to a part of a project's log for a moment (device-mapper's `error` target), then all is well again. What does Cozy say of each edit, and what is there once the computer has started again?"""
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
def ending_of(log):
    """Where a log's last whole save ends, by its salts."""
    try: b = log.read_bytes()
    except OSError as e: return repr(e), log.stat().st_size if log.exists() else None
    page = int.from_bytes(b[8:12], "big"); at = end = 32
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

def drop(): subprocess.run(["sync"]); must(sudo("sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"))
def lost(): return [l for l in must(sudo("dmesg")).splitlines() if re.search(r"I/O error|lost async|lost page", l)]
def look(p, h, tag, saved, unlock):
    u = p.unlock() if unlock else None; there, err = boxes(p); missing = [n for n in saved if n not in (there or [])]; root = p.dir if p.plain else p.view(); sound = "no view"
    try: c = sqlite3.connect(f"file:{root / 'project.db'}?mode=ro", uri=True, timeout=20); sound = c.execute("PRAGMA integrity_check").fetchall()[:4]; c.close()
    except Exception as e: sound = repr(e)
    kept = [f.name for f in (root.glob("*.damaged-*") if root else [])]; w = (p.cozy("status", "--json").json() or {}).get("warnings")
    say(f"{tag}: {'unlock ' + str(u.code) + ', ' if u else ''}opens {there is not None}{' ' + err if there is None else ''}; {len(missing)} of {len(saved)} edits reported as saved are missing {missing[:2]} to {missing[-1:]}; the database is {sound}; kept {kept}; warnings {str(w)[:300]}")
    check(f"{tag}: every edit reported as saved is there", there is not None and not missing, missing[:5])

h = Home("home-mine", os.environ["COZY_MINE"])
for kind in ("plain", "encrypted"):
    for ending in ("closed", "killed", "dropped", "killed and dropped"):
        plain = kind == "plain"; tag = f"{kind}, {ending}"; disk = Disk(f"d{kind}{ending}".replace(" ", "")); h.start(); p = Project(h, f"{kind}-{ending}".replace(" ", "-"), plain); p.plain = plain; root = p.dir if plain else p.view(); log = root / "project.db-wal"
        saved, refused, names = [], [], iter(range(10**6))
        def more(size=700):
            n = f"e{next(names)}"; c, said = edit(p, n, size); (refused if c else saved).append(n); return n, c, said[:200] if c else ""
        page = CHROME.new_page(); page.goto(p.cozy("open", "--json").json()["url"]); time.sleep(2)
        for _ in range(6): more()
        hit, tries = [], []
        for _ in range(12): # until the kernel says that a write was lost: something else may have written the place first
            subprocess.run(["sync"]); end, size = ending_of(log); begin = end // 4096
            if plain: stored, first, last = [log], begin * 4096, size
            else: want = 16 + size // 4096 * 4124 + (size % 4096 + 28 if size % 4096 else 0); stored = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]; first, last = ((16 + begin * 4124) // 4096 + 1) * 4096, want // 4096 * 4096
            bad = places(stored[0], first, last) if len(stored) == 1 else []
            if not bad: tries.append(("no place", end, size, len(stored), first, last)); more(); continue
            before = lost(); disk.set(bad); now = ending_of(log); at_error = [more() for _ in range(2)]; disk.set([]); hit = lost()[len(before):]; tries.append((bad, (end, size), now, ending_of(log), len(hit)))
            if hit: break
        say(f"{tag}: tries (refused sectors; the log's end and size then, once they are refused, and after two edits; errors): {tries}")
        if not check(f"{tag}: the disk refused a write", bool(hit)): cut(h, p); page.close(); disk.end(); continue
        say("  the kernel:", hit[:4])
        for _ in range(10): more()
        say(f"{tag}: while the disk refuses {at_error}; {len(saved)} edits reported as saved, {len(refused)} refused; the log {ending_of(log)}")
        if ending == "closed":
            page.close(); plain or say("  lock:", p.lock().code); o = h.cozy("restart", timeout=90); say("  cozy restart:", o.code); look(p, h, f"{tag} and opened again", saved, not plain)
        elif ending.startswith("killed"):
            h.kill(); page.close(); drop() if "dropped" in ending else None; h.start(); look(p, h, f"{tag} and started again", saved, not plain)
        else:
            drop(); say("  the log as it is read now:", ending_of(log) if plain or log.exists() else "no log")
            look(p, h, f"{tag} from memory, still running", saved, False); later = [more() for _ in range(3)]; say("  three more edits:", later); look(p, h, f"{tag} from memory, after three more edits", saved, False)
            db = root / "project.db"; mark = db.stat().st_mtime_ns, db.stat().st_size; n = 0
            while n < 60 and mark == (db.stat().st_mtime_ns, db.stat().st_size): later = more(9000); n += 1
            time.sleep(1); say(f"  {n} more edits until a checkpoint, the last {later}"); look(p, h, f"{tag} from memory, after a checkpoint", saved, False)
            page.close(); plain or say("  lock:", p.lock().code); o = h.cozy("restart", timeout=90); say("  cozy restart:", o.code); look(p, h, f"{tag} from memory, closed and opened again", saved, not plain)
        subprocess.run(["sync"]); cut(h, p); disk.mount(); h.start(); look(p, h, f"{tag}, then the computer started again", saved, not plain); cut(h, p); disk.end()
finish()
