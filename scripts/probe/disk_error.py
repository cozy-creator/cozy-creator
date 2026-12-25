"""cl-1631: a disk refuses writes to a part of a project's log for a moment (device-mapper's `error` target), then all is well again. What does Cozy say of each edit, and what is there once the computer has started again?"""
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
    for kind, copied in (("plain", False), ("plain", True), ("encrypted", False), ("encrypted", True)):
        tag = f"{side}, {kind}, {'a checkpoint after it' if copied else 'ten edits after it'}"; disk = Disk(f"d{side}{kind}{int(copied)}"); h.start(); p = Project(h, f"{side}-{kind}-{int(copied)}", kind == "plain"); root = p.dir if kind == "plain" else p.view(); log = root / "project.db-wal"; db = root / "project.db"
        saved, refused, names = [], [], iter(range(10**6))
        def more(size=700):
            n = f"e{next(names)}"; c, said = edit(p, n, size); (refused if c else saved).append(n); return n, c, said
        page = CHROME.new_page(); page.goto(p.cozy("open", "--json").json()["url"]); time.sleep(2) # a person has the project open
        for _ in range(6): more()
        if not log.exists(): say("  no log:", sorted(str(f.relative_to(root)) for f in root.rglob("*"))[:40], saved, refused)
        subprocess.run(["sync"]); end, size = ending(log); begin = end // 4096
        if kind == "encrypted": # 16 bytes, then each block with 28 more; the first one fails in its second half
            want = 16 + size // 4096 * 4124 + (size % 4096 + 28 if size % 4096 else 0); stored = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]; first, last = ((16 + begin * 4124) // 4096 + 1) * 4096, want // 4096 * 4096
        else: stored, first, last = [log], begin * 4096, size
        bad = places(stored[0], first, last) if len(stored) == 1 else []; say(f"{tag}: the log has {size} bytes, its last save ends at {end}; stored as {len(stored)} file(s), refused from byte {first} to {last}: {bad}")
        if not bad: check(f"{tag}: the place on the disk is found", False, stored); disk.end(); continue
        disk.set(bad); at_error = [more() for _ in range(2)]; disk.set([]); say(f"  while the disk refuses: {at_error}")
        was, told = len(saved), [w for w in ((p.cozy("status", "--json").json() or {}).get("warnings") or [])]; say("  warnings:", str(told)[:600])
        mark = db.stat().st_mtime_ns; size0 = db.stat().st_size
        for _ in range(400 if copied else 10):
            more(9000 if copied else 700)
            if copied and (db.stat().st_mtime_ns != mark or db.stat().st_size != size0): time.sleep(0.5); break
        page.close(); say(f"  then {len(saved) - was} edits saved, {len(refused)} refused in all; the log {ending(log)}; the database written since: {db.stat().st_mtime_ns != mark}")
        cut(h, p); disk.mount(); h.start(); u = None if kind == "plain" else p.unlock(); there, err = boxes(p); missing = [n for n in saved if n not in (there or [])]
        u and say("  unlock:", u.code, (u.err or u.out)[-300:].strip() if u.code else "")
        root = p.dir if kind == "plain" else p.view(); sound = "no view"
        try: c = sqlite3.connect(root / "project.db", timeout=20); sound = c.execute("PRAGMA integrity_check").fetchall()[:4]; c.close()
        except Exception as e: sound = repr(e)
        kept = [f.name for f in (root.glob("*.damaged-*") if root else [])]; after = edit(p, "after"); w = (p.cozy("status", "--json").json() or {}).get("warnings")
        say(f"{tag}: opens {there is not None} {err if there is None else ''}; of {len(saved)} edits reported as saved {len(missing)} are missing: {missing[:3]} to {missing[-2:]}; the database is {sound}; kept {kept}; a new edit {after}; warnings {str(w)[:500]}")
        check(f"{tag}: every edit reported as saved is there, or the project says that something is wrong", there is None or not missing or bool(kept), missing[:5]); check(f"{tag}: the database is sound", sound == [("ok",)] or there is None, sound)
        cut(h, p); disk.end()
finish()
