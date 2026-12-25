"""cl-1631: the two other ways in which Cozy asks the disk for a file's bytes (`Paced`, `sync_part`), on a disk that refuses some of them: does the last flush say so?"""
import re, sqlite3, struct
from lib import *
from playwright.sync_api import sync_playwright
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
import ctypes, hashlib
C = ctypes.CDLL(None, use_errno=True); C.sync_file_range.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
def ranged(fd, at, n, flags): return "ok" if C.sync_file_range(fd, at, n, flags) == 0 else os.strerror(ctypes.get_errno())
def flushed(fd):
    try: os.fdatasync(fd); return "ok"
    except OSError as e: return e.strerror
WAIT = 7; WRITE = 2; W = 8 << 20
for name in ("one flush at the end", "paced, as a download", "an output's part"):
    disk = Disk("d" + name.split()[0].replace(",", "")); f = P / "file"; bytes_ = os.urandom(4 * W); fd = os.open(f, os.O_RDWR | os.O_CREAT)
    os.posix_fallocate(fd, 0, len(bytes_)); os.fsync(fd); bad = places(f, W + (1 << 20), W + (1 << 20) + 65536); disk.set(bad); asked = []
    for i in range(4):
        os.pwrite(fd, bytes_[i * W:(i + 1) * W], i * W)
        if name.startswith("paced"): # platform::durable::sys::pace_range: it starts this window, and waits for the one before
            asked.append(ranged(fd, i * W, W, WRITE)); i and asked.append(ranged(fd, (i - 1) * W, W, WAIT))
    if name.startswith("an output"): asked.append(ranged(fd, 0, 0, WAIT)) # sync_part: `ordered`, and if that fails sync_data
    end = flushed(fd); disk.set([]); os.close(fd); held = hashlib.sha256(f.read_bytes()).digest() == hashlib.sha256(bytes_).digest()
    drop(); there = f.read_bytes(); wrong = sum(there[a:a + 4096] != bytes_[a:a + 4096] for a in range(0, len(bytes_), 4096))
    say(f"{name}: refused {bad}; what sync_file_range said, which Cozy {'does not look at' if name.startswith('paced') else 'takes as a reason to flush once more'}: {asked}; the last flush: {end}; read back at once it is right: {held}; from the disk: {len(there)} bytes, {wrong} blocks wrong")
    check(f"{name}: a file whose bytes the disk refused isn't taken for whole", end != "ok" or not wrong, wrong); disk.end()
finish()
