"""cl-1535: what does a read of an encrypted folder's file say of a block that was only partly written, and what of one that the disk under it can't read?"""
import errno, fcntl, mmap
from lib import *
B = 4096; projects = T / "projects"; projects.mkdir(exist_ok=True); image = T / "disk.ext4"
def sh(c, **k): r = subprocess.run(c, shell=True, text=True, capture_output=True, **k); say("$", c[:160], "->", r.returncode, (r.stdout + r.stderr).strip()[-300:]); return r.stdout.strip()
sh(f"truncate -s 2G {image}"); loop = sh(f"sudo losetup -f --show {image}"); sectors = int(sh(f"sudo blockdev --getsz {loop}"))
sh(f"echo '0 {sectors} linear {loop} 0' | sudo dmsetup create probe"); sh(f"sudo mkfs.ext4 -q -m 0 /dev/mapper/probe && sudo mount /dev/mapper/probe {projects} && sudo chown $(id -u) {projects}")
h = Home("home-mine", os.environ["COZY_MINE"]); h.start(); p = Project(h, "errno"); v = p.view(); say("view", v, "kernel", os.uname().release)
f = v / "probe.bin"; what = os.urandom(40 * B)
with open(f, "wb") as o: o.write(what); o.flush(); os.fsync(o.fileno())
want = 16 + 40 * (B + 28); under = [x for x in p.dir.rglob("*") if ".vault-runtime" not in x.parts and x.is_file() and x.stat().st_size == want]; check("its encrypted file is found", len(under) == 1, under); under = under[0]
def drop(): sh("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null")
def said(block, direct):
    fd = os.open(f, os.O_RDONLY)
    try:
        if direct:
            try: os.close(os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT)); say("  opened with O_DIRECT")
            except OSError as e: say("  opening with O_DIRECT:", errno.errorcode[e.errno])
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
        to = mmap.mmap(-1, B)
        try: n = os.preadv(fd, [to], block * B); return "whole" if to[:n] == what[block * B:][:B] else f"{n} other bytes"
        except OSError as e: return errno.errorcode[e.errno]
    finally: os.close(fd)
def ask(tag, block):
    drop(); one = [said(block, False), said(block, False)]; drop(); two = [said(block, True), said(block, True)]; near = [said(block - 1, True), said(block + 1, True)]
    say(f"{tag}: through the cache {one}, past it {two}, the blocks beside it {near}"); return two
check("a whole block", ask("whole", 10) == ["whole"] * 2)
at = 16 + 10 * (B + 28)
with open(under, "r+b") as o: o.seek(at + 2000); o.write(bytes(2124)); o.flush(); os.fsync(o.fileno())
check("one partly written says EPERM past the cache", ask("partly written", 10) == ["EPERM"] * 2)
at = 16 + 30 * (B + 28) + 1000; extents = sh(f"sudo filefrag -v -b4096 {under}"); physical = None
for l in extents.splitlines():
    n = [x.strip().rstrip(".") for x in l.replace("..", ":").split(":")]
    if n[0].isdigit() and int(n[1]) <= at // 4096 <= int(n[2]): physical = int(n[3]) + at // 4096 - int(n[1])
s = physical * 8; table = f"0 {s} linear {loop} 0\n{s} 8 error\n{s + 8} {sectors - s - 8} linear {loop} {s + 8}\n"
def load(t): (T / "table").write_text(t); sh(f"sudo dmsetup suspend probe && sudo dmsetup load probe {T / 'table'} && sudo dmsetup resume probe")
load(table); check("one the disk can't read says EIO past the cache", ask("the disk fails", 30) == ["EIO"] * 2)
load(f"0 {sectors} linear {loop} 0\n"); check("and is whole once the disk reads again", ask("the disk reads again", 30) == ["whole"] * 2)
f.unlink(); h.kill(signal.SIGTERM); finish()
