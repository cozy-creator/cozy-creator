"""cl-1535: the shipped helper by itself, as root: what does a read of its folder say of a block only partly written, and of one with a sector that the disk can't read? errno_alone.py <helper> [file system…]"""
import errno, fcntl, mmap, os, subprocess, sys, tempfile, time
from pathlib import Path
B, C = 4096, 4124; helper = sys.argv[1]; W = Path(tempfile.mkdtemp(dir=os.environ.get("WORK", "/tmp"))); bad = 0
MKFS = {"ext4": "mkfs.ext4 -q -b 4096", "ext4-1k": "mkfs.ext4 -q -b 1024", "xfs": "mkfs.xfs -q -f", "btrfs": "mkfs.btrfs -q -f", "exfat": "mkfs.exfat", "vfat": "mkfs.vfat -F 32"}
def sh(c, must=True):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    if r.returncode and must: print("$", c, "->", r.returncode, (r.stdout + r.stderr)[-400:], flush=True); raise SystemExit(4)
    return r.stdout.strip()
print("kernel", os.uname().release, flush=True); sh("modprobe -a loop dm_mod fuse xfs btrfs exfat vfat", False)
for kind in sys.argv[2:] or MKFS:
    d = W / kind; (d / "disk").mkdir(parents=True); (d / "view").mkdir(); image = d / "image"; name = "p" + kind.replace("-", "")
    sh(f"truncate -s 600M {image}"); loop = sh(f"losetup -f --show {image}"); sectors = int(sh(f"blockdev --getsz {loop}")); linear = f"0 {sectors} linear {loop} 0\n"
    def load(t): (d / "t").write_text(t); sh(f"dmsetup suspend {name}; dmsetup load {name} {d / 't'} && dmsetup resume {name}")
    (d / "t").write_text(linear); sh(f"dmsetup create {name} {d / 't'}")
    r = subprocess.run(f"{MKFS[kind]} /dev/mapper/{name} && mount /dev/mapper/{name} {d / 'disk'}", shell=True, text=True, capture_output=True)
    if r.returncode: print(kind, "isn't there:", r.stderr.strip()[-200:]); continue
    back = d / "disk/back"; back.mkdir(); pw = b"secret-secret\n"
    r = subprocess.run([helper, "create", "--format", "lite", "--argon2-t", "1", "--argon2-m", "8", "--argon2-p", "1", str(back)], input=pw * 2, capture_output=True)
    if r.returncode: print(kind, "no folder:", r.stderr[-300:]); continue
    m = subprocess.Popen([helper, "mount", str(back), str(d / "view")], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=open(d / "said", "wb")); m.stdin.write(pw); m.stdin.close()
    for _ in range(200):
        if os.path.ismount(d / "view"): break
        time.sleep(0.05)
    else: print(kind, "no view:", (d / "said").read_bytes()[-300:]); continue
    f = d / "view/log"; what = os.urandom(40 * B)
    with open(f, "wb") as o: o.write(what); o.flush(); os.fsync(o.fileno())
    os.sync(); under = [x for x in back.rglob("*") if x.is_file() and x.stat().st_size == 16 + 40 * C][0]; raw = under.read_bytes()
    def drop(): os.sync(); Path("/proc/sys/vm/drop_caches").write_text("3")
    def said(block, direct):
        fd = os.open(f, os.O_RDONLY)
        try:
            to = mmap.mmap(-1, B)
            if direct: fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
            n = os.preadv(fd, [to], block * B); return "whole" if to[:n] == what[block * B:][:B] else f"{n} bytes, {'zeros' if not any(to[:n]) else 'others'}"
        except OSError as e: return errno.errorcode[e.errno]
        finally: os.close(fd)
    def ask(tag, block, want):
        global bad
        drop(); cache = [said(b, False) for b in (block - 1, block, block + 1)]; drop(); past = [said(b, True) for b in (block - 1, block, block + 1)]; again = said(block, True)
        ok = want is None or past[1] == again == want; bad += not ok
        print(f"{'ok  ' if ok else 'BAD '}{kind}: {tag}: block before, it, after: through the cache {cache}, past it {past}, again {again}", flush=True)
    def fail(at):
        """The sector that has the byte `at` of the encrypted file can't be read."""
        at = at // 512 * 512
        with open(image, "rb") as i, mmap.mmap(i.fileno(), 0, prot=mmap.PROT_READ) as disk: s = disk.find(raw[at:at + 512])
        assert s >= 0 and s % 512 == 0, s; s //= 512; load(f"0 {s} linear {loop} 0\n{s} 1 error\n{s + 1} {sectors - s - 1} linear {loop} {s + 1}\n")
    ask("whole", 10, "whole")
    with open(under, "r+b") as o: o.seek(16 + 10 * C + 2000); o.write(bytes(2124)); o.flush(); os.fsync(o.fileno())
    ask("partly written", 10, "EPERM")
    s = 16 + 30 * C; fail(s); ask("the sector of its begin fails", 30, "EIO"); load(linear); ask("and reads again", 30, "whole")
    page = -(-s // B) * B; fail(page + 700); ask("a sector of its second page fails", 30, None); load(linear); ask("and reads again", 30, "whole")
    fail(16 + 40 * C - 520); ask("a sector of the last block's end fails", 39, None); load(linear); ask("and reads again", 39, "whole")
    os.truncate(under, 16 + 39 * C + 3000); ask("the last block is cut short", 39, "EPERM"); print(f"     {kind}: the file is {f.stat().st_size} bytes then ({f.stat().st_size % B} over a block)")
    sh(f"umount {d / 'view'}", False); m.wait(20); sh(f"umount {d / 'disk'}; dmsetup remove {name}; losetup -d {loop}", False)
print("bad:", bad); sys.exit(bad > 0)
