"""cl-1535: a project with half of a save in its database, opened by this build while the disk is full to different degrees: what it says, that nothing is lost, and that it opens once there is room."""
import os
from pathlib import Path
exec((Path(__file__).with_name("enc_known.py")).read_text().split("\nhalves = []")[0])
WANT = ("51657711741/damaged-enc_later_full2/rc-full-6", "51660886612/damaged-enc_later_full/rc-full-2", "51660886612/damaged-enc_later_full4/rc-full-7"); halves = [t for t in found if any(str(t.with_suffix("")).endswith(w) for w in WANT)]
def leave(n):
    """The disk filled but for about `n` bytes, till `room`."""
    f = os.open(T / "projects/fill", os.O_CREAT | os.O_WRONLY); os.posix_fallocate(f, 0, shutil.disk_usage(T / "projects").free - n - (4 << 20)); os.lseek(f, 0, os.SEEK_END)
    try:
        while shutil.disk_usage(T / "projects").free > n: os.write(f, b"x" * 4096); os.fdatasync(f)
    except OSError as e: say("  ", e)
    os.close(f); say("  free:", shutil.disk_usage(T / "projects").free)
check("the three are there", len(halves) == 3, [str(t) for t in found]); h.kill(signal.SIGTERM); switch(MINE); h.start(); ran(MINE)
def hashes(d): return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest()[:10] for f in sorted(d.rglob("*")) if f.is_file()}
for tgz in halves:
    saved = json.loads(tgz.with_suffix(".saved").read_text()) if tgz.with_suffix(".saved").exists() else None
    for free in (0, 20 << 10, 150 << 10, 400 << 10, 700 << 10, 1200 << 10, 2500 << 10):
        tag = f"{tgz.parent.name}/{tgz.stem}, {free >> 10} KiB free"; p = there(tgz, f"full-{tgz.parent.name}-{tgz.stem}-{free >> 10}"); leave(free)
        o = p.unlock(); names, err = boxes(p); v = p.view(); say(f"{tag}: unlock {o.code} {(o.err or o.out)[-330:] if o.code else ''}\n    opens: {names} {err if names is None else ''}\n    free now: {shutil.disk_usage(T / 'projects').free >> 10} KiB; kept: {left(p)}; told: {p.vault().get('kept')}")
        check(f"{tag}: it opens whole or says why not", names is not None and set(saved or names) <= set(names) or names is None and ("no room for that" in err and "Make room" in err or "No space left" in (o.err or o.out)), (names, err, o.err or o.out)); say("    the view says:", v and shutil.disk_usage(v).free); l = p.lock(); check(f"{tag}: it locks", l.code == 0 and not p.vault().get("view"), (l.code, l.out, l.err))
        room(); o = p.unlock(); names, err = boxes(p); say(f"    with room: unlock {o.code}, {names} {err if names is None else ''}; kept: {left(p)}"); check(f"{tag}: with room again it opens, with every saved edit", names is not None and set(saved or names) <= set(names), (saved, names, err)); l = p.lock(); check(f"{tag}: and locks", l.code == 0, (l.out, l.err)); shutil.rmtree(p.dir, ignore_errors=True)
finish()
