"""cl-1535: a project with half of a save in its database, opened by this build while the disk is full to different degrees: what it says, that nothing is lost, and that it opens once there is room."""
import os
from pathlib import Path
exec((Path(__file__).with_name("enc_known.py")).read_text().split("\nhalves = []")[0])
NAMES = {"enc_later_full2/rc-full-6", "enc_later_full/rc-full-2", "enc_later_full4/rc-full-7"}; halves = [t for t in found if "more-" in str(t) and f"{t.parent.name[8:]}/{t.stem}" in NAMES and not (t.parent.name[8:] == "enc_later_full" and "51657711741" in str(t))]; check("the three are there", len(halves) == 3, [str(t) for t in found]); h.kill(signal.SIGTERM); switch(MINE); h.start(); ran(MINE)
def hashes(d): return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest()[:10] for f in sorted(d.rglob("*")) if f.is_file()}
for tgz in halves:
    saved = json.loads(tgz.with_suffix(".saved").read_text()) if tgz.with_suffix(".saved").exists() else None
    for free in (0, 20 << 10, 150 << 10, 400 << 10, 700 << 10, 1200 << 10, 2500 << 10):
        tag = f"{tgz.parent.name}/{tgz.stem}, {free >> 10} KiB free"; p = there(tgz, f"full-{tgz.parent.name}-{tgz.stem}-{free >> 10}"); leave(free)
        o = p.unlock(); names, err = boxes(p); say(f"{tag}: unlock {o.code} {(o.err or o.out)[-330:] if o.code else ''}\n    opens: {names} {err if names is None else ''}\n    free now: {shutil.disk_usage(T / 'projects').free >> 10} KiB; kept: {left(p)}; told: {p.vault().get('kept')}")
        check(f"{tag}: it opens whole or says why not", names is not None and set(saved or names) <= set(names) or names is None and ("full" in err or "space" in err or "room" in err or "locked" in err), (names, err)); l = p.lock(); say("    lock:", l.code, (l.err or l.out)[-200:] if l.code else "")
        room(); o = p.unlock(); names, err = boxes(p); say(f"    with room: unlock {o.code}, {names} {err if names is None else ''}; kept: {left(p)}"); check(f"{tag}: with room again it opens, with every saved edit", names is not None and set(saved or names) <= set(names), (saved, names, err)); l = p.lock(); check(f"{tag}: and locks", l.code == 0, (l.out, l.err)); shutil.rmtree(p.dir, ignore_errors=True)
finish()
