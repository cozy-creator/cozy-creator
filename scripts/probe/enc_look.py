"""cl-1535: the database and log of each damaged project of earlier runs (`damaged_runs`), as they are before any Cozy opens it for work, decrypted into this run's files."""
import os
from pathlib import Path
exec((Path(__file__).with_name("enc_known.py")).read_text().split("\nhalves = []")[0])
switch(MINE); h.start(); ran(MINE)
for n, tgz in enumerate(found):
    p = there(tgz, f"look{n}"); enc = {f.name: f.stat().st_size for f in (p.dir / "project.vault.data").rglob("*") if f.is_file()}
    o = p.unlock(); v = p.view(); say(tgz.stem, "unlock", o.code, (o.err or o.out)[-300:].strip() if o.code else "", {f: (v / f).stat().st_size for f in ("project.db", "project.db-wal") if v and (v / f).exists()}, len(enc))
    for f in ("project.db", "project.db-wal", ".vault-machine/objects.sqlite3", ".vault-machine/objects.sqlite3-wal"):
        if v and (v / f).exists(): (KEEP / f"{tgz.stem}.{Path(f).name}").write_bytes(raw(v / f)); say(f, "unreadable", [at for at in range(0, (v / f).stat().st_size, 4096) if not read_ok(v / f, at)] if "read_ok" in globals() else unreadable(v).get(f))
    p.lock()
finish()
