"""cl-1535: the projects that earlier runs (`damaged_runs`) found damaged by the RC's full disks, opened by this build: each opens, says what is missing, takes edits, runs, takes a new key. And one that can't be put right: it stays shut and as it was, says so, and can be locked."""
import os, tarfile, hashlib
os.environ.update(KINDS="none", SIDES="rc", LATER="mine", CHANGE="1", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
MINE = HOMES["mine"].binary; h = HOMES["rc"]; h.start(); installed(h, Project(h, "plain-known", True)); found = sorted(Path(os.environ["RUNNER_TEMP"], "bin").rglob("damaged-*/*.tgz")); say(len(found), "projects")
def there(tgz, name):
    to = T / "projects" / name; to.mkdir(parents=True)
    with tarfile.open(tgz) as t: t.extractall(to, filter="data")
    p = Project.__new__(Project); p.h = h; p.dir = to / "project"; next(to.iterdir()).rename(p.dir); p.passfile = T / f"{name}.pass"; shutil.copy(tgz.with_suffix(".pass"), p.passfile); return p
def sums(p): v = p.view(); return {f: hashlib.sha256(raw(v / f)).hexdigest()[:12] for f in ("project.db", "project.db-wal", ".vault-machine/objects.sqlite3") if (v / f).exists()}
def left(p): v = p.view(); return sorted(f.name for f in v.rglob("*.damaged-*")) if v else None
halves = []
for n, tgz in enumerate(found):
    tag = f"{tgz.parent.parent.name}/{tgz.parent.name[8:]}/{tgz.stem}"; p = there(tgz, f"known{n}"); o = p.unlock(); names, err = boxes(p); say(f"{tag}: the RC: unlock {o.code}, opens {names is not None} {err if names is None else ''}"); p.lock(); h.kill(signal.SIGTERM)
    switch(MINE); h.start(); ran(MINE); o = p.unlock(); names, err = boxes(p); say(f"  this build: unlock {o.code}, {names and len(names)} boxes {names} {err if names is None else ''}; kept: {left(p)}"); any(".db.damaged-" in f for f in left(p) or []) and halves.append(tgz)
    f = tgz.with_suffix(".saved"); saved = json.loads(f.read_text()) if f.exists() else names or []
    ok = judge(p, "mine", "known", n, 0, saved, True); half(p, tag); again(p, "mine", "known", n); check(f"{tag} opens and works", ok and names is not None, (names, err)); change(p, "mine", "known", n, names or []); p.lock(); shutil.rmtree(p.dir, ignore_errors=True)  # One folder per project: the next part has it again.
    h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
# One of them whose database is broken besides.
import sqlite3
check("some were half saves", len(halves) >= 2, halves)
for tgz in halves:
    p = there(tgz, f"broken-{tgz.parent.name}-{tgz.stem}"); p.unlock(); v = p.view(); h.kill(signal.SIGTERM); say(f"{tgz.stem}, broken besides"); switch(MINE); h.start(); ran(MINE)
    # Unlocked, and nothing opens it before the table `asked` is no table any more.
    a = p.unlock(); v = p.view(); at = left(p); say("  kept as it was unlocked:", at, a.code)
    b = raw(v / "project.db"); (T / "look.db").write_bytes(b); shutil.rmtree(T / "look.db-wal", ignore_errors=True); c = sqlite3.connect(f"file:{T / 'look.db'}?immutable=1", uri=True)
    w = raw(v / "project.db-wal"); there_too = {int.from_bytes(w[i:i + 4], "big") for i in range(32, len(w) - 24, 4120)}
    root = next(r for r, in c.execute("SELECT rootpage FROM sqlite_schema WHERE type = 'table' AND rootpage > 1 ORDER BY rootpage DESC") if r not in there_too); c.close()
    size = int.from_bytes(b[16:18], "big"); f = os.open(v / "project.db", os.O_RDWR); os.pwrite(f, b"\xee" * 64, (root - 1) * size); os.fsync(f); os.close(f); before = sums(p); say("  page", root, before)
    if at: say("  it was opened as it was unlocked, so this shows less"); 
    names, err = boxes(p); say("  opens:", names, err); check("one that can't be put right stays shut, and says why", names is None and "put right" in err, err); say("  kept:", left(p), p.vault().get("kept")); check("its database is as it was", sums(p).get("project.db") == before["project.db"], (before, sums(p)))
    d = p.cozy("vault", "decrypt", "--json"); say("  decrypt:", d.code, (d.err or d.out)[-400:]); check("it isn't decrypted either", d.code != 0); p.unlock(); check("nor changed by that", sums(p).get("project.db") == before["project.db"], (before, sums(p)))
    l = p.lock(); check("it can be locked", l.code == 0 and not p.vault().get("view"), (l, p.vault())); u = p.unlock(); check("and unlocked", u.code == 0, u); names, err = boxes(p); check("and says it again", names is None and "put right" in err, err); check("its database is still as it was", sums(p).get("project.db") == before["project.db"], sums(p)); say("  kept:", left(p)); p.lock(); h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
for name, r in SEEN.items(): say(name, {k: f"{sum(v)} of {len(v)}" for k, v in r.items()})
finish()
