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
def sums(p): v = p.view(); return {f: hashlib.sha256(raw(v / f)).hexdigest()[:12] for f in ("project.db", "project.db-wal") if (v / f).exists()}
def left(p): v = p.view(); return sorted(f.name for f in v.rglob("*.damaged-*")) if v else None
halves = []
for n, tgz in enumerate(found):
    tag = f"{tgz.parent.parent.name}/{tgz.parent.name[8:]}/{tgz.stem}"; p = there(tgz, f"known{n}"); o = p.unlock(); names, err = boxes(p); say(f"{tag}: the RC: unlock {o.code}, opens {names is not None} {err if names is None else ''}"); l = p.lock(); say(f"  the RC: lock {l.code} {(l.err or l.out)[-300:] if l.code else ''}"); h.kill(signal.SIGTERM)
    switch(MINE); h.start(); ran(MINE); o = p.unlock(); names, err = boxes(p); say(f"  this build: unlock {o.code}, {names and len(names)} boxes {names} {err if names is None else ''}; kept: {left(p)}"); any(".db.damaged-" in f for f in left(p) or []) and halves.append(tgz)
    f = tgz.with_suffix(".saved"); saved = json.loads(f.read_text()) if f.exists() else names or []
    ok = judge(p, "mine", "known", n, 0, saved, True); half(p, tag); again(p, "mine", "known", n); check(f"{tag} opens and works", ok and names is not None, (names, err)); change(p, "mine", "known", n, names or []); p.lock(); shutil.rmtree(p.dir, ignore_errors=True)  # One folder per project: the next part has it again.
    h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
# One of them whose database is broken besides.
check("some were half saves", len(halves) >= 2, halves)
for tgz in halves:
    # A project of this computer, known to its Calcifer; then its folder is as the RC left it, and broken while the RC has it unlocked, which can't open it anyway: this build opens it as soon as it unlocks it.
    name = f"broken-{tgz.parent.parent.name}-{tgz.parent.name}-{tgz.stem}"; h.kill(signal.SIGTERM); switch(MINE); h.start(); ran(MINE); p = there(tgz, name); o = p.unlock(); l = p.lock(); say(f"{tgz.parent.name}/{tgz.stem}: known here: unlock {o.code} lock {l.code}")
    h.kill(signal.SIGTERM); switch(RC); shutil.rmtree(T / "projects" / name); h.start(); ran(RC); p = there(tgz, name); o = p.unlock(); v = p.view(); say(f"  broken besides: the RC: unlock {o.code}", sorted(f.name for f in v.glob("project.db*")))
    # Every page of a table that the log has no newer version of. Its schema can't be read by SQLite as it is.
    b, w = raw(v / "project.db"), raw(v / "project.db-wal"); size = int.from_bytes(b[16:18], "big"); there_too = {int.from_bytes(w[i:i + 4], "big") for i in range(32, len(w) - 24, 24 + size)}
    pages = [n for n in range(2, len(b) // size + 1) if n not in there_too and b[(n - 1) * size] in (5, 13)]; f = os.open(v / "project.db", os.O_RDWR); [os.pwrite(f, b"\xee" * 64, (n - 1) * size) for n in pages]; os.fsync(f); os.close(f); before = sums(p); say("  pages", pages, before)
    h.kill(signal.SIGTERM); switch(MINE); h.start(); ran(MINE); o = p.unlock(); say("  this build: unlock", o.code, (o.err or "")[-300:], "kept:", left(p))
    names, err = boxes(p); say("  opens:", names, err); check("one that can't be put right stays shut, and says why", names is None and "It is as it was" in err, err); say("  kept:", left(p), p.vault().get("kept")); check("its database is as it was", sums(p).get("project.db") == before["project.db"], (before, sums(p)))
    d = p.cozy("vault", "decrypt", "--json"); say("  decrypt:", d.code, (d.err or d.out)[-400:]); check("it isn't decrypted either", d.code != 0); p.unlock(); check("nor changed by that", sums(p).get("project.db") == before["project.db"], (before, sums(p)))
    l = p.lock(); check("it can be locked", l.code == 0 and not p.vault().get("view"), (l.code, l.out, l.err, p.vault())); u = p.unlock(); say("  unlock:", u.code, (u.err or u.out)[-400:]); check("unlocking it says it again", u.code == 7 and "put right" in u.out + u.err, (u.out, u.err)); check("its database is still as it was", sums(p).get("project.db") == before["project.db"], sums(p)); say("  kept:", left(p)); l = p.lock(); check("and it can be locked again", l.code == 0 and not p.vault().get("view"), (l.code, l.out, l.err)); h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
for name, r in SEEN.items(): say(name, {k: f"{sum(v)} of {len(v)}" for k, v in r.items()})
finish()
