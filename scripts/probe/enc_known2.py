"""cl-1535: the projects that earlier runs (`damaged_runs`) found damaged by full disks, opened by this build: each opens with every saved edit, works, and says what may be missing; or it stays shut and as it was, says why, and can be locked."""
import os
from pathlib import Path
exec((Path(__file__).with_name("enc_known.py")).read_text().split("\nhalves = []")[0])
SAID = collections.Counter()
for n, tgz in enumerate(found):
    tag = f"{tgz.parent.parent.name}/{tgz.parent.name[8:]}/{tgz.stem}"; p = there(tgz, f"known{n}"); o = p.unlock(); names, err = boxes(p); rc = names is not None; say(f"{tag}: the RC: unlock {o.code}, opens {rc} {'' if rc else err}"); p.lock(); h.kill(signal.SIGTERM)
    switch(MINE); h.start(); ran(MINE); o = p.unlock(); v = p.view(); names, err = boxes(p); why = p.cozy("get", "--json", timeout=60); f = tgz.with_suffix(".saved"); saved = json.loads(f.read_text()) if f.exists() else names or []
    say(f"  this build: unlock {o.code}, {names and len(names)} boxes, {(why.err + why.out)[-700:].strip() if names is None else ''}; kept: {left(p)}; told: {p.vault().get('kept')}")
    if names is not None:
        half(p, tag); ok = judge(p, "mine", "known", n, 0, saved, False); again(p, "mine", "known", n); check(f"{tag} opens with every saved edit and works", ok and set(saved) <= set(names), (saved, names)); change(p, "mine", "known", n, names); SAID["opens, as with the RC" if rc else "opens, and not with the RC"] += 1
    else:
        said = why.err + why.out; before = sums(p); p.lock(); p.unlock(); boxes(p); check(f"{tag} stays shut, says why and that nothing was changed", "Nothing was changed" in said and "project.db" in said, said); check(f"{tag} is as it was", sums(p) == before and not [k for k in left(p) if k.startswith("project.db.")], (before, sums(p), left(p))); l = p.lock(); check(f"{tag} locks", l.code == 0 and not p.vault().get("view"), (l.code, l.err)); check(f"{tag} doesn't open with the RC either", not rc)
        SAID["stays shut: " + (said.split("put right, as ")[1].split(". Nothing")[0] if "put right, as " in said else "damaged, as SQLite says" if "it's damaged" in said else said[-300:])] += 1
    p.lock(); shutil.rmtree(p.dir, ignore_errors=True); h.kill(signal.SIGTERM); switch(RC); h.start(); ran(RC)
say(dict(SAID))
for name, r in SEEN.items(): say(name, {k: f"{sum(v)} of {len(v)}" for k, v in r.items()})
finish()
