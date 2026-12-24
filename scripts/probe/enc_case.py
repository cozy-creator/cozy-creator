"""cl-1535: the raw databases of the projects that an earlier run (`build_run`) found damaged, as they were before the later build opened them."""
import os, tarfile
from lib import *
h = Home("home", os.environ["COZY_RC"]); h.start(); OUT = T / "damaged"; OUT.mkdir(exist_ok=True)
def raw(f, to):
    """The file but for the blocks that can't be read, which are zeros."""
    size, bad, out = f.stat().st_size, [], bytearray(); fd = os.open(f, os.O_RDONLY)
    for at in range(0, size, 4096):
        try: b = os.pread(fd, 4096, at)
        except OSError: b = bytes(min(4096, size - at)); bad.append(at)
        out += b
    os.close(fd); to.write_bytes(out); return size, bad
for tgz in sorted(Path(os.environ["RUNNER_TEMP"], "bin").rglob("damaged-*/*.tgz")):
    name = f"{tgz.parent.name[8:]}-{tgz.stem}" + (tgz.parent.parent.name[4:] if tgz.parent.parent.name.startswith("more") else ""); to = T / "projects" / name; to.mkdir(parents=True)
    with tarfile.open(tgz) as t: t.extractall(to, filter="data")
    p = Project.__new__(Project); p.h = h; p.dir = next(to.iterdir()); p.passfile = tgz.with_suffix(".pass"); u = p.unlock(); v = p.view(); say(name, "unlock", u.code, (u.err or u.out)[-300:].strip() if u.code else "", v)
    if not v: continue
    for f in ("project.db", "project.db-wal", ".vault-machine/objects.sqlite3", ".vault-machine/objects.sqlite3-wal"):
        if (v / f).exists(): (OUT / name).mkdir(exist_ok=True); say("  ", f, *raw(v / f, OUT / name / Path(f).name))
    p.lock()
finish()
