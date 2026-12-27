"""cl-1522: files on a project's small disk. A run that makes a picture, one that's given one, one of the project's own package; and does a run that waits use up the room it waits for?"""
from floor_lib import *
import wasmtime
class Small(Vol):
    def __init__(s, at, mb): s.at, s.image = at, T / f"{at.name}-{mb}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{mb}M", str(s.image)], check=True); sudo("mkfs.ext4", "-q", "-m", "0", s.image); sudo("mount", "-o", "loop", s.image, at); sudo("chown", os.getuid(), at)
    def end(s): time.sleep(.5); subprocess.run(["sudo", "umount", "-l", str(s.at)])
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGM4kWIEAANWAV/oF4RSAAAAAElFTkSuQmCC")
def built(h, d, name):
    d.mkdir(parents=True); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm((HERE / "paint.wat").read_text())))
    (d / "cozy.toml").write_text(f'[package]\nname = "journeys/{name}"\nversion = "0.1.0"\nsummary = "Paints"\n\n[[functions]]\nname = "paint"\naccelerator = false\n[functions.request]\nfields = [{{ name = "input", type = "str", wire = "required" }}, {{ name = "file", type = {{ asset = "image" }}, wire = "optional" }}]\n[functions.result]\nfields = [{{ name = "image", type = {{ asset = "image" }} }}]\n')
    o = h.cozy("package", "build", d, "--json"); check(f"{name} builds", o.code == 0, o)
def last(p): return max(p.runs() or [{}], key=lambda r: r.get("number", 0))
import sqlite3, struct
def files(root):
    out = {}
    for f in root.rglob("*"):
        try:
            if f.is_file() and not f.name.startswith("filler"): st = f.stat(); out[str(f.relative_to(root))[-70:]] = (st.st_blocks // 2, round(st.st_mtime, 1))
        except OSError: pass
    return out
def rows(db):
    d = T / f"look-{time.time()}"; d.mkdir(); [shutil.copy(x, d) for x in db.parent.glob(db.name + "*")]; c = sqlite3.connect(d / db.name); out = {}
    for (t,) in c.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchall():
        try: out[t] = set(map(repr, c.execute(f"SELECT * FROM {t}").fetchall()))
        except Exception as e: out[t] = {str(e)}
    try: where = dict(c.execute("SELECT pageno, name FROM dbstat").fetchall())
    except Exception as e: where = {}
    return out, where
def frames(wal):
    b = wal.read_bytes()
    if len(b) < 32: return []
    size = struct.unpack(">I", b[8:12])[0]; salt = b[16:24]; at = 32; out = []
    while at + 24 + size <= len(b) and b[at + 8:at + 16] == salt: page, commit = struct.unpack(">II", b[at:at + 8]); out.append((page, commit)); at += 24 + size
    return out
h = Home("home-mine", os.environ["COZY_MINE"]); h.start(); built(h, T / "mine" / "paint", "paint-mine"); vol = Small(T / "projects", 900); p = Project(h, "who", True); picture = T / "given.png"; picture.write_bytes(PNG + os.urandom(3_000_000))
p.cozy("run", f"{T}/mine/paint/paint", "input=one", "--file", f"file={picture}", "--json"); vol.leave(.009)
q = subprocess.Popen([h.binary, "run", f"{T}/mine/paint/paint", "input=four", "--file", f"file={picture}", "--json"], cwd=p.dir, env=h.env(), stdout=open(T / "out.txt", "w"), stderr=subprocess.STDOUT); time.sleep(20); say("asked:", q.poll(), (T / "out.txt").read_text()[-600:], [(r.get("number"), r.get("status"), r.get("waiting")) for r in p.runs() or []])
dbs = [x for x in vol.at.rglob("*") if x.name in ("objects.sqlite3", "project.db")]; was = files(vol.at); saw = {x: rows(x) for x in dbs}; n = {x: len(frames(x.with_name(x.name + "-wal"))) if x.with_name(x.name + "-wal").exists() else 0 for x in dbs}
for k in range(4):
    time.sleep(12); now = files(vol.at); say(f"round {k}: {vol.free() * 1e6:.0f} KB free; files:", {f: (was.get(f), v) for f, v in now.items() if was.get(f) != v}); was = now
    for x in dbs:
        w = x.with_name(x.name + "-wal"); have = frames(w) if w.exists() else []; new, where = rows(x); old = saw[x][0]
        say(f"  {x.name}: {len(have) - n[x]} new frames:", [("commit" if c else "") + f"{pg}:{where.get(pg)}" for pg, c in have[n[x]:]][:60] if len(have) >= n[x] else "it began anew"); say("  rows:", {t: ([r[:200] for r in new[t] - old.get(t, set())], [r[:200] for r in old.get(t, set()) - new[t]]) for t in new if new[t] != old.get(t)}); saw[x] = (new, where); n[x] = len(have)
new = T / "new.png"; new.write_bytes(PNG + os.urandom(3_000_000)); say("a new picture:", said(p.cozy("run", f"{T}/mine/paint/paint", "input=five", "--file", f"file={new}", "--json", timeout=30))[-500:]); q.terminate(); vol.end(); h.kill(); finish()
