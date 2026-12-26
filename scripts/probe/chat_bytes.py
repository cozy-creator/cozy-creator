"""cl-1743: how much an answer writes, to which file and which table, as its chat grows and as the project does. A plain project, a fast disk."""
import struct, shutil
from chat_time import *
sh = lambda line: subprocess.run(["bash", "-euo", "pipefail", "-c", line], check=True, text=True, capture_output=True).stdout.strip()
sh("command -v strace sqlite3 > /dev/null || { sudo apt-get update -qq; sudo apt-get install -y -qq strace sqlite3 > /dev/null; }")
def frames(db):
    """The pages of a write-ahead log, in the order written, and its salts."""
    f = Path(f"{db}-wal"); raw = f.read_bytes() if f.exists() else b""
    if len(raw) < 32: return None, []
    size, salt = struct.unpack(">I", raw[8:12])[0], raw[16:24]; out = []
    for at in range(32, len(raw) - size - 23, size + 24):
        page, commit = struct.unpack(">II", raw[at:at + 8])
        if raw[at + 8:at + 16] != salt: break
        out.append((page, commit))
    return salt, out
def tables(db):
    d = T / "copy"; shutil.rmtree(d, ignore_errors=True); d.mkdir(); [shutil.copy(f, d / f.name) for f in (db, Path(f"{db}-wal")) if f.exists()]
    return {int(a): b for a, b in (l.split("|") for l in subprocess.run(["sqlite3", d / db.name, "select pageno, name from dbstat"], text=True, capture_output=True).stdout.splitlines())}
def quiet(files):
    was = None
    for _ in range(40):
        now = [f.stat().st_mtime_ns for f in files if f.exists()]
        if now == was: return
        was = now; time.sleep(0.5)
def weighed(g, what, words):
    db = g.p.dir / "project.db"; logs = [Path(f"{db}-wal")]; quiet(logs); salt, before = frames(db)
    pids = [pid for pid, cmd in processes("cozy") if str(h.binary) in cmd or "/cozy" in cmd.split(" ")[0]]; out = T / "bytes.txt"; out.unlink(missing_ok=True)
    s = subprocess.Popen(["sudo", "strace", "-f", "-y", "-e", "trace=pwrite64,write,fsync,fdatasync", "-e", "signal=none", "-s", "0", "-o", str(out), *[a for pid in pids for a in ("-p", str(pid))]], stderr=subprocess.DEVNULL); time.sleep(1.2)
    g.ask(what, words, 180); quiet(logs); sh("sudo pkill strace; true"); s.wait()
    to, syncs = {}, {}
    for l in out.read_text(errors="replace").splitlines():
        m = re.match(r"\d+\s+(\w+)\(\d+<(/[^>]*)>.*?(?:= (\d+)|<unfinished \.\.\.>)$", l)
        if not m or "/dev/" in m[2] or "/proc/" in m[2]: continue
        name = re.sub(r"\.[0-9a-f]{32}[^/]*|\.write-.*|\.tmp\w+", "*", m[2].replace(str(T), "")).split("/cozy/")[-1][-60:]
        if "sync" in m[1]: syncs[name] = syncs.get(name, 0) + 1
        elif m[3]: to[name] = to.get(name, 0) + int(m[3])
    now, after = frames(db); new = after[len(before):] if now == salt else after; of = tables(db); per = {}
    for page, _ in new: per[of.get(page, "?")] = per.get(of.get(page, "?"), 0) + 1
    print(f"== {what}: project.db {db.stat().st_size >> 10} KB, {len(new)} pages in {sum(1 for _, c in new if c)} commits{'' if now == salt else ' since the log began anew'}, {len(set(p for p, _ in new))} different", flush=True)
    print("   KB written:", {k: v >> 10 for k, v in sorted(to.items(), key=lambda x: -x[1])[:7]}); print("   syncs:", syncs); print("   pages by table:", dict(sorted(per.items(), key=lambda x: -x[1])[:12]), flush=True)
def rows(p):
    q = "select name from sqlite_master where type='table' and name not like 'sqlite_%'"; db = p.dir / "project.db"
    d = T / "copy"
    for n in subprocess.run(["sqlite3", d / "project.db", q], text=True, capture_output=True).stdout.split():
        cols = [l.split("|")[1] for l in subprocess.run(["sqlite3", d / "project.db", f"pragma table_info({n})"], text=True, capture_output=True).stdout.splitlines()]
        size = " + ".join(f"coalesce(length(cast(\"{c}\" as blob)),0)" for c in cols); print("   ", n, subprocess.run(["sqlite3", d / "project.db", f"select count(*), sum({size}), max({size}) from \"{n}\""], text=True, capture_output=True).stdout.strip())
p = project(True); N = 0
with sync_playwright() as pw:
    g = Chat(pw, p); g.ask("warm", "Hello.")
    for upto in (1, 10, 25, 50):
        while N < upto: g.ask(f"filling {N}", ASKS[N % 3]); N += 1
        for _ in range(2): weighed(g, f"after {N} answers", ASKS[N % 3]); N += 1
    rows(p)
    boxes = {f"note_{i}": {"kind": "text", "text": f"Scene {i}. " + "A street in the rain at night, neon signs. " * 4} for i in range(150)}
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps(boxes), text=True, capture_output=True); check("150 boxes more", o.returncode == 0, (o.stdout[-300:], o.stderr[-300:])); time.sleep(3)
    for _ in range(2): weighed(g, f"after {N} answers, 150 boxes more", ASKS[N % 3]); N += 1
    rows(p); g.b.close()
sys.exit(0)
