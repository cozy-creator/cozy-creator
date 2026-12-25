"""Throwaway: which code asks for each flush of one run, and where the time of a run with a large file goes."""
import re
from lib import *
h = Home("home", os.environ["COZY"]); h.start()
d = T / "pkg"; d.mkdir(exist_ok=True); shutil.copy(os.environ["WASM"], d / "module.wasm")
(d/"cozy.toml").write_text('''[package]
name = "journeys/maker"
version = "0.1.0"
summary = "Writes a file"

[[functions]]
name = "run"
accelerator = false
[functions.request]
fields = [{ name = "mb", type = "int", wire = "required" }, { name = "salt", type = "int", default = 0, wire = "optional" }]
[functions.result]
fields = [{ name = "bytes", type = "int" }]
''')
o = h.cozy("package", "build", d, "--json"); shutil.copy(d/"manifest.json", d/"interface.json")
p = Project(h, "one", True)
def pids():
    out = []
    for q in Path("/proc").iterdir():
        if q.name.isdigit():
            try:
                if os.path.realpath(os.readlink(q/"exe")).endswith("/cozy"): out.append(int(q.name))
            except OSError: pass
    return out

n = [0]
def run(mb):
    n[0] += 1; return p.cozy("run", f"{d}/module.wasm/run", f"mb={mb}", f"salt={n[0]}", "--json")
def phases(o):
    r = {}; t0 = None
    for l in o.out.splitlines():
        try: j = json.loads(l)
        except Exception: continue
        if isinstance(j.get("run"), dict): r = j["run"]
    c = r.get("created_at_ms") or 0
    return {"wall": round(o.ms), "status": r.get("status"), **{k[:-6]: r[k] - c for k in ("accepted_at_ms", "started_at_ms", "settled_at_ms") if r.get(k)}, "execution": r.get("execution_ms")}
for mb in (0, 4):
    for _ in range(2): say(f"AUDIT {mb} MB", phases(run(mb)))
log = T / "stacks"
args = ["sudo", "strace", "-f", "-y", "-qq", "-ttt", "-s", "4000", "-e", "trace=fsync,fdatasync,statx,rename,renameat,renameat2", "-o", str(log)] + [x for q in pids() for x in ("-p", str(q))]
s = subprocess.Popen(args, stderr=subprocess.PIPE); time.sleep(4); a = time.time(); o = run(4); say("AUDIT run went", f"{(time.time()-a)*1e3:.0f} ms"); time.sleep(6); subprocess.run(["sudo", "pkill", "-INT", "strace"]); s.wait(60); subprocess.run(["sudo", "chmod", "a+r", str(log)])
say("AUDIT traced", phases(o)); t0 = a; k = 0
short = lambda f: re.sub(r"[0-9a-f]{16,}", "#", f.replace(str(T), ""))
for l in log.read_text(errors="replace").splitlines():
    m = re.match(r"(\d+) +([\d.]+) (\w+)\((.*)", l)
    if not m: continue
    at = f"{(float(m[2]) - t0) * 1e3:7.1f} ms thread {m[1]}"
    if m[3] in ("fsync", "fdatasync"):
        k += 1; f = re.search(r"<([^>]*)>", m[4]); print(f"AUDIT flush {k} {at} {short(f[1]) if f else m[4]}")
    elif "/AUDIT/" in m[4]:
        kind, wal, *names = m[4].split("/AUDIT/")[1].split('"')[0].split("/", 2)
        print(f"AUDIT   wait {at} {kind} {wal}"); 
        for n in (names[0] if names else "").split("/"): print("AUDIT        ", n[:170])
    elif m[3].startswith("rename") and str(T) in m[4]: print(f"AUDIT   rename {at} {short(m[4])[:200]}")
