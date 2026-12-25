"""Throwaway: what a run costs beside the GPU: times of the common commands, flushes and bytes written for one run, and the same with a slow disk."""
import re, statistics
from lib import *
h = Home("home", os.environ["COZY"])
med = lambda v: round(statistics.median(v))
v = [h.cozy("--version").ms for _ in range(7)]; say("AUDIT cozy --version ms", [round(x) for x in v])
o = h.start(); say(f"AUDIT first `cozy open` (starts Calcifer) {o.ms:.0f} ms, exit {o.code}")
say("AUDIT later `cozy open` ms", [round(h.start().ms) for _ in range(5)])
say("AUDIT `cozy machine ls` ms", [round(h.cozy("machine", "ls").ms) for _ in range(6)])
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
o = h.cozy("package", "build", d, "--json"); say("package build", o.code, str(o)[:1500] if o.code else "")
shutil.copy(d/"manifest.json", d/"interface.json")
p = Project(h, "one", True)
salt = [0]
def run(mb):
    salt[0] += 1
    return p.cozy("run", f"{d}/module.wasm/run", f"mb={mb}", f"salt={salt[0]}", "--json")
o = run(0); say(f"AUDIT first run (starts the engine) {o.ms:.0f} ms, exit {o.code}", o if o.code else "")
if o.code: sys.exit("the package doesn't run")
o = run(1); say("first with a file", str(o)[-1500:])
if o.code: sys.exit("the package writes no file")
last = [json.loads(l) for l in o.out.splitlines() if l.startswith("{")] if hasattr(o, "out") else []
for j in last:
    r = j.get("run")
    if isinstance(r, dict) and r.get("settled_at_ms"): say("AUDIT its record", {k: v for k, v in r.items() if k.endswith("_ms")})
for mb in (0, 1, 4, 30, 100): 
    v = [run(mb) for _ in range(6)]; say(f"AUDIT run with a {mb} MB file ms", [round(x.ms) for x in v], "exits", {x.code for x in v})
def pids():
    out = []
    for q in Path("/proc").iterdir():
        if q.name.isdigit():
            try:
                if os.path.realpath(os.readlink(q/"exe")).endswith("/cozy"): out.append(int(q.name))
            except OSError: pass
    return out
def traced(name, args, body):
    log = T / f"{name}.strace"
    cmd = ["sudo", "strace", "-f", "-y", "-qq", "-T", "-ttt", *args, "-o", str(log)] + [x for q in pids() for x in ("-p", str(q))]
    s = subprocess.Popen(cmd, stderr=subprocess.PIPE); time.sleep(3)
    r = body(); time.sleep(1); subprocess.run(["sudo", "pkill", "-INT", "strace"]); s.wait(20); subprocess.run(["sudo", "chmod", "a+r", str(log)])
    return r, log.read_text(errors="replace")
def where(path):
    path = path.replace(str(T), "")
    path = re.sub(r"[0-9a-f]{16,}|run-[\w-]+|\d{3,}", "#", path); return path
def io():
    t = {}
    for q in pids():
        x = dict(l.split(": ") for l in subprocess.run(["sudo", "cat", f"/proc/{q}/io"], capture_output=True, text=True).stdout.splitlines()); t[q] = (int(x["wchar"]), int(x["write_bytes"]))
    return t
time.sleep(5); a = io(); time.sleep(60); b = io(); say("AUDIT a minute without a run: bytes written to files and sockets, bytes to the disk", {q: (b[q][0] - a[q][0], b[q][1] - a[q][1]) for q in b if q in a})
o = run(30); say("AUDIT files over 1 MB after runs with 1, 4, 30 and 100 MB (inode links size path):")
print(subprocess.run(f"find {T} -type f -size +900k -mmin -30 -printf '%i %n %s %p\\n' | sort -k3n | tail -60", shell=True, capture_output=True, text=True).stdout)
for mb in (0, 4, 30, 100):
    r, log = traced(f"writes{mb}", ["-e", "trace=write,pwrite64,writev,pwritev,pwritev2,copy_file_range,sendfile,fsync,fdatasync,sync_file_range,msync,ftruncate"], lambda: run(mb))
    by, fl = {}, {}
    for line in log.splitlines():
        m = re.search(r"(\w+)\((\d+)<([^>]*)>(.*)= (-?\d+)(?: .*)?<([\d.]+)>$", line)
        if not m: continue
        call, _, path, rest, ret, took = m.groups()
        if call in ("fsync", "fdatasync", "msync"): fl.setdefault(where(path), []).append(float(took) * 1e3)
        elif call in ("copy_file_range", "sendfile"):
            out = re.findall(r"<([^>]*)>", rest) if call == "copy_file_range" else [path]
            q = out[0] if out else path; by[where(q)] = by.get(where(q), 0) + max(int(ret), 0)
        elif path.startswith("/") and not path.startswith(("/dev", "/proc")): by[where(path)] = by.get(where(path), 0) + max(int(ret), 0)
    say(f"AUDIT one run with {mb} MB, traced ({r.ms:.0f} ms): {sum(map(len, fl.values()))} flushes, {sum(by.values())/1e6:.2f} MB written to files")
    for k, x in sorted(fl.items(), key=lambda x: -len(x[1])): print(f"     flush x{len(x)} {k}")
    for k, x in sorted(by.items(), key=lambda x: -x[1])[:25]: print(f"     {x/1e6:9.3f} MB {k}")
    if mb in (0, 4):
        t0 = None
        for line in log.splitlines():
            m = re.match(r"(\d+) +([\d.]+) (fsync|fdatasync|msync)\(\d+<([^>]*)>", line)
            if m: t0 = t0 or float(m[2]); print(f"       {(float(m[2]) - t0) * 1e3:7.1f} ms thread {m[1]} {m[3]} {where(m[4])}")
for delay in (0, 200):
    for mb in (0, 4):
        inject = ["-e", "trace=fsync,fdatasync"] + (["-e", f"inject=fsync,fdatasync:delay_exit={delay * 1000}"] if delay else [])
        r, log = traced(f"slow{delay}-{mb}", inject, lambda: [run(mb) for _ in range(5)])
        say(f"AUDIT {delay} ms added to each flush, {mb} MB: ms", [round(x.ms) for x in r], "flushes for all five", len(re.findall(r"f(?:data)?sync\(", log)))
say("AUDIT `cozy run ls` ms", [round(p.cozy("run", "ls").ms) for _ in range(5)])
for f in (h.dir/".cozy").rglob("*.log*"):
    say("AUDIT log", str(f).replace(str(h.dir), ""), f.stat().st_size)
subprocess.run(["du", "-ah", "--max-depth=4", str(h.dir/".cozy")])
h.kill(signal.SIGTERM); time.sleep(3)
say("AUDIT `cozy open` with a stopped Calcifer ms", round(h.start().ms)); o = run(0); say(f"AUDIT first run after that {o.ms:.0f} ms")
say("AUDIT `cozy run` second", round(run(0).ms))
