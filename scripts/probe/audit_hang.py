"""Throwaway: many runs that each write one small file; whichever takes over 5 s is looked at while it hangs."""
import threading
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
looked = [0]
def look(i):
    if looked[0] >= 2: return
    looked[0] += 1
    print(f"---- run {i} hangs; stacks of every cozy process", flush=True)
    for q in pids():
        s = subprocess.run(["sudo", "gdb", "-p", str(q), "-batch", "-ex", "set pagination off", "-ex", "thread apply all bt 25"], capture_output=True, text=True).stdout
        frames = [l[:200] for l in s.splitlines() if l.startswith("Thread") or re.search(r"cozy|calcifer|engine|tensorfs|platform|rusqlite|wasmtime|futex|poll|fsync|read|write", l)]
        print(f"-- pid {q}", *frames[:700], sep="\n", flush=True)
import re
slow = 0
for i in range(600):
    mb = (0, 1, 4, 1)[i % 4]
    t = threading.Timer(6, look, (i,)); t.start()
    o = p.cozy("run", f"{d}/module.wasm/run", f"mb={mb}", f"salt={i + 1}", "--json"); t.cancel()
    if o.ms > 1500 or o.code:
        slow += 1; say(f"AUDIT run {i} with {mb} MB: {o.ms:.0f} ms, exit {o.code}")
        if slow <= 4: print("OUT", o.out[-6000:], "\nERR", o.err[-3000:], flush=True)
say(f"AUDIT {slow} of 600 runs over 1.5 s or failed")
for f in (h.dir/".cozy").rglob("*.log"): print("==", f.name, *f.read_text(errors="replace").splitlines()[-150:], sep="\n")
