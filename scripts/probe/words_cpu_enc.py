"""cl-1500: the same in an encrypted project."""
import os; os.environ["KIND"] = "encrypted"
import http.client, os, queue, threading
from lib import *
ENC = os.environ.get("KIND") == "encrypted"
say(next(l for l in open("/proc/cpuinfo") if l.startswith("model name")).strip(), os.cpu_count())
HOMES = {side: Home("home-" + side, os.environ[f"COZY_{side.upper()}"]) for side in ("rc", "mine")}
h = HOMES["rc"]; h.start(); package(h)
d = T / "talk"; d.mkdir(exist_ok=True); shutil.copy(T / "pkg/module.wasm", d / "module.wasm")
(d/"cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Says words"

[[functions]]
name = "talk"
accelerator = false
tool = { label = "Talk" }
[functions.request]
fields = [
  { name = "prompt", type = { prompt = ["image"] }, wire = "required" },
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }] } }, default = [], wire = "optional" },
]
[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }]
''')
o = h.cozy("package", "build", d, "--json"); check("the talking package builds", o.code == 0, o)
shutil.copy(d/"manifest.json", d/"interface.json"); say((d/"interface.json").read_text())
TOOL = "journeys/talk/talk"
N, MS = int(os.environ.get('WORDS', 10000)), 4
full = "".join(f"w{i:05} " for i in range(N))


from playwright.sync_api import sync_playwright
def installed(h, p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) * 1000 / os.sysconf("SC_CLK_TCK")
def threads(pid):
    out = {}
    for t in Path(f"/proc/{pid}/task").iterdir():
        try: name, ms = (t / "comm").read_text().strip(), cpu(f"{pid}/task/{t.name}")
        except OSError: continue
        out[name] = out.get(name, 0) + ms
    return out
h.kill(signal.SIGTERM); P, ALL = {}, {"rc": [], "mine": []}
for turn, side in enumerate(["rc", "mine", "mine", "rc", "rc", "mine", "mine", "rc"]):
    h = HOMES[side]; h.start()
    if side not in P:
        P[side] = p = Project(h, "p-" + side, not ENC)
        if ENC: installed(h, Project(h, "plain-" + side, True))
        else: installed(h, p)
    p = P[side]
    if ENC: say("unlock", p.unlock().code)
    o = h.cozy("run", TOOL, "prompt=SAY 200 1", "--json", cwd=p.dir)
    if o.code: check("a short answer", False, o)
    time.sleep(3); pid = h.pid(); c, t0 = threads(pid), cpu(pid)
    q = h.popen("run", TOOL, f"prompt=SAY {N} {MS}", "--json", cwd=p.dir); n = sum('output_text.delta"' in l for l in q.stdout); code = q.wait(); time.sleep(2)
    d1, used = threads(pid), cpu(pid) - t0; ALL[side].append(used); check(f"{turn} {side}: all of it came", code == 0 and n >= N, (code, n))
    say(f"{turn} {side}: {used:.0f} ms = {used / N * 1000:.0f} us a word |", ", ".join(f"{k} {v - c.get(k, 0):.0f}" for k, v in sorted(d1.items(), key=lambda x: c.get(x[0], 0) - x[1])[:9] if v > c.get(k, 0)))
    h.kill(signal.SIGTERM); time.sleep(2)
say({k: [round(x) for x in v] for k, v in ALL.items()})
finish()
