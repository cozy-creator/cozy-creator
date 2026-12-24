"""cl-1500: the longest wait between two words while something else has the project's database, or its disk is full: the RC and mine."""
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
  { name = "prompt", type = { prompt = ["image"] }, required = true },
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }] } }, default = [], wire = "optional" },
]
[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }]
''')
o = h.cozy("package", "build", d, "--json"); check("the talking package builds", o.code == 0, o)
shutil.copy(d/"manifest.json", d/"interface.json"); say((d/"interface.json").read_text())
TOOL = "journeys/talk/talk"
N, MS = int(os.environ.get('WORDS', 300)), 11
full = "".join(f"w{i:05} " for i in range(N))


from playwright.sync_api import sync_playwright
def installed(h, p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

(T / "projects").mkdir(exist_ok=True); subprocess.run(["sudo", "mount", "-t", "tmpfs", "-o", f"size=96m,uid={os.getuid()},mode=755", "tmpfs", str(T / "projects")], check=True)
def most(kept, got):
    """`kept` is what was `got`, but for its last 256 bytes or an eighth of it; the one word under way when it was cut comes on top of the eighth."""
    kept, got = " ".join(kept.split()), " ".join(got.split()); gone = len(got) - len(kept)
    return bool(kept) and (kept.startswith(got) or got.startswith(kept)) and gone <= min(256, len(kept) // 8 + 7)

def started(side, name, enc=False):
    p = Project(HOMES[side], name, not enc); p.id = p.info.get("id") or p.info["project"]["id"]
    if not enc: installed(HOMES[side], p)
    return p
h.kill(signal.SIGTERM)

import sqlite3, threading
N2 = 1200; whole = "".join(f"w{i:05} " for i in range(N2)); LONGEST = {}
def database(p): return next(Path(p.info.get("view") or p.info["path"]).rglob("project.db"))
def held(p, what):
    """In the middle of an answer, for 5 s."""
    if what == "nothing": return
    if what == "full":
        fill = T / "projects/fill"
        with open(fill, "wb", buffering=0) as f:
            try:
                while f.write(b"x" * (1 << 20)): pass
            except OSError: pass
            try:
                while f.write(b"x" * 512): pass
            except OSError as e: say("the disk:", e)
        time.sleep(5); fill.unlink(); return
    c = sqlite3.connect(database(p), isolation_level=None, timeout=20); c.execute("BEGIN IMMEDIATE"); t = time.time(); edit = None
    if what == "edit": edit = subprocess.Popen([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); edit.stdin.write(f'note{int(t)}:\n  kind: text\n  {TOOL}:\n    prompt: "x"\n'); edit.stdin.close()
    time.sleep(5); c.execute("ROLLBACK"); c.close(); say(f"held {time.time() - t:.2f} s")
    if edit: say("the edit that waited:", edit.wait(60), edit.stdout.read()[-200:])
P = {}
for side in ("rc", "mine", "mine", "rc"):
    h = HOMES[side]; h.start()
    if side not in P: P[side] = started(side, "held-" + side)
    p = P[side]
    for what in ("nothing", "lock", "edit", "full"):
        q = h.popen("run", TOOL, f"prompt=SAY {N2} {MS}", "--json", cwd=p.dir); got, at, hold, end, spans = "", [], None, None, []
        for l in q.stdout:
            v = json.loads(l); r = v.get("run")
            if isinstance(r, dict) and r.get("status") in ("completed", "failed", "canceled"): end = r
            if str(v.get("type")).endswith("output_text.delta"):
                got += v["delta"]; at.append(time.time())
                if len(at) == 300: hold = threading.Thread(target=held, args=(p, what)); hold.start(); spans.append(at[-1])
        q.wait(); hold.join(); gaps = [b - a for a, b in zip(at, at[1:])]; top = max(gaps) * 1e3; LONGEST.setdefault((what, side), []).append(round(top, 1))
        say(f"{side}, {what}: {len(at)} pieces, longest gap {top:.1f} ms after word {gaps.index(max(gaps)) + 1}, median {sorted(gaps)[len(gaps) // 2] * 1e3:.1f} | {(end or {}).get('status')} {(end or {}).get('reason')} | {q.stderr.read()[-300:]}")
        check(f"{side}, {what}: every word came, once", got == whole, (len(got), got[-40:])); check(f"{side}, {what}: it completed whole", ((end or {}).get("result") or {}).get("text") == whole, end and end.get("status"))
    if side == "mine":
        for what in ("lock", "full"):
            had = {r["id"] for r in p.runs()}; q = h.popen("run", TOOL, f"prompt=SAY {N2} {MS}", "--json", cwd=p.dir); got, n, hold = "", 0, None
            def then(what=what): held(p, what); time.sleep(0.5); h.kill(); h.start()
            for l in q.stdout:
                v = json.loads(l)
                if str(v.get("type")).endswith("output_text.delta"):
                    got += v["delta"]; n += 1
                    if n == 300: hold = threading.Thread(target=then); hold.start()
            q.wait(); hold.join()
            run = next(r for r in p.runs() if r["id"] not in had); v = p.cozy("run", "show", run["id"], "--json", "--full").json(); v = v.get("run", v); kept = (v.get("result") or {}).get("text") or ""
            say(f"{what}, then killed half a second after: read {len(got)}, kept {len(kept)}, {v['status']}"); check(f"{what}, then killed: what waited was written down", most(kept, got), (len(kept), len(got)))
        for f in HOMES[side].dir.rglob("*.log*"):
            for l in open(f, errors="replace"):
                if "can't be written down" in l: say("its log:", l.strip()[:300])
    h.kill(signal.SIGTERM)
say(LONGEST)
finish()
