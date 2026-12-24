"""cl-1500: the same kills in a real terminal, without --json: what is on the screen, on the RC and on mine."""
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

def most(kept, got):
    """`kept` is what was `got`, but for its last 256 bytes or an eighth of it; the one word under way when it was cut comes on top of the eighth."""
    kept, got = " ".join(kept.split()), " ".join(got.split()); gone = len(got) - len(kept)
    return bool(kept) and (kept.startswith(got) or got.startswith(kept)) and gone <= min(256, len(kept) // 8 + 7)

def started(side, name, enc=False):
    p = Project(HOMES[side], name, not enc); p.id = p.info.get("id") or p.info["project"]["id"]
    if not enc: installed(HOMES[side], p)
    return p
h.kill(signal.SIGTERM)

import re
def seen(raw):
    raw = re.sub(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", "", raw); raw = re.sub(r"\x1b\[[0-9;?]*[A-Za-ln-z]", "", raw); raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    return "\n".join(l.rsplit("\r", 1)[-1] for l in raw.replace("\r\n", "\n").split("\n"))
def terminal(h, p, name, *args):
    log = T / f"{name}.tty"; cmd = " ".join(shlex.quote(str(a)) for a in (h.binary, *args))
    return log, subprocess.Popen(["script", "-qefc", cmd, str(log)], cwd=p.dir, env={**h.env(), "TERM": "xterm-256color", "COLUMNS": "120", "LINES": "40"}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import shlex
for side in ("rc", "mine"):
    h = HOMES[side]; h.start()
    if side == "mine": installed(h, Project(h, "plain-mine", True))
    for enc in (False, True):
        if enc and side == "rc": continue
        p = started(side, f"{side}-{'enc' if enc else 'plain'}", enc)
        for at in ("5%", "50%", "95%") if not enc else ("50%",):
            tag = f"{side}, {'encrypted' if enc else 'plain'}, killed at {at}"; want = {"5%": N * 7 // 20, "50%": N * 7 // 2, "95%": N * 7 * 19 // 20}[at]; had = {r["id"] for r in p.runs()}
            log, q = terminal(h, p, f"{side}{enc}{at[:-1]}", "run", TOOL, f"prompt=SAY {N} {MS}"); t = time.time()
            read = lambda: log.read_text(errors="replace") if log.exists() else ""
            while len("".join(re.findall(r"w\d{5} ", read()))) < want and time.time() - t < 60: time.sleep(0.005)
            h.kill(); h.start(); q.wait(90); screen = seen(read()); words = re.findall(r"w\d{5}", screen)
            run = next(r for r in p.runs() if r["id"] not in had); v = p.cozy("run", "show", run["id"], "--json", "--full").json(); v = v.get("run", v); kept = (v.get("result") or {}).get("text") or ""
            say(f"=== {tag}: exit {q.returncode}, {len(words)} words on the screen, {len(kept) // 7} kept; the screen but for the words:\n" + re.sub(r"(w\d{5} ?){4,}", lambda m: f"<{len(re.findall('w', m[0]))} words {m[0][:6]} to {m[0].split()[-1]}>", screen))
            check(f"{tag}: each word once, in order", words == full.split()[:len(words)] and len(words) * 7 >= want, (len(words), len(set(words))))
            check(f"{tag}: nothing says it started over", "started over" not in screen)
            check(f"{tag}: why it ended stands under it", screen.find("machine_stopped") > screen.rfind("w0") >= 0, screen[-400:])
            log, q = terminal(h, p, f"{side}{enc}{at[:-1]}show", "run", "show", run["id"]); q.wait(60); screen = seen(log.read_text(errors="replace")); say(f"cozy run show:\n" + screen)
            check(f"{tag}: cozy run show has its words above why", 0 <= screen.find("w00000") < screen.find("machine_stopped"), screen[:300])
    h.kill(signal.SIGTERM)
finish()
