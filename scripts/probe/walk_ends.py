"""cl-1833: Cozy is ended at any moment of a project's walk, politely or all at once. Is every render made once in the end, or does its box say why not?"""
import math, struct, zlib, wasmtime
from floor_page import *
W, H = 480, 270
def png():
    rows = b""
    for y in range(H):
        rows += b"\0"
        for x in range(W):
            sea = y > H * .62; sun = (x - 330) ** 2 + (y - 120) ** 2 < 900; hull = 150 < y < 178 and abs(x - 170) < 62 - (y - 150); sail = 60 < y < 146 and 0 < x - 172 < (y - 60) * .6
            rows += bytes((94, 58, 40) if hull else (246, 240, 226) if sail else (255, 214, 140) if sun else (34, 74 + (H - y) // 3, 110) if sea else (240 - y // 3, 150 + y // 3, 130 + y // 4))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
PNG = png(); assert len(PNG) < 60000, len(PNG); say("picture:", len(PNG), "bytes")
wat = (HERE / "paint.wat").read_text(); i = wat.index("(data (i32.const 65536)"); wat = wat[:i] + '(data (i32.const 65536) "' + "".join(f"\\{b:02x}" for b in PNG) + '")\n' + wat[wat.index("\n", i) + 1:]
more = len(f"{W}{H}") - 2
for a, b in ((r'\"width\":1,\"height\":1', rf'\"width\":{W},\"height\":{H}'), ("(i32.const 65605)", f"(i32.const {65536 + len(PNG)})"), ("(i32.const 69)", f"(i32.const {len(PNG)})"), ("(i32.const 1200) (i32.const 84)", f"(i32.const 1200) (i32.const {84 + more})"), ("(i32.const 2132)", f"(i32.const {2132 + more})"), ("(i32.const 87)", f"(i32.const {87 + more})")):
    assert a in wat, a; wat = wat.replace(a, b)
d = T / "talk"; d.mkdir(); (d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm(wat))); TOOL = "journeys/talk/paint"
(d / "cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Paints"

[[functions]]
name = "paint"
accelerator = false
tool = { label = "Paint" }
[functions.request]
fields = [{ name = "prompt", type = { prompt = ["image"] }, wire = "required" }]
[functions.result]
fields = [{ name = "image", type = { asset = "image" } }]
''')

s = Page(150); p = s.page; h = s.h; rnd = random.Random(1833)
o = h.cozy("package", "build", d, "--json"); check("the painting package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")
ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
o = p.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("it installs", o[0] < 300, o)
p.goto("about:blank"); N = 6
def boxes(k): return {f"b{k}x{i}": {"kind": "image", TOOL: {"prompt": f"round {k}, picture {i}" + (f" after <b{k}x{i - 1}>" if i % 3 else "")}} for i in range(N)}
def nodes():
    v = s.p.cozy("get", "--takes", "--json").json() or {}; return {n["name"]: n for n in v.get("nodes") or []}
def state(n):
    text = json.dumps(n); return len(n.get("takes") or n.get("versions") or []), bool(n.get("failure") or n.get("failed")), text
WAITS = [.05, .15, .3, .5, .8, 1.2, 1.8, 2.6]; ONCE = MORE = SAID = NOTHING = 0
for k, wait in enumerate([w * rnd.uniform(.8, 1.2) for w in WAITS for _ in range(3)]):
    how = ("asked to stop", "killed", "restarted")[k % 3]; names = list(boxes(k))
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=s.p.dir, env=h.env(), input=json.dumps(boxes(k)), text=True, capture_output=True)
    if o.returncode: check(f"{k}: its boxes", False, o.stderr[-300:]); break
    before = {r["id"] for r in s.p.runs()}; q = h.popen("render", *names, "--json", cwd=s.p.dir); time.sleep(wait)
    if how == "restarted": h.cozy("restart", "--json")
    else: h.kill(signal.SIGTERM if how == "asked to stop" else signal.SIGKILL); h.start()
    out, err = q.communicate(timeout=120); asked = '"error"' not in (out + err)[:300]
    s.p.cozy("status", "--json"); t = time.time(); calm = 0
    while time.time() - t < 90 and calm < 8:
        going = [r for r in s.p.runs() if r["status"] not in ("completed", "failed", "canceled")]; calm = 0 if going else calm + 1; time.sleep(.25)
    now = nodes(); made = [r for r in s.p.runs() if r["id"] not in before and r["status"] == "completed"]; got = {n: state(now.get(n, {})) for n in names}
    if k == 0: say("a box, as it's listed:", got[names[0]][2][:900])
    twice = [n for n in names if got[n][0] > 1]; said_ = [n for n in names if got[n][0] == 0 and got[n][1]]; none = [n for n in names if got[n][0] == 0 and not got[n][1]]
    ONCE += sum(got[n][0] == 1 for n in names); MORE += len(twice); SAID += len(said_); NOTHING += len(none)
    say(f"{k}: {how} after {wait:.2f} s | made {len(names) - len(said_) - len(none)}, said why {said_}, neither {none}, twice {twice}, runs {len(made)} | the asker: exit {q.returncode} {(out + err)[-160:].strip()!r}")
    for n in said_: say("   ", n, got[n][2][:500])
    if none: say("   ", none[0], got[none[0]][2][:500], "| last runs", [(r.get("name"), r["status"], (r.get("reason") or {}).get("code")) for r in s.p.runs()[:8]])
    check(f"{k}: {how} after {wait:.2f} s: nothing is made twice", not twice and len(made) <= len(names) - len(none), (twice, len(made)))
    # One that was never taken is told so to who asked; then none of its boxes was begun.
    check(f"{k}: {how} after {wait:.2f} s: every one is made or says why, or the asker was told that none was taken", not none or (q.returncode != 0 and len(none) == len(names)), (none, q.returncode, (out + err)[-300:]))
say(f"of {ONCE + MORE + SAID + NOTHING}: made once {ONCE}, twice {MORE}, said why {SAID}, neither {NOTHING}"); s.end()
