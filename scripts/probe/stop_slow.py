"""cl-1896: Stop in a video's chat while Qwen4 comes at full speed: how long until it has ended, by the RC and by this change in turns, and how long the disk takes for one small save meanwhile."""
from floor_page import *
import shutil, threading, urllib.request
v = Vol(T / "disk", 500); v.leave(300); rows = []
def ask(h, method, path, body=None, wait=400):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); r = urllib.request.Request(f"http://{held['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=wait) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:200].decode()
def size(at): return sum(f.stat().st_blocks for f in at.rglob("*") if f.is_file()) * 512 / 1e9
def once(n, side, slow=None):
    h = Home(f"home{n}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); store = v.at / f"store{n}"; h.cozy("config", "set", "machine.store", store); h.cozy("config", "set", "machine.models_budget", "200GB"); h.start()
    p = Project(h, f"harbour{n}", True); p.cozy("machine", "use", "local"); subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"film": {"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}}), text=True, capture_output=True)
    pid = json.loads(p.cozy("open", "--json").out)["url"].split("/p/")[1].split("?")[0].split("/")[0]; at = f"/v1/projects/{pid}/assets/film/director"; ends = {}
    def send(): t = time.time(); ends["send"] = (ask(h, "POST", at, {"message": "Make it rain.", "on": ["local"], "hub": ""}), time.time() - t)
    going = threading.Thread(target=send); going.start(); t = time.time()
    while size(store) < 1.5 and time.time() - t < 200: time.sleep(.3)
    say(f"  {n} {side}: {size(store):.1f} GB after {time.time() - t:.0f} s"); saves, over = [], threading.Event()
    def saving():
        while not over.is_set():
            t = time.time(); f = open(p.dir / "probe-save", "wb"); f.write(b"x" * 4096); f.flush(); os.fdatasync(f.fileno()); f.close(); saves.append(time.time() - t); time.sleep(.3)
    disk = threading.Thread(target=saving); disk.start(); time.sleep(2); before = size(store); t = time.time(); said = ask(h, "POST", at + "/stop", {}); took = time.time() - t; over.set(); going.join(300); disk.join(300)
    rows.append((side, took, max(saves), before, size(store))); say(f"S. {n} {side}{' slowed' if slow else ''}: Stop took {took:.1f} s ({said[0]}); a save of 4 KB meanwhile: median {sorted(saves)[len(saves) // 2]:.2f}, slowest {max(saves):.1f} s; models {before:.1f} -> {size(store):.1f} GB; the message ended {str(ends.get('send'))[:120]}")
    h.kill(); shutil.rmtree(store, ignore_errors=True); subprocess.run(["sync"]); time.sleep(3)
n = 0
for side in ("rc", "mine", "mine", "rc", "rc", "mine"): n += 1; once(n, side)
link(40)
for side in ("rc", "mine"): n += 1; once(n, side, True)
for side in ("rc", "mine"): say(f"S. all of {side}, Stop:", [round(r[1], 1) for r in rows if r[0] == side])
