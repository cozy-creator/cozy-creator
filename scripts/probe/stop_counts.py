"""cl-1896: a download of Qwen4 (37 GB) stopped at 5 GB, with a budget of 40 GB: it fits, unless what's here counts as taken and as still to come. What the next message in the chat is told, first asked 5 or 30 s after Stop, by the RC and by this change in turns. The machine is looked at only after the answer: a look measures again."""
from floor_page import *
import shutil, threading, urllib.request
v = Vol(T / "disk", 500); v.leave(300); rows = []; link(80)
def ask(h, method, path, body=None, wait=400):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); r = urllib.request.Request(f"http://{held['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=wait) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:900].decode()
def size(at): return sum(f.stat().st_blocks for f in at.rglob("*") if f.is_file()) * 512 / 1e9
def once(n, side, first):
    h = Home(f"home{n}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); store = v.at / f"store{n}"; h.cozy("config", "set", "machine.store", store); h.cozy("config", "set", "machine.models_budget", "200GB"); h.start()
    p = Project(h, f"harbour{n}", True); p.cozy("machine", "use", "local"); subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"film": {"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}}), text=True, capture_output=True)
    pid = json.loads(p.cozy("open", "--json").out)["url"].split("/p/")[1].split("?")[0].split("/")[0]; at = f"/v1/projects/{pid}/assets/film/director"
    def send(words, into): into.append(ask(h, "POST", at, {"message": words, "on": ["local"], "hub": ""}))
    one = []; going = threading.Thread(target=send, args=("Make it rain.", one)); going.start(); t = time.time()
    while size(store) < 5 and time.time() - t < 300: time.sleep(.5)
    h.cozy("config", "set", "machine.models_budget", "40GB"); time.sleep(3); here = size(store); t = time.time(); code = ask(h, "POST", at + "/stop", {})[0]; going.join(200); ended = time.time()
    say(f"{n} {side}: stopped at {here:.1f} GB in {ended - t:.1f} s ({code}), {size(store):.1f} GB kept"); right = None; time.sleep(first)
    while time.time() - ended < 90:
        since = time.time() - ended; again = []; s = threading.Thread(target=send, args=("And make it dusk.", again)); s.start(); s.join(6)
        words = str(again[0]) if again else "asks " + str((ask(h, "GET", at)[1] or {}).get("asks")); twice = "more than the" in words
        say(f"R. {n} {side}, {since:.0f} s after: {'TWICE' if twice else 'once'}: {words[:420]}")
        if not again: ask(h, "POST", at + "/stop", {}); s.join(60)
        if not twice: right = since; break
        time.sleep(3)
    rows.append((side, first, right)); st = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}; say("  then:", {k: round(x / 1e9, 1) for k, x in st.items() if k.startswith("disk") and isinstance(x, (int, float))})
    for f in (h.dir / ".cozy").rglob("*.log*"):
        for l in open(f, errors="replace"):
            if "a download may take" in l or "budget" in l: print("   L", re.sub(r"\x1b\[[0-9;]*m", "", l).strip()[:230], flush=True)
    h.kill(); shutil.rmtree(store, ignore_errors=True); subprocess.run(["sync"]); time.sleep(2)
for n, (side, first) in enumerate((("rc", 5), ("mine", 5), ("mine", 30), ("rc", 30), ("mine", 5), ("rc", 5), ("rc", 30), ("mine", 30)), 1): once(n, side, first)
for side in ("rc", "mine"): say(f"R. all of {side}, first asked at, right at:", [(f, r and round(r)) for s, f, r in rows if s == side])
