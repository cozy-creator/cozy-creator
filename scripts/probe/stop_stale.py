"""cl-1896: Qwen4 (37 GB) comes at full speed while a box is saved every second, and Stop comes at 12 GB, which stood still for two minutes before. Then the budget is 60 GB: what's left fits, unless what's here counts as taken and as still to come. What the next message is told 5 s after Stop has ended, and again every 5 s until it's right, by the RC and by this change in turns, with what the machine says it holds."""
from floor_page import *
import sys, shutil, threading, urllib.request
v = Vol(T / "disk", 500); v.leave(300); rows = []
def ask(h, method, path, body=None, wait=400):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); r = urllib.request.Request(f"http://{held['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=wait) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:900].decode()
def size(at):
    """What the store has; a file that lands or goes meanwhile counts as nothing."""
    n = 0
    for f in at.rglob("*"):
        try: n += os.stat(f).st_blocks
        except FileNotFoundError: pass
    return n * 512 / 1e9
def once(n, side, first):
    h = Home(f"home{n}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); store = v.at / f"store{n}"; h.cozy("config", "set", "machine.store", store); h.cozy("config", "set", "machine.models_budget", "200GB"); h.start()
    p = Project(h, f"harbour{n}", True); p.cozy("machine", "use", "local"); subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"film": {"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}, "boat": FLUX}), text=True, capture_output=True)
    pid = json.loads(p.cozy("open", "--json").out)["url"].split("/p/")[1].split("?")[0].split("/")[0]; at = f"/v1/projects/{pid}/assets/film/director"
    def send(words, into): into.append(ask(h, "POST", at, {"message": words, "on": ["local"], "hub": ""}))
    one = []; going = threading.Thread(target=send, args=("Make it rain.", one)); going.start(); t = time.time()
    over = threading.Event()
    def edits():
        k = 0
        while not over.is_set(): k += 1; ask(h, "PATCH", f"/v1/projects/{pid}/assets/boat", {"fields": {"prompt": f"a wooden boat, {k} gulls " + "over its mast " * 200}}); time.sleep(1)
    def page():
        while not over.is_set(): ask(h, "GET", at); time.sleep(.6)
    looks = [threading.Thread(target=f) for f in (edits, page, page)]
    while size(store) < 2 and time.time() - t < 300: time.sleep(.5)
    h.cozy("config", "set", "machine.models_budget", "60GB"); [l.start() for l in looks]
    while size(store) < 12 and time.time() - t < 300: time.sleep(.5)
    here = size(store); t = time.time(); code = ask(h, "POST", at + "/stop", {})[0]; going.join(300); ended = time.time(); over.set()
    say(f"{n} {side}: stopped at {here:.1f} GB in {ended - t:.1f} s ({code}), {size(store):.1f} GB kept"); right = None; time.sleep(first)
    while time.time() - ended < 40:
        since = time.time() - ended; again = []; s = threading.Thread(target=send, args=("And make it dusk.", again)); s.start(); s.join(6)
        words = str(again[0]) if again else "asks " + str((ask(h, "GET", at)[1] or {}).get("asks")); twice = "more than the" in words
        say(f"R. {n} {side}, {since:.0f} s after: {'TWICE' if twice else 'once'}: {words[:420]}")
        if not again: ask(h, "POST", at + "/stop", {}); s.join(60)
        if not twice: right = since; break
        st = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}; say("    it holds", [(m.get("repository"), round(m.get("total_bytes", 0) / 1e9, 1)) for m in st.get("models") or []], {k: round(x / 1e9, 1) for k, x in st.items() if k in ("disk_free_bytes", "disk_models_bytes", "disk_room_bytes")})
        time.sleep(3)
    rows.append((side, first, right)); st = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}; say("  then:", {k: round(x / 1e9, 1) for k, x in st.items() if k.startswith("disk") and isinstance(x, (int, float))})
    for f in (h.dir / ".cozy").rglob("*.log*"):
        for l in open(f, errors="replace"):
            if "a download may take" in l or "slow request" in l and "director" in l or "held models" in l: print("   L", re.sub(r"\x1b\[[0-9;]*m", "", l).strip()[:230], flush=True)
    h.kill(); shutil.rmtree(store, ignore_errors=True); subprocess.run(["sync"]); time.sleep(2)
for n, (side, first) in enumerate((("mine", 5), ("rc", 5), ("mine", 5), ("mine", 5), ("rc", 5), ("mine", 5)), 1):
    try: once(n, side, first)
    except BaseException: import traceback; traceback.print_exc(); sys.stderr.flush(); os._exit(1)
for side in ("rc", "mine"): say(f"R. all of {side}, first asked at, right at:", [(f, r and round(r)) for s, f, r in rows if s == side])
