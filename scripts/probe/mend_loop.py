"""cl-1906: the RC in turns with the mend. From cl-1896, with the project saved to every second: Stop in a video's chat while Qwen4 comes at full speed: how long until it has ended, by the RC and by this change in turns, and how long the disk takes for one small save meanwhile."""
from floor_page import *
import shutil, threading, urllib.request
v = Vol(T / "disk", 500); v.leave(300); rows = []
def ask(h, method, path, body=None, wait=400):
    held = json.load(open(h.dir / ".cozy/run/calcifer.lock.holder")); r = urllib.request.Request(f"http://{held['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=wait) as a: return a.status, json.loads(a.read() or "null")
    except urllib.error.HTTPError as e: return e.code, e.read()[:200].decode()
def size(at): return sum(f.stat().st_blocks for f in at.rglob("*") if f.is_file()) * 512 / 1e9
def stacks(h):
    """What each thread of the daemon waits for, by the kernel and by its own calls."""
    pid = h.pid(); say("  STALLED: threads of", pid)
    kinds = {}
    for t in Path(f"/proc/{pid}/task").iterdir():
        k = subprocess.run(["sudo", "cat", str(t / "stack")], capture_output=True, text=True).stdout; top = " < ".join(l.split("] ")[-1].split("+")[0] for l in k.splitlines()[:6]); kinds.setdefault(top, []).append((t / "comm").read_text().strip())
    for top, who in sorted(kinds.items(), key=lambda x: -len(x[1])): print("   K", len(who), sorted(set(who))[:5], top[:260], flush=True)
    o = subprocess.run(["sudo", "gdb", "-p", str(pid), "-batch", "-ex", "thread apply all bt 40"], capture_output=True, text=True, timeout=200).stdout; seen = {}
    for block in o.split("\nThread ")[1:]:
        calls = [re.sub(r"^#\d+ +(0x[0-9a-f]+ in )?", "", l).split(" (")[0][:110] for l in block.splitlines() if l.startswith("#")]; ours = [c for c in calls if re.search("calcifer|engine|platform|tensorfs|sqlite|fsync|fdatasync|pwrite", c)][:9]
        if ours: seen.setdefault(" < ".join(ours), []).append(1)
    for calls, k in sorted(seen.items(), key=lambda x: -len(x[1])): print("   B", len(k), calls[:700], flush=True)
def where(h):
    """Where each of Cozy's own threads stands, by its calls; the download's and the idle ones left out. It stands still while that's read."""
    t = time.time(); o = subprocess.run(["sudo", "gdb", "-p", str(h.pid()), "-batch", "-ex", "set print frame-arguments none", "-ex", "thread apply all bt 60"], capture_output=True, text=True, timeout=300); seen = {}
    for block in o.stdout.split("\nThread ")[1:]:
        name = (re.findall(r'"([^"]+)"', block) or ["?"])[0]; calls = [re.sub(r"^#\d+ +(0x[0-9a-f]+ in )?", "", l).split(" (")[0][:100] for l in block.splitlines() if l.startswith("#")]
        ours = [c for c in calls if re.search("calcifer|engine::|platform|rusqlite|tracing|pwrite|write|fsync|fdatasync|Mutex|lock_contended", c)]
        if name.startswith("tensorfs") or not ours or not any(re.search("calcifer|engine::|platform", c) for c in ours): continue
        seen.setdefault((name.split("-")[0], " < ".join(ours[:14])), []).append(1)
    say("  WHERE, read in", round(time.time() - t, 1), "s", len(o.stdout), o.stderr[-300:].replace("\n", " "))
    for (name, calls), k in sorted(seen.items(), key=lambda x: -len(x[1]))[:40]: print("   W", len(k), name, calls[:1300], flush=True)
def once(n, side, upto):
    h = Home(f"home{n}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); store = v.at / f"store{n}"; h.cozy("config", "set", "machine.store", store); h.cozy("config", "set", "machine.models_budget", "200GB"); h.start()
    p = Project(h, f"harbour{n}", True); p.cozy("machine", "use", "local"); subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=json.dumps({"film": {"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}, "boat": FLUX}), text=True, capture_output=True)
    pid = json.loads(p.cozy("open", "--json").out)["url"].split("/p/")[1].split("?")[0].split("/")[0]; at = f"/v1/projects/{pid}/assets/film/director"; ends = {}
    def send(): t = time.time(); ends["send"] = (ask(h, "POST", at, {"message": "Make it rain.", "on": ["local"], "hub": ""}), time.time() - t)
    going = threading.Thread(target=send); going.start(); t = time.time()
    reads, over = [], threading.Event()
    def page():
        while not over.is_set():
            t = time.time(); ask(h, "GET", at); reads.append(time.time() - t); time.sleep(.6)
    writes = []
    def edits():
        k = 0
        while not over.is_set():
            k += 1; t = time.time(); code = ask(h, "PATCH", f"/v1/projects/{pid}/assets/boat", {"fields": {"prompt": f"a wooden boat, {k} gulls " + "over its mast " * 200}})[0]; writes.append((time.time() - t, code)); time.sleep(1)
    looks = [threading.Thread(target=page) for _ in range(2)] + [threading.Thread(target=edits)]; [l.start() for l in looks]
    while size(store) < upto and time.time() - t < 200: time.sleep(.3)
    say(f"  {n} {side}: {size(store):.1f} GB after {time.time() - t:.0f} s"); saves = []
    def saving():
        while not over.is_set():
            t = time.time(); f = open(p.dir / "probe-save", "wb"); f.write(b"x" * 4096); f.flush(); os.fdatasync(f.fileno()); f.close(); saves.append(time.time() - t); time.sleep(.3)
    disk = threading.Thread(target=saving); disk.start(); time.sleep(2); before = size(store); t = time.time(); got = []; stop = threading.Thread(target=lambda: got.append(ask(h, "POST", at + "/stop", {}))); stop.start(); stop.join(12)
    if stop.is_alive() and side == "mine": where(h)
    if stop.is_alive(): say("  dirty:", " ".join(re.findall(r"(?:Dirty|Writeback): +\d+ kB", open("/proc/meminfo").read()))); stop.join(400)
    said = got[0]; took = time.time() - t; over.set(); [l.join(300) for l in looks]; going.join(300); disk.join(300)
    rows.append((side, took, max(saves), before, size(store))); say(f"S. {n} {side} at {upto} GB: Stop took {took:.1f} s ({said[0]}); a save of 4 KB meanwhile: median {sorted(saves)[len(saves) // 2]:.2f}, slowest {max(saves):.1f} s; a read of the chat: slowest {max(reads):.1f} s; a save of a box: slowest {max(w[0] for w in writes):.1f} s, {sorted(set(w[1] for w in writes))}; models {before:.1f} -> {size(store):.1f} GB; the message ended {str(ends.get('send'))[:120]}")
    if upto > 22:
        disk = lambda: {k: round(x / 1e9, 1) for k, x in ((h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}).items() if k.startswith("disk") and isinstance(x, (int, float))}
        h.cozy("config", "set", "machine.models_budget", "60GB"); say("  after Stop:", disk())
        for wait in (5, 30):
            time.sleep(wait); again = []; sends = threading.Thread(target=lambda: again.append(ask(h, "POST", at, {"message": "And make it dusk.", "on": ["local"], "hub": ""}))); sends.start(); sends.join(8)
            words = str(again[0]) if again else "it waits: " + str((ask(h, "GET", at)[1] or {}).get("asks")); say(f"R. {n} {side}, {wait} s later: {words[:420]}"); ask(h, "POST", at + "/stop", {}); sends.join(60); say("  then:", disk())
    h.kill(); shutil.rmtree(store, ignore_errors=True); subprocess.run(["sync"]); time.sleep(3)
subprocess.run("sudo apt-get update -qq > /dev/null 2>&1; sudo apt-get install -y -qq gdb > /dev/null 2>&1", shell=True); n = 0
for upto, side in ((12, "rc"), (12, "mine"), (12, "mine"), (12, "rc"), (12, "rc"), (12, "mine"), (12, "mine"), (12, "rc")): n += 1; once(n, side, upto)
for side in ("rc", "mine"): say(f"S. all of {side}, Stop:", [round(r[1], 1) for r in rows if r[0] == side])
