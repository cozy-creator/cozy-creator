"""cl-1762's budget on a computer with a card: card4.py <folder for all it makes>. END: when it has to be over (Unix s). /srv/way/cozy-rc and cozy-mine.
A. The same renders by both, the same seeds: the same time, the same picture? With both models in turn: does each stay as warm as before?
B. With the change: models fill the budget and the one unused longest is still loaded. Does it go by itself, on the disk too, and does the render that needed the room come? Then the other way round."""
import glob, hashlib, json, os, re, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); T0 = time.time(); END = float(os.environ.get("END", T0 + 600)); env = {**os.environ, "NO_COLOR": "1"}; fill = Path("/srv/way/fill/filler"); TOOL, ASK = "flux.3-klein/image", "qwen3.5/write"
def say(*a): print(f"{time.time() - T0:7.1f}", *a, flush=True)
def left(): return END - time.time()
def run(*args, cwd="", stdin=None):
    o = subprocess.run([cozy, *map(str, args)], cwd=proj if cwd == "" else cwd, env=env, input=stdin, text=True, capture_output=True)
    if o.returncode: say("!! cozy", *[str(a)[:50] for a in args], "->", o.returncode, (o.stdout + o.stderr)[-400:])
    return o.stdout
def free(): v = os.statvfs(HOME); return v.f_bavail * v.f_frsize / 1e9
def leave(gb):
    fill.unlink(missing_ok=True); time.sleep(.3); more = free() - gb
    if more > 0: subprocess.run(["fallocate", "-l", str(int(more * 1e9)), str(fill)], check=True)
    say(f"  {free():.1f} GB free now")
def holder(): return json.load(open(HOME + "/.cozy/run/calcifer.lock.holder"))
def calcifer(path, body=None):
    held = holder(); r = urllib.request.Request(f"http://{held['address']}/v1/{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + held.get("token", "")})
    with urllib.request.urlopen(r, timeout=400) as a: return json.loads(a.read() or "null")
def local(): return next(m for m in calcifer("machines")["machines"] if m["name"] == "local").get("status") or {}
def doing(): return "; ".join(f"{a['kind']} {a.get('display_label') or a['subject']} {a.get('bytes_done', 0) / 1e9:.1f} of {a.get('bytes_total', 0) / 1e9:.1f} GB" for a in local().get("activity") or [])
def held(): return {m["repository"]: round(m["total_bytes"] / 1e9, 1) for m in local().get("models") or [] if m["total_bytes"] > 5e7}
def box(name, tool, prompt): run("apply", "-f", "-", stdin=json.dumps({name: {"kind": "image", "rewriter": "off", tool: {"prompt": prompt}}}))
def runs(): return (json.loads(run("run", "ls", "--all", "--limit", "0", "--json") or "{}")).get("runs") or []
def side(which, first=True):
    """A home, a Calcifer and a project of its own for each of the two; the models are the same ones (they come once: a rental's traffic costs)."""
    global cozy, proj, HOME; HOME = f"/home/person/{which}"; env["HOME"] = HOME; Path(HOME, ".cozy").mkdir(parents=True, exist_ok=True); Path(HOME, ".cozy/config.toml").write_text('[machine]\nvisible_devices = "0"\nstore = "/home/person/store"\n'); cozy = f"/srv/way/cozy-{which}"; proj = out / f"harbour-{which}"
    if first: run("new", proj, "--unencrypted", "--no-open", "--json", cwd=None)
    run("machine", "use", "local"); say(f"== A. {which}:", run("--version").strip(), "| what runs:", os.readlink(f"/proc/{holder()['pid']}/exe"), f"| {free():.1f} GB free")
    if which == "mine": run("config", "set", "machine.models_budget", "500GB")
    t = time.time(); k = calcifer("sidecars/provision", {}); say("  kernels:", k.get("status"), f"{time.time() - t:.0f} s")
    if not first: return
    box("sea", TOOL, "a wooden sailing boat leaves the harbour at dawn, gulls over its mast")
def stop():
    try: pid = holder()["pid"]; os.kill(pid, signal.SIGTERM)
    except Exception as e: return say("nothing to stop", e)
    for _ in range(100):
        try: os.kill(pid, 0); time.sleep(.2)
        except ProcessLookupError: return
    os.kill(pid, signal.SIGKILL)

def taken(): return sum(f.stat().st_blocks for f in Path("/home/person/store").rglob("*") if f.is_file() and ("/blobs/" in str(f) or "/tmp/partial-" in str(f))) * 512 / 1e9
def card(): return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
def command(name, seed):
    """A question has no seed: it's another one each time, or a kept answer would pass for speed."""
    if name == "sea": return [cozy, "render", "sea", "--seed", str(seed), "--on", "local"]
    run("apply", "-f", "-", stdin=json.dumps({f"ask{seed}": {"kind": "text", ASK: {"prompt": f"Tell in three sentences how a boat of {seed} m leaves a harbour at dawn."}}})); return [cozy, "render", f"ask{seed}", "--on", "local"]
def render(name, seed):
    line = command(name, seed); t = time.time(); p = subprocess.Popen(line, cwd=proj, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try: got = p.communicate(timeout=max(20, min(400, left() - 20)))
    except subprocess.TimeoutExpired: p.kill(); got = p.communicate(); say(f"!! {name} seed {seed}: not over in time; doing: {doing()}")
    o = subprocess.CompletedProcess([], p.returncode, *got); took = time.time() - t; r = (runs() or [{}])[0]
    files = sorted((proj / "files").glob("*.*"), key=lambda f: f.stat().st_mtime); digest = hashlib.sha256(files[-1].read_bytes()).hexdigest()[:12] if files and not o.returncode else "-"
    say(f"  {name} seed {seed}: exit {o.returncode}, {took:.1f} s, run {r.get('execution_ms') or r.get('duration_ms') or '?'} ms, {digest}, card {card()}, {taken():.1f} GB of models"); return o, took, digest
def words(o): return re.sub(r"\s+", " ", (o.stdout + o.stderr))[-900:]
# The models come first, and count for neither. Then both in turns, each time started anew, each seed once for each: a kept result is no speed.
side("rc"); say("  the models come:"); render("sea", 100); render("ask", 100); stop(); seen = {"rc": {}, "mine": {}}
for turn in (1, 2, 3, 4):
    for which in ("rc", "mine"):
        side(which, turn == 1 and which == "mine")
        for name, seed in (("sea", 1), ("ask", 1), ("sea", 2), ("sea", 3)): seen[which][name, seed + 10 * turn] = render(name, seed + 10 * turn)[1:]
        if (which, turn) != ("mine", 4): stop()
for of, a in seen["rc"].items():
    b = seen["mine"][of]; say(f"A. {of[0]} {of[1]}: rc {a[0]:.1f} s, mine {b[0]:.1f} s,", *(["the same picture" if a[1] == b[1] and a[1] != "-" else f"ANOTHER picture {a[1]} {b[1]}"] if of[0] == "sea" else []))
for name in ("sea", "ask"):
    for which in ("rc", "mine"): say(f"A. {name}, all of {which}: {sorted(round(t[0], 1) for of, t in seen[which].items() if of[0] == name)}")
have = held(); full = taken(); say("== B. held:", have, f"{full:.1f} GB"); ask_gb = max(v for k, v in have.items() if "qwen3.5" in k); budget = int(full - ask_gb / 2); say(f"either has room within {budget} GB, both together don't")
run("model", "uninstall", next(k for k in have if "qwen3.5" in k)); say("  the language model removed:", held(), f"{taken():.1f} GB"); run("config", "set", "machine.models_budget", f"{budget}GB"); time.sleep(4)
# Below 100 GB each download is asked for in the page; a terminal's render says it and goes on.
for name, other in (("ask", "sea"), ("sea", "ask")):
    before = held(); say(f"  {name} needs what {other} takes; loaded now: {card()}"); o, took, digest = render(name, 5); after = held(); say("   ", words(o)); say("    gone by themselves:", sorted(set(before) - set(after)), "| here:", after, f"| {taken():.1f} GB, within {budget}:", "PASS" if taken() <= budget + .5 else "FAIL", "| made:", "PASS" if o.returncode == 0 else "FAIL", "| went:", "PASS" if set(before) - set(after) else "FAIL")
    say("    said:", [(a.get("kind"), a.get("display_label") or a.get("subject")) for a in local().get("finished") or []][:6])
say("  ask while sea renders, whose model has to go for it: it waits, then comes; now", card())
line = command("ask", 6); before = len(runs()); w = subprocess.Popen(command("sea", 6), cwd=proj, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); time.sleep(2.5); t = time.time()
try: o = subprocess.run(line, cwd=proj, env=env, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=max(20, min(300, left() - 20))); code, text = o.returncode, words(o)
except subprocess.TimeoutExpired: code, text = "not over in time", doing()
try: told = w.communicate(timeout=60)[0]
except subprocess.TimeoutExpired: w.kill(); told = w.communicate()[0]
more = runs()[: len(runs()) - before]; say(f"    {time.time() - t:.1f} s:", text); say("    sea ended with", w.returncode, "| runs:", [(r.get("name"), r.get("status")) for r in more], "| both:", "PASS" if w.returncode == 0 and code == 0 else "FAIL", "| not sent again and again:", "PASS" if len(more) <= 3 else "FAIL")
run("config", "set", "machine.models_budget", "5GB"); time.sleep(4)
p = subprocess.Popen(command("sea", 7), cwd=proj, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); time.sleep(15); p.kill(); text = re.sub(r"\s+", " ", p.communicate()[0]); say("  with 5 GB:", text[-900:]); say("    says what's missing:", "PASS" if "5 GB" in text and "Cozy's models may use" in text else "FAIL")
for log in Path(HOME, ".cozy").rglob("*.log*"):
    for line in log.read_text(errors="replace").splitlines():
        if any(w in line for w in ("let go of", "a download may take", "room check", "panicked")): say("LOG", line[:260])
stop(); say("ALL DONE")
