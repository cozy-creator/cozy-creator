#!/usr/bin/env python3
"""pair.py <out> run <part> <build> <clip>…: one build's runs of a part, as the user whose Cozy it is, with that build first in PATH, nothing else on the card. Each call stops that user's Cozy and starts afresh, in a new project.
mask: BiRefNet, three pictures, as a mask in PNG. seed: SeedVR2 to 1080p, the clip's frames 1-17 cold, then 18-34. relay: RelayVSR to 1080p, the whole clip twice, with two seeds. colors: SeedVR2 to 1080p, frames 1-17, seed 607. five: the same with the whole clip.
pair.py <out> judge <part> <build to compare with> <build>: each run of both beside each other; pictures and frames have to be the same. More than 3% slower or 100 MiB more is AGAIN: once more by itself. Exit 1 then, or if a run failed or a file differs."""
import glob, hashlib, json, os, re, shutil, signal, statistics, subprocess, sys, threading, time
OUT, DO, PART = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True); LOG = f"{OUT}/runs.jsonl"; HOME = os.path.expanduser("~"); HERE = os.path.dirname(os.path.abspath(__file__))
def marks(f): return "\n".join(l for l in subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-f", "framemd5", "-"], capture_output=True, text=True).stdout.splitlines() if not l.startswith("#"))
if DO == "judge":
    A, B = sys.argv[4:6]; rows = [r for r in map(json.loads, open(LOG)) if r["part"] == PART]; bad, again = [], []
    print("| run | build | ms | in all, s | peak of its own, MiB | card, MiB | RAM, MiB | file |\n|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["n"], r["build"] != A)): print(f"| {PART} {r['n']} | {r['build']} | {r['ms'] if r['ok'] else 'FAILED: ' + str(r['why'])[:200]} | {r['s']} | {r['peak']} | {r['card']} | {r['ram']} | {str(r['file'])[:12]} |")
    for n in sorted({r["n"] for r in rows}):
        a, b = ([r for r in rows if r["n"] == n and r["build"] == x] for x in (A, B)); bad += [f"{r['build']} {n} failed" for r in a + b if not r["ok"]]; a, b = ([r for r in x if r["ok"]] for x in (a, b))
        if not a or not b: bad.append(f"run {n}: nothing to compare"); continue
        if len({r["marks"] for r in a + b}) > 1: bad.append(f"run {n}: DIFFERENT pictures" + ("" if len({r["marks"] for r in a}) == 1 else f", but {A} differs from itself"))
        t, u = (statistics.median(r["ms"] for r in x) for x in (a, b)); more = u / t - 1; p, q = (max(r["peak"] or 0 for r in x) for x in (a, b)); print(f"{PART} {n}: {t} -> {u} ms ({more:+.1%}), peak {p} -> {q} MiB, stages {a[-1]['stages']} -> {b[-1]['stages']}")
        if more > .03: again.append(f"run {n}: {more:+.1%} slower")
        if q > p + 100: again.append(f"run {n}: {q - p} MiB more")
    print("\n".join(bad + ["AGAIN: " + x for x in again] or ["nothing wrong"])); sys.exit(bool(bad or again))
BUILD, CLIP = sys.argv[4], os.path.abspath(sys.argv[5])
def ff(*a): r = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]
def made(name, *a):
    f = f"{OUT}/in/{name}"; os.makedirs(f"{OUT}/in", exist_ok=True)
    if not os.path.exists(f): ff(*a, f)
    return f
def cut(name, first, last): return made(name, "-i", CLIP, "-vf", f"select=between(n\\,{first}\\,{last}),setpts=N/24/TB", "-r", 24, "-an", "-c:v", "libx264", "-crf", 12, "-pix_fmt", "yuv420p")
PIC = f"{HERE}/tight.webp"
def video(tool, clip, seed): return [f"{tool}/upscale", "--file", f"video={clip}", "resolution=1080p", f"seed={seed}"]
def mask(f): return ["birefnet/remove_background", "--file", f"image={f}", "output_mode=mask", "output_format=png"]
if PART == "mask": RUNS = [mask(PIC), mask(made("flipped.png", "-i", PIC, "-vf", "hflip")), mask(made("frame.png", "-i", CLIP, "-frames:v", 1))]
elif PART == "seed": RUNS = [video("seedvr2", cut("a.mp4", 0, 16), 607), video("seedvr2", cut("b.mp4", 17, 33), 608)]
elif PART == "relay": RUNS = [video("relayvsr", CLIP, 11), video("relayvsr", CLIP, 12)]
elif PART == "colors": RUNS = [video("seedvr2", cut("a.mp4", 0, 16), 607)]
elif PART == "five": RUNS = [video("seedvr2", CLIP, 607)]
else: sys.exit(f"what is {PART}?")
def named(p): # Calcifer and the engine give themselves names of their own, so the program counts too
    try: return open(f"/proc/{p}/comm").read().startswith(("cozy", "calcifer")) or os.path.basename(os.readlink(f"/proc/{p}/exe")).startswith("cozy")
    except OSError: return False
def mine(): return [int(p) for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}") and os.stat(f"/proc/{p}").st_uid == os.getuid() and named(p) and " Z " not in open(f"/proc/{p}/stat").read()]
def alive():
    while True:
        try: return mine()
        except OSError: pass
for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 30)):
    for p in alive():
        try: os.kill(p, sig)
        except ProcessLookupError: pass
    end = time.time() + wait
    while alive() and time.time() < end: time.sleep(.2)
if alive(): sys.exit("Cozy doesn't stop")
shutil.rmtree(f"{HOME}/.cozy/machine", ignore_errors=True)
if os.path.lexists(f"{HOME}/.cozy/installed"): os.remove(f"{HOME}/.cozy/installed")
turn = len(open(LOG).readlines()) if os.path.exists(LOG) else 0; project = f"{OUT}/project-{turn}"; r = subprocess.run(["cozy", "new", project, "--unencrypted", "--no-open"], cwd=OUT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
if r.returncode: sys.exit(f"no new project: {(r.stdout + r.stderr)[-600:]}")
class Most(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.card = s.ram = 0; s.on = True; s.start()
    def run(s):
        while s.on:
            try: v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(); s.card = max(s.card, int(v[0]) if v and v[0].isdigit() else 0)
            except OSError: pass
            held = 0
            for pid in alive():
                try: held += sum(int(n) for n in re.findall(r"Rss(?:Anon|Shmem):\s+(\d+)", open(f"/proc/{pid}/status").read()))
                except OSError: pass
            s.ram = max(s.ram, held >> 10); time.sleep(.25)
failed = 0
for n, args in enumerate(RUNS):
    o = f"{OUT}/{turn:02}-{PART}-{BUILD}-{n}"; most, t = Most(), time.time(); why, run, stages, now = None, None, [], None
    p = subprocess.Popen(["cozy", "run", *args, "-o", o, "--on", "local", "--json", "--full", "-y"], cwd=project, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=open(f"{o}.err", "w"), text=True)
    with open(f"{o}.jsonl", "w") as raw:
        for l in p.stdout:
            raw.write(json.dumps([round(time.time() - t, 2), l]) + "\n"); run = run or (re.search(r"run-[0-9a-f]{24}", l) or [None])[0]
            try: v = json.loads(l)
            except ValueError: continue
            q = v.get("progress") or {} if isinstance(v, dict) else {}
            if q.get("stage") and q["stage"] != now: now = q["stage"]; stages.append([round(time.time() - t, 1), now])
    p.wait(); took = time.time() - t; most.on = False; rec = {}
    if run:
        shown = subprocess.run(["cozy", "run", "show", run, "--json", "--full"], cwd=project, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout; open(f"{o}.show.json", "w").write(shown)
        try: rec = json.loads(shown)
        except ValueError: pass
        rec = rec.get("run") if isinstance(rec.get("run"), dict) else rec
        open(f"{o}.watch.jsonl", "w").write(subprocess.run(["cozy", "run", "watch", run, "--json"], cwd=project, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout)
    files = [f for f in sorted(glob.glob(f"{o}/**/*", recursive=True)) if f.endswith((".png", ".webp", ".mp4"))]; ok = p.returncode == 0 and bool(files) and bool(rec.get("execution_ms")) and not (rec.get("memo") or {}).get("memoized")
    if not ok: failed += 1; why = json.dumps(rec.get("reason") or rec.get("result") or "") + open(f"{o}.err").read()[-900:] + (", from memory" if (rec.get("memo") or {}).get("memoized") else "")
    row = dict(part=PART, build=BUILD, turn=turn, n=n, run=run, ok=ok, why=why, ms=rec.get("execution_ms"), s=round(took, 1), peak=(((rec.get("measurements") or {}).get("memory") or {}).get("peak_allocated_bytes") or 0) >> 20, card=most.card, ram=most.ram, cores=os.cpu_count(), stages=stages, file=hashlib.sha256(open(files[0], "rb").read()).hexdigest() if files else None, marks=hashlib.sha256(marks(files[0]).encode()).hexdigest() if files else None)
    print(json.dumps(row), file=open(LOG, "a")); print(time.strftime("%H:%M:%S", time.gmtime()), json.dumps(row)[:900], flush=True)
sys.exit(bool(failed))
