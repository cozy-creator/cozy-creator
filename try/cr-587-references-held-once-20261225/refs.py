"""refs.py <out folder> <build> [cases]: cr-587 on a card with 24 or 32 GB, "base" first, then the head. As the user whose Cozy it is, with that build first in PATH, nothing else on the card. It needs next-card-20261225/tight.webp beside it.
In order of worth, so that the end can be cut: one, tight, usual, two, vsr, h3; each case with the base first.
one, two: Qwen-Image 2.1's edit in 4 steps at 4 megapixels with one and with two references, without a limit and at 24, 16 and 12 GiB, each limit in a fresh Cozy and a new project; 24 is left out on a card that has no more. A file has to be the one the base makes without a limit. On 24 GB, `two` also edits at 2 megapixels, where the base is sure to have room. If the base ends without a limit, as two references may on 24 GB, it has to be the head's own, and a person looks at the picture.
usual: edits that fit anywhere, Qwen-Image 2.1 from text and Klein with a reference, four of each; the first one loads and isn't timed.
tight: the edit at 1 megapixel with one reference at 8 and 6 GiB, where weights stream and the base runs too: four each, the first one isn't timed.
vsr: RelayVSR takes 3 seconds of 480x270 to 1080p, four times. h3: MiniMax-H3 edits 7.5 seconds of 1344x768, once: the shortest whole length whose fixed inputs pass 512 MiB. ffmpeg makes both videos from tight.webp.
As "fix" (#5852) after the base: `tight,usual`, only against what the base finishes; it also says how often weights left the card for live state.
The head fails on a run that ends where FITS says it fits, on another file than the base's, on a middle time (whole run or denoising) more than 3% above the base's, and where two references can't fit and it doesn't say so before anything loads."""
import glob, hashlib, json, os, re, shutil, signal, statistics, subprocess, sys, time
OUT, ARM = os.path.abspath(sys.argv[1]), sys.argv[2]; CASES = (sys.argv[3] if len(sys.argv) > 3 else "one,tight,usual").split(","); HOME = os.path.expanduser("~"); os.makedirs(OUT, exist_ok=True)
PICTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tight.webp"); BASE = ARM.startswith("base"); FIX = ARM.startswith("fix"); FOUND = f"{OUT}/base.json"
CARD = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.split()[0]) / 1024; LIMITS = (0, 24, 16, 12) if CARD > 25 else (0, 16, 12)
FITS = {(limit, refs): not (limit == 12 and refs == 2) for limit in (0, 24, 16, 12) for refs in (1, 2)}
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def named(p): # Calcifer and the engine give themselves names of their own, so the program and the command line count as well
    words = [open(f"/proc/{p}/comm").read().strip(), os.path.basename(open(f"/proc/{p}/cmdline").read().split("\0")[0])]
    try: words.append(os.path.basename(os.readlink(f"/proc/{p}/exe")))
    except PermissionError: pass
    return any(w.startswith("cozy") for w in words) or words[0] in ("calcifer", "engine")
def cozys(): return [int(p) for p in os.listdir("/proc") if p.isdigit() and os.stat(f"/proc/{p}").st_uid == os.getuid() and open(f"/proc/{p}/stat").read().rsplit(") ", 1)[1][0] not in "ZX" and named(p)]
def alive():
    while True:
        try: return cozys()
        except (FileNotFoundError, ProcessLookupError): pass
LIMIT = 0
def held(name, peak): # an engine that outlived `fresh` would keep the limit before
    if LIMIT and peak > LIMIT * 1024 + 1536: sys.exit(f"{name}: {peak} MiB at a limit of {LIMIT} GiB: the limit isn't in effect, this measures nothing")
def fresh(limit):
    global LIMIT; LIMIT = limit
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 60)):
        for p in alive():
            try: os.kill(p, sig)
            except ProcessLookupError: pass
        end = time.time() + wait
        while alive() and time.time() < end: time.sleep(.2)
    if alive(): sys.exit("Cozy doesn't stop")
    shutil.rmtree(f"{HOME}/.cozy/machine", ignore_errors=True)
    if os.path.lexists(f"{HOME}/.cozy/installed"): os.remove(f"{HOME}/.cozy/installed")
    open(f"{HOME}/.cozy/config.toml", "w").write(f'[machine]\nroot = "{HOME}/.cozy/machine"\n' + (f'gpu_memory_limit = "{limit}GiB"\n' if limit else ""))
    project = f"{OUT}/project-{ARM}-{limit}"; shutil.rmtree(project, ignore_errors=True); os.chdir(OUT); made = subprocess.run(["cozy", "new", "--unencrypted", "--no-open", project], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if made.returncode or not os.path.isdir(project): sys.exit(f"no new project: {(made.stdout + made.stderr)[-400:]}")
    os.chdir(project)
def cozy(*args): return subprocess.run(["cozy", "run", *args], capture_output=True, text=True, stdin=subprocess.DEVNULL)
def logs(): return re.sub(r"\x1b\[[0-9;]*m", "", "".join(open(f, errors="replace").read() for f in sorted(glob.glob(f"{HOME}/.cozy/machine/**/stderr.log", recursive=True))))
def run(name, *args):
    o = f"{OUT}/{ARM}-{name}"; before = len(logs()); began = time.time(); r = cozy(*args, "-o", o, "--on", "local", "--json", "--full", "-y"); took = time.time() - began
    open(f"{o}.jsonl", "w").write(r.stdout + r.stderr); rec = {}
    if i := re.search(r"run-[0-9a-f]{24}", r.stdout):
        shown = cozy("show", i[0], "--json", "--full").stdout; open(f"{o}.show.json", "w").write(shown)
        try: rec = json.loads(shown)
        except ValueError: pass
    said = logs()[before:]; open(f"{o}.log", "w").write(said); ok = r.returncode == 0 and rec.get("status") == "completed"
    why = "" if ok else json.dumps(rec.get("reason") or rec.get("result") or (r.stdout + r.stderr)[-700:])
    files = [hashlib.sha256(open(f, "rb").read()).hexdigest()[:12] for f in sorted(glob.glob(f"{o}/**/*", recursive=True)) if os.path.isfile(f)]
    row = dict(ok=ok, ms=rec.get("execution_ms"), s=round(took, 1), files=files, peak=(((rec.get("measurements") or {}).get("memory") or {}).get("peak_allocated_bytes") or 0) >> 20, refused="smaller references" in why, left=len(re.findall("weights left the card, as", said)), tried="plan ladder tier" in why + said, **{k: float(m[-1]) for k in ("prefix_ms", "denoise_ms") if (m := re.findall(rf"\b{k}=\"?([0-9.]+)", said))})
    say(f"{ARM}, {name}: {'done' if ok else 'REFUSED before it starts' if row['refused'] and not row['tried'] else 'ENDED'}, {row['ms']} ms, {row['s']} s in all, peak {row['peak']} MiB, the pass {row.get('prefix_ms')} ms, the steps {row.get('denoise_ms')} ms" + f", weights left for live state {row['left']}x" * FIX, *files, why[:600])
    held(name, row["peak"])
    if ok and ((rec.get("memo") or {}).get("memoized") or not row["ms"] or not files): sys.exit("answered from memory, or without a time or a file: this measures nothing")
    return row
def edit(name, refs, seed, tool="qwen-image-2/image", megapixels=4, *more):
    keys = [dict(key="a", type="image", role="edit"), dict(key="b", type="image")][:refs]; words = ["The same lighthouse in thick fog, at night, its light on.", "The lighthouse in <a> in the light and weather of <b>, at night."][refs - 1]
    return run(name, tool, *more, "prompt:=" + json.dumps(dict(text=words, references=keys)), *[a for i in range(refs) for a in ("--file", f"prompt.references.{i}.file={PICTURE}")], f"megapixels={megapixels}", f"seed={seed}")
QWEN = ("--lane", "int8", "--no-enhance", "turbo:=true"); rows, wrong = {}, []
for refs in [n for n, case in ((1, "one"), (2, "two")) if case in CASES]:
    for limit in LIMITS:
        fresh(limit)
        if refs == 2 and not limit and CARD < 25:
            for seed in range(3): rows[f"two-2mp-{seed}"] = edit(f"two-2mp-{seed}", 2, 40 + seed, "qwen-image-2/image", 2, *QWEN)
        for seed in (1, 2, 3) if limit in (0, 24) else (1,): rows[f"{limit or 'no'}-limit-{refs}-refs-{seed}"] = edit(f"{limit or 'no'}-limit-{refs}-refs-{seed}", refs, seed, "qwen-image-2/image", 4, *QWEN)
if "usual" in CASES:
    fresh(0)
    for seed in range(4): rows[f"usual-edit-1mp-{seed}"] = edit(f"usual-edit-1mp-{seed}", 1, 10 + seed, "qwen-image-2/image", 1, *QWEN)
    for seed in range(4): rows[f"usual-text-1mp-{seed}"] = run(f"usual-text-1mp-{seed}", "qwen-image-2/image", *QWEN, "prompt=A lighthouse on a cliff at dusk, photograph.", "megapixels=1", f"seed={20 + seed}")
    for seed in range(4): rows[f"usual-klein-{seed}"] = edit(f"usual-klein-{seed}", 1, 30 + seed, "flux.3-klein/image", 1, "prompt_drafting=false")
def film(name, size, seconds): # a slow pan over the picture
    if not os.path.exists(f"{OUT}/{name}"): w, h = size; subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", PICTURE, "-t", str(seconds), "-r", "24", "-vf", f"scale={w * 5 // 4}:-2,crop={w}:{h}:x='(iw-ow)*t/{seconds}':y='(ih-oh)/2'", "-c:v", "libx264", "-pix_fmt", "yuv420p", f"{OUT}/{name}"], check=True)
    return f"{OUT}/{name}"
if "tight" in CASES:
    for limit in (8, 6):
        fresh(limit)
        for seed in range(4): rows[f"tight-{limit}gib-{seed}"] = edit(f"tight-{limit}gib-{seed}", 1, 10 + seed, "qwen-image-2/image", 1, *QWEN)
if "vsr" in CASES:
    low = film("low.mp4", (480, 270), 3); fresh(0)
    for seed in range(4): rows[f"vsr-1080p-{seed}"] = run(f"vsr-1080p-{seed}", "relayvsr/upscale", "--file", f"video={low}", "resolution=1080p", f"seed={seed}")
if "h3" in CASES:
    plate = film("plate.mp4", (1344, 768), 7.5); fresh(0)
    rows["h3-edit-0"] = run("h3-edit-0", "minimax-h3/edit", "--lane", "int8", "--no-enhance", "--file", f"plate={plate}", "prompt=Heavy snow falls on the cliff and the lighthouse.", "quality=draft", "seed=1")
MINE = FOUND if BASE else f"{OUT}/{ARM}.json"; json.dump({**(json.load(open(MINE)) if os.path.exists(MINE) else {}), **rows}, open(MINE, "w"), indent=1)
want = rows if BASE else json.load(open(FOUND))
def group(name): return name.rsplit("-", 1)[0]
for name, row in rows.items():
    m = re.match(r"(\d+|no)-limit-(\d)", name); limit, refs = m.groups() if m else (None, None); whole = want.get(f"no-limit-{refs}-refs-{name[-1]}" if refs else name)
    if refs and whole and not whole["ok"]: whole = rows.get(f"no-limit-{refs}-refs-{name[-1]}")
    fits = FITS[(int(limit) if limit != "no" else 0, int(refs))] if refs else True
    if row["ok"] and whole and whole["ok"] and row["files"] != whole["files"]: wrong.append(f"{name}: ANOTHER FILE than without a limit or on the base")
    if FIX:
        fits = want[name]["ok"]; row["refused"], row["tried"] = not fits, False # it has to finish what the base finishes
        if row["ok"] and not fits: say(f"{name}: the base ended, #5852 finishes")
    if not BASE and fits and not row["ok"]: wrong.append(f"{name}: ended, and it fits")
    if not BASE and not fits and not (row["refused"] and not row["tried"]): wrong.append(f"{name}: can't fit, and wasn't refused before it started")
for g, what in [(g, w) for g in dict.fromkeys(map(group, rows)) for w in ("ms", "prefix_ms", "denoise_ms")]:
    mine, theirs = ([r[what] for n, r in t.items() if group(n) == g and r["ok"] and r.get(what)] for t in (rows, want))
    if len(mine) == len(theirs) == 1: say(f"{g}, {what}, one run: {theirs[0]} -> {mine[0]} ({mine[0] / theirs[0] - 1:+.1%})")
    if len(mine) > 2 and len(theirs) > 2:
        a, b = statistics.median(theirs[1:]), statistics.median(mine[1:]); peaks = [max(r["peak"] for n, r in t.items() if group(n) == g) for t in (want, rows)]
        say(f"{g}, {what}: middle {a} -> {b} ({b / a - 1:+.1%}), peak {peaks[0]} -> {peaks[1]} MiB")
        if what != "prefix_ms" and b > 1.03 * a: wrong.append(f"{g}, {what}: {b / a - 1:+.1%} slower")
if BASE: say("the base ended at", [n for n, r in rows.items() if not r["ok"]] or "no limit")
say("\n  ".join(wrong or ["nothing wrong"])); sys.exit(bool(wrong))
