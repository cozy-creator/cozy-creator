#!/usr/bin/env python3
"""cl-1607 on a card: a question in a chat box while an H3 video renders. As user `prio` (setup.sh), nothing else on the card:

  python3 -I card.py <bins> <out> ["base=klein,answer,cold,warm,step head=answer,cold,warm,step,step2,decode,upscale timed=warm,step"]

<bins>/<arm>/cozy: `base` is the release branch the PR is on, `head` the PR, `timed` the PR with timestamps for the stages (stages.py).
Each arm starts anew in the same project, with a box of its own for each part, all of the same words and seed:
  klein        one FLUX.3 Klein picture, 1 megapixel
  answer       a question with nothing else on the card
  cold, warm   the video
  step         the video, and a question typed into the chat box once its third step is done
  cancel       as `step`, and the video canceled with its box's button once it says that it's paused (cl-1707)
  decode       the video, and a question once it decodes: it can't pause any more
  upscale      SeedVR2 on the first video, and a question meanwhile
  rewrite      the video, and in its fourth step the prompt of another video box rewritten by Qwen4, as "Rewrite again" does (Paul, 25 December: from
               H3 on the card to Qwen4, its rewrite, and back to the video is what matters). pause.py reads the stages from the logs
With `--here` it runs once for each build, with the Cozy that's first in PATH (card.sh's `use`, <bins> isn't read), in a project of its own, and leaves it
running; so does again.sh's part `step`, for asked-base, asked and asked-timed (the head with the timestamps of stages.py). Once the first two are there it says whether the limits hold, set before: with the head the
first word comes at most 5 s after the end of the step that ran (3.4 and 3.6 s in the first session; on the base 32.8, after the whole video); every
video is the same file; at most 100 MiB more on the card than the base's most; nothing fails.
What the chat and the video's own box show, the video's steps, the most memory used on the card and the file's sha256 go to
<out>/results.jsonl; pictures of the page, the videos, the logs and the libraries the engine had open beside it."""
import hashlib, json, os, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright

args = sys.argv[1:]
def value(flag, other): return args[args.index(flag) + 1] if flag in args else other
BINS, OUT = Path(args[0]).resolve(), Path(args[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
HERE = "--here" in args; HOME, WORK, COZY = Path.home(), Path.home() / "w/pause", shutil.which("cozy") if HERE else str(Path.home() / "bin/cozy")
VIDEO, CHAT, UPSCALE, PICTURE = (value(f, d) for f, d in (("--video", "minimax-h3/generate"), ("--chat", "qwen4/write"), ("--upscale", "seedvr2/upscale"), ("--picture", "flux.3-klein/image")))
BOUND = float(value("--bound", "420")) # how long a question or a wait may take: short, to try this script where there is no card
ARMS = [(a, p.split(",")) for a, p in (x.split("=") for x in (args[2] if len(args) > 2 and "=" in args[2] else "base=klein,answer,cold,warm,step head=answer,cold,warm,step,step2,decode,upscale timed=warm,step").split())]
kind = lambda part: part.rstrip("0123456789")
SENTENCES = ("An old fisherman mends his net on the pier at dawn, and his dog waits beside him.", "A baker opens the shop at five in the morning and carries the first loaves to the window.", "Two children race their bicycles down a wet street, and one of them loses a shoe.") # each once: the engine keeps the answer to the same one
idea = lambda part: "idea" + part.removeprefix("rewrite")
def boxes(arm, parts):
    """As JSON, which is YAML too. The upscale reads the first video."""
    shot = {"prompt": "A red fox trots along a snowy ridge at sunrise, breath steaming, powder kicked up behind it. The camera tracks beside it at a steady pace. Wind and soft footsteps.", "aspect_ratio": "16:9", "duration_s": 5, "seed": 607}
    out = {f"{part}_{arm}": {"kind": "video", "rewriter": "off", VIDEO: shot} for part in parts if part not in ("upscale", "klein", "answer")}
    if "upscale" in parts: out[f"upscale_{arm}"] = {"kind": "video", UPSCALE: {"video": f"<cold_{arm}>", "resolution": "1080p", "seed": 607}}
    for p in parts:
        if kind(p) == "rewrite": out[idea(p)] = {"kind": "video", "rewriter": "qwen4", VIDEO: {"prompt": SENTENCES[int(idea(p)[4:] or 1) - 1], "aspect_ratio": "16:9", "duration_s": 5}}
    if "klein" in parts: out[f"klein_{arm}"] = {"kind": "image", "rewriter": "off", PICTURE: {"prompt": "A hand-painted wooden sign on a harbour wall reads 'FRESH OYSTERS', two gulls on the wall beside it, late afternoon light, sharp photograph.", "aspect_ratio": "1:1", "megapixels": 1, "seed": 607}}
    return json.dumps(out | {"chat": {"kind": "text", CHAT: {"prompt": ""}}})
T0 = time.time()
def say(*x): print(f"{time.time() - T0:7.1f}", *x, flush=True)
def keep(**line):
    with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(line) + "\n")
def cozy(*x, cwd=None):
    p = subprocess.run([COZY, *map(str, x)], cwd=cwd or HOME, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p
def lines(text):
    for l in text.splitlines():
        try: yield json.loads(l)
        except ValueError: pass
def mine():
    me = os.getpid(); rows = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,comm="], capture_output=True, text=True).stdout.splitlines()
    return [int(r.split()[0]) for r in rows if r.split()[1] in ("cozy", "calcifer") and int(r.split()[0]) != me]
def stop():
    for how in (signal.SIGTERM, signal.SIGKILL):
        for pid in mine():
            try: os.kill(pid, how)
            except OSError: pass
        for _ in range(60):
            if not mine(): return
            time.sleep(0.25)
def logs(): return [p for p in (HOME / ".cozy").rglob("*") if p.is_file() and (".log" in p.name or p.parent.name == "logs")]
def use(arm, parts):
    global WORK, ID
    stop()
    if HERE: WORK = next(p for p in (OUT / f"project-{arm}-{n}" for n in range(1, 99)) if not p.exists())
    else: (HOME / "bin").mkdir(exist_ok=True); shutil.copy(BINS / arm / "cozy", COZY + ".new"); os.chmod(COZY + ".new", 0o755); os.replace(COZY + ".new", COZY)
    for p in logs(): p.write_bytes(b"")
    if not WORK.exists(): p = cozy("new", WORK, "--unencrypted", "--no-open", "--json"); assert p.returncode == 0, p.stderr[-900:] + p.stdout[-900:]
    (WORK / "boxes.yaml").write_text(boxes(arm, parts)); p = cozy("apply", "-f", "boxes.yaml", cwd=WORK); assert p.returncode == 0, p.stderr[-900:] + p.stdout[-900:]
    p = cozy("open", "--json", cwd=WORK); v = next(lines(p.stdout)); url = v.get("url") or v["project"]["url"]; ID = v.get("project_id") or (v.get("project") if isinstance(v.get("project"), str) else (v.get("project") or v).get("id")) or url.rsplit("/", 1)[1]
    say("==", arm, cozy("--version").stdout.strip(), url); return url

def newest():
    v = next(lines(cozy("run", "ls", "--limit", "20", "--json", cwd=WORK).stdout), {}); return max([r.get("number") or 0 for r in v.get("runs", [])] or [0])
def smi(ask): return subprocess.run(["nvidia-smi", f"--query-gpu={ask}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else ""
def ram():
    """MiB of the computer's memory: what Cozy's processes hold (anonymous and shared pages), and the whole container."""
    held = whole = 0
    for pid in mine():
        try: held += sum(int(n) for n in re.findall(r"Rss(?:Anon|Shmem):\s+(\d+)", open(f"/proc/{pid}/status").read()))
        except OSError: pass
    try: whole = sum(int(n) for n in re.findall(r"^(?:anon|shmem) (\d+)", open("/sys/fs/cgroup/memory.stat").read(), re.M))
    except OSError: pass
    return held >> 10, whole >> 20
class Peak(threading.Thread):
    """The memory in use on the card, by Cozy's processes and in the container, every 0.25 s."""
    def __init__(s): super().__init__(daemon=True); s.most, s.all = [0, 0, 0], []; s.start()
    def run(s):
        while True:
            v = smi("memory.used"); now = [int(v) if v.isdigit() else 0, *ram()]; s.most = [max(*x) for x in zip(s.most, now)]; s.all.append((round(time.time() - T0, 2), *now)); time.sleep(0.25)
def opened():
    """The kernel library and NVIDIA's libraries the engine has open, with what each file is."""
    libs = {l.split(None, 5)[5].strip() for pid in mine() for l in open(f"/proc/{pid}/maps") if re.search(r"/lib(strassen|cudnn|cublas|cufft|cuda|nv)[^/]*\.so", l)}
    keep(arm=ARM, part=PART, libraries={l: (hashlib.sha256(open(l, "rb").read()).hexdigest() if "strassen" in l else os.path.getsize(l)) if os.path.exists(l) else None for l in sorted(libs)})
class Render(threading.Thread):
    """`cozy render <box>` and its run watched: every stage and step with its time, and the file it made."""
    def __init__(s, box): super().__init__(daemon=True); s.box, s.seen, s.raw, s.file, s.end, s.why, s.ran, s.last = f"{box}_{ARM}", [], [], None, None, None, None, newest(); MEM.most = [0, 0, 0]; s.t = time.time(); s.start()
    def run(s):
        p = cozy("render", s.box, "--no-enhance", "--on", "local", "--detach", "--json", cwd=WORK); receipt = next(lines(p.stdout), {}); number = None
        if p.returncode: s.why = p.stderr[-600:]; s.end = 0; return
        while not number and time.time() - s.t < min(180, BOUND):
            number = newest(); number = number if number > s.last else None; number or time.sleep(0.2)
        if not number: s.why = f"no run: {json.dumps(receipt)[:600]}"; s.end = 0; return
        s.ran = number; p = subprocess.Popen([COZY, "run", "watch", str(number), "--json"], cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for l in p.stdout:
            at = round(time.time() - s.t, 2); s.raw.append((at, l[:3000]))
            for v in lines(l):
                run = v.get("run") if isinstance(v.get("run"), dict) else {}; q = v.get("progress") or run.get("progress") or {}
                now = (q.get("stage"), q.get("completed"), q.get("total"), v.get("reason") if v.get("type") == "run.waiting" else run.get("waiting"))
                if any(now) and (not s.seen or s.seen[-1][1:] != now): s.seen.append((at, *now))
                for item in run.get("output") or []:
                    if item.get("media_type", "").startswith(("video", "image")) and item.get("sha256"): s.file = item["sha256"]
                if run.get("status") in ("failed", "canceled"): s.why = run.get("reason")
        p.wait(); s.end = round(time.time() - s.t, 2); s.why = s.why or (p.stderr.read()[-600:] if p.returncode else None)
        (OUT / f"{ARM}-{PART}.jsonl").write_text("\n".join(json.dumps(x) for x in s.raw))
    def until(s, ready):
        while s.is_alive() and time.time() - s.t < BOUND and not any(ready(x) for x in s.seen): time.sleep(0.05)
        return s.is_alive()
STEP = lambda n: lambda x: x[1] and x[2] is not None and x[2] >= n and x[3] and x[3] <= 50 and re.search("render|denois|sampl", x[1], re.I)
DECODE = lambda x: x[1] and re.search("decod", x[1], re.I) and not re.search("prompt|text", x[1], re.I)

def went_on(faces):
    """Past the step it was paused at: right after the pause it says that step once more."""
    at = [(int(m[1]), "Paused" in face) for _, face in faces if (m := re.search(r"step (\d+) of", face))]
    return bool(at) and not at[-1][1] and at[-1][0] > max(n for n, paused in at if paused) if any(paused for _, paused in at) else False

class Chat:
    """The page itself: the chat box in Focus, and every state of its answer on the screen."""
    def __init__(s, pw, url):
        s.b = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); s.page = p = s.b.new_page(viewport=dict(width=1400, height=900)); s.n = 0
        s.bad = []; p.on("console", lambda m: m.type == "error" and s.bad.append(m.text[:300])); p.on("response", lambda r: r.status >= 500 and s.bad.append(f"{r.status} {r.url}"))
        p.goto(url); p.locator(".canvas-root").wait_for(timeout=60000); p.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=60000)
        s.url = url; s.focus(p, "chat")
        s.box = p.locator("section.focus-viewport .chat").get_by_role("textbox", name="Message"); s.box.wait_for()
    def focus(s, p, box):
        p.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()"); at = p.evaluate("(box) => document.querySelector('.canvas-root').canvasInspection.pointFor(box, 'body')", box); p.mouse.dblclick(at["x"], at["y"])
    def beside(s, box):
        """A tab of its own with the video's box in Focus, before it renders."""
        try:
            p = s.side = s.b.new_page(viewport=dict(width=1400, height=900)); p.goto(s.url); p.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000)
            s.focus(p, box); p.locator("section.focus-viewport").wait_for(timeout=10000)
        except Exception as e: say("no tab for the video:", str(e)[:300])
    def ask(s, words):
        """What it showed until the answer was whole, each with its time since Enter; `first`: the first word."""
        s.n += 1; p = s.page; s.box.click(); p.keyboard.insert_text(words); p.wait_for_timeout(200); before = p.evaluate("() => document.querySelectorAll('section.focus-viewport .chat .chat-turn').length")
        t = time.time(); p.keyboard.press("Enter"); shown, first, shots, theirs, s.canceled = [], None, 0, [], None
        def watch():
            face = s.side.evaluate("() => { const box = document.querySelector('section.focus-viewport'), face = box?.querySelector('.run-face')?.innerText.trim().replace(/\\n+/g, ' | '); return face && `${face} (dot: ${box.querySelector('.state-dot')?.title ?? 'none'})` }")
            if face and (not theirs or theirs[-1][1] != face):
                theirs.append((round(time.time() - t, 2), face)); re.search("paus|wait", face, re.I) and s.side.screenshot(path=str(OUT / f"{ARM}-{PART}-video.png"))
                if kind(PART) == "cancel" and "Paused" in face and not s.canceled: s.canceled = round(time.time() - t, 2); s.side.locator("section.focus-viewport .run-face .face-cancel").first.click(timeout=5000)
        while time.time() - t < BOUND:
            now = p.evaluate("""(before) => { const all = document.querySelectorAll('section.focus-viewport .chat .chat-turn'); if (all.length <= before) return null; const turn = all[all.length - 1]
              const text = (s) => [...turn.querySelectorAll(s)].map((e) => e.innerText.trim()).filter(Boolean).join(' | ')
              return [text('.chat-answer .md'), text('.run-face .face-where'), text('.run-face .face-words'), text('.chat-note, .chat-failed'), turn.hasAttribute('data-writing')] }""", before)
            watch()
            if now:
                answer, line = now[0], (now[1], now[2], now[3])
                if any(line) and (not shown or tuple(shown[-1][1:]) != line):
                    shown.append((round(time.time() - t, 2), *line))
                    if "to pause" in line[1] or "to finish" in line[1]: shots += 1; shots < 4 and p.screenshot(path=str(OUT / f"{ARM}-{PART}-{s.n}-{shots}.png"))
                if answer and first is None: first = round(time.time() - t, 2)
                if answer and not now[4]: break
            time.sleep(0.05)
        whole = round(time.time() - t, 2)
        # The video's box until it's at its next step again, where it said that it's paused (cl-1707).
        while not s.canceled and any("Paused" in face for _, face in theirs) and not went_on(theirs) and time.time() - t < whole + 90: watch(); time.sleep(0.05)
        if s.canceled: s.side.wait_for_timeout(1000); s.side.screenshot(path=str(OUT / f"{ARM}-{PART}-canceled.png"))
        s.side.close()
        p.screenshot(path=str(OUT / f"{ARM}-{PART}-{s.n}-answer.png")); return dict(kind="question", asked=round(t, 2), first=first, whole=whole, video_says=theirs, canceled=s.canceled, shown=shown, words=(now or [""])[0][:400])

    def rewrite(s):
        """The request the page's "Rewrite again" sends, from the page: when the words were there, how many, and what the card held meanwhile."""
        t, since = time.time(), len(MEM.all); s.page.set_default_timeout(1000 * BOUND)
        try: v = s.page.evaluate("""async ([path, most]) => { const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() }, body: JSON.stringify({ speculative: false, force: true }), signal: AbortSignal.timeout(most) }); return { http: r.status, ...(await r.json()) } }""", [f"/v1/projects/{ID}/assets/{idea(PART)}/enhance", 1000 * BOUND])
        except Exception as e: v = dict(note=str(e)[:600])
        s.side.close(); whole = round(time.time() - t, 2); words = v.get("prompt") or ""
        return dict(kind="rewrite", asked=round(t, 2), first=whole if words else None, whole=whole, said={k: x for k, x in v.items() if k != "prompt"}, count=len(words.split()), card=[m[:2] for m in MEM.all[since:]], shown=[], words=words)
def keep_logs():
    at = OUT / f"logs-{ARM}"; at.mkdir(exist_ok=True)
    for p in logs(): p.stat().st_size and shutil.copy(p, at / str(p.relative_to(HOME / ".cozy")).replace("/", "_"))
    (OUT / f"memory-{ARM}.json").write_text(json.dumps(MEM.all))
def whole(said):
    """The whole record of each run of this part; one that failed for memory ends the script here, with the logs kept."""
    last = newest()
    (OUT / f"{ARM}-{PART}-runs.json").write_text(cozy("run", "ls", "--limit", "0", "--full", "--json", cwd=WORK).stdout)
    for n in range(max(last - 1, 1), last + 1):
        (OUT / f"{ARM}-run-{n}.json").write_text(cozy("run", "show", n, "--full", "--json", cwd=WORK).stdout); text = (OUT / f"{ARM}-run-{n}.json").read_text()
        if not re.search("out.of.memory", text, re.I): continue
        failed = re.search(r'"status":\s*"failed"', text); say("OUT OF MEMORY" if failed else "memory ran short, and the run went on:", ARM, PART, "run", n, smi("memory.used"))
        if failed: (OUT / f"{ARM}-{PART}-machine.json").write_text(cozy("machine", "show", "local", "--full", "--json", cwd=WORK).stdout); keep_logs(); os._exit(3)
def record(render, asked=None):
    render.join(3 * BOUND); r = dict(arm=ARM, part=PART, box=render.box, run=render.ran, took=render.end, sha256=render.file, most_mib=dict(zip(("card", "cozy", "container"), MEM.most)), why=render.why, seen=render.seen, **({"asked_at": round(asked["asked"] - render.t, 2), "chat": asked} if asked else {})); keep(**r)
    say(ARM, PART, render.box, f"{render.end} s", str(render.file)[:16], f"{MEM.most} MiB (card, Cozy, container)", render.why or "", *([f"asked at {r['asked_at']} s, first word after {asked['first']} s,", asked["shown"]] if asked else [])); whole(r)
MEM = Peak()
say("the card:", smi("name,driver_version,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.current"))
QUESTION = "In two sentences: why does snow squeak under a boot when it is very cold? ({})"
with sync_playwright() as pw:
    for ARM, PARTS in ARMS:
        PART, url = "start", use(ARM, PARTS); chat = Chat(pw, url)
        for PART in PARTS:
            if PART == "answer":
                chat.beside("chat"); MEM.most = [0, 0, 0]; said = chat.ask(QUESTION.format(f"{ARM} {PART}")); keep(arm=ARM, part=PART, most_mib=dict(zip(("card", "cozy", "container"), MEM.most)), chat=said); opened()
                say(ARM, PART, f"first word after {said['first']} s, whole after {said['whole']} s", said["words"]); whole(said); continue
            if kind(PART) not in ("cold", "warm", "klein"): chat.beside(f"{PART}_{ARM}")
            r = Render(PART)
            if PART in ("cold", "warm", "klein"): record(r); opened(); continue
            ready = r.until(DECODE if kind(PART) == "decode" else STEP(3) if kind(PART) in ("step", "cancel", "rewrite") else lambda x: x[2] and x[0] > 3)
            if not ready and BOUND >= 60: say(ARM, PART, "ended before the question"); chat.side.close(); record(r); continue
            if kind(PART) == "rewrite": time.sleep(0.3)
            record(r, chat.rewrite() if kind(PART) == "rewrite" else chat.ask(QUESTION.format(f"{ARM} {PART}")))
        keep(arm=ARM, page_errors=chat.bad); say("page errors:", chat.bad[:5]); chat.b.close(); HERE or stop(); keep_logs(); MEM.all = []
# Every file beside the video nothing interrupted: the same bytes, else how far the frames are from it.
(OUT / "videos").mkdir(exist_ok=True); rows = [r for r in lines((OUT / "results.jsonl").read_text()) if r.get("sha256")]; at = {}
for p in WORK.rglob("*"):
    if p.suffix in (".mp4", ".png", ".webp", ".jpg") and p.is_file():
        shutil.copy(p, OUT / "videos" / ((WORK.name + "_" if HERE else "") + str(p.relative_to(WORK)).replace("/", "_")))
for q in (OUT / "videos").iterdir(): at[hashlib.sha256(q.read_bytes()).hexdigest()] = q
def file_of(r): return at.get(r["sha256"].removeprefix("sha256:")) or next((q for q in at.values() if r["box"] in q.name), None)
plain = {r["arm"]: r for r in rows if r["part"] == ("cold" if HERE else "warm")}
def beside(r, other):
    """`same file`, else how far r's frames are from the other's: `average:inf` is the same frames."""
    if not other: return None
    if r["sha256"] == other["sha256"]: return "same file"
    a, b = file_of(r), file_of(other)
    if not a or not b: return "no file"
    said = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(a), "-i", str(b), "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
    return next(iter(re.findall(r"average:\S+ min:\S+", said)), said[-300:])
for r in rows:
    if kind(r["part"]) in ("klein", "upscale"): continue
    line = dict(warm=beside(r, plain.get(r["arm"])), base_warm=beside(r, plain.get("asked-base" if HERE else "base"))); keep(compare=r["box"], file=str(file_of(r)), **line); say(r["box"], r["sha256"][:24], line)
if HERE and {"asked-base", "asked"} <= {r["arm"] for r in rows}:
    runs, wrong = [r for r in lines((OUT / "results.jsonl").read_text()) if "took" in r and kind(r["part"]) in ("cold", "step", "rewrite")], []
    print("| | | first word, s | after the end of the step that ran, s | video, s | card, MiB | file |\n|---|---|---|---|---|---|---|")
    for r in runs:
        chat = r.get("chat"); first = chat and chat["first"]; ended = next((x[0] for x in r["seen"] if chat and x[2] and x[2] >= 4 and x[0] >= r["asked_at"]), None)
        after = first and ended and round(r["asked_at"] + first - ended, 2); print(f"| {r['arm']} | {r['part']} | {first or '-'} | {after or '-'} | {r['took']} | {r['most_mib']['card']} | {(r['sha256'] or 'NONE').removeprefix('sha256:')[:12]} |")
        if not r["sha256"]: wrong.append(f"{r['arm']} {r['part']} made no video")
        if chat and not first: wrong.append(f"{r['arm']} {r['part']}: no answer")
        if r["arm"] == "asked" and kind(r["part"]) == "step" and after and after > 5: wrong.append(f"the first word came {after} s after the step")
    most = {a: max(r["most_mib"]["card"] for r in runs if r["arm"] == a and kind(r["part"]) != "rewrite") for a in ("asked-base", "asked")}
    if most["asked"] > most["asked-base"] + 100: wrong.append(f"{most['asked-base']} -> {most['asked']} MiB")
    if len({r["sha256"] for r in runs}) > 1: wrong.append("another file: look")
    print("RULE:", "; ".join(wrong) or "yes")
say("DONE")
