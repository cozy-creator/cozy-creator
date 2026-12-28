"""rows.py <cozy> <folder> <arm> <part>[:<GiB>]…: the closed RC against the version that is out, one RTX 4090. Each row is written to rows.jsonl. Each part in a start of its own, with a project and an engine that know nothing of the others, so no result comes back from another build.
klein (from text, then with a picture), qwen4 (short), q30 (a chat of 30,000 tokens and its next questions), h3image, qwenimage, h3 (5 s): that model alone, several in a row, a new prompt each.
rounds: a question in a chat, a picture that Qwen4 words and Klein draws, a video of 5 s by H3, twice. tight: one of each where room is short. ltx: H3, then LTX 2.5, then the first picture of `klein` again. ideogram: an edit at 4 megapixels of a picture whose sides don't come out even. models, more: put the models on the disk."""
exec(open("/opt/room/room.py").read().split('\nsay(cozy("--version")')[0])
import hashlib, signal, struct
ROWS, GIB = [], None; KINDS = (".webp", ".png", ".jpg", ".avif", ".jxl", ".mp4", ".webm", ".mov")
def row(what, **k): k = dict(part=PART, what=what, **k); ROWS.append(k); open(OUT / "rows.jsonl", "a").write(json.dumps({"arm": ARM, **k}) + "\n"); say("ROW", json.dumps(k)); return k
def left(need): return END - time.time() > need
def sha(folder): return [hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in sorted(Path(folder).rglob("*")) if f.is_file() and f.suffix in KINDS]
def made(folder): return [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and f.suffix in KINDS]
def draws(what, target, words, seed, *more):
    global N; N += 1; to = OUT / f"pic-{N}"; before = runs(); a = time.time(); p = cozy("run", target, words if ":=" in words[:9] else f"prompt={words}", f"seed:={seed}", *more, "--on", "local", "--json", "-o", to); b = time.time(); why = "" if p.returncode == 0 else next(iter(re.findall(r'"message":"([^"]{0,300})', p.stdout + p.stderr)), (p.stdout + p.stderr)[-200:])
    new = [one(r["name"]) for k, r in runs().items() if k not in before]; w = next((r for r in new if "enhance" in r.get("target", "")), {}); d = next((r for r in new if "enhance" not in r.get("target", "")), {}); asked = [c for c in w.get("calls") or [] if not c.get("memoized")]
    (OUT / f"runs-{N}.json").write_text(json.dumps(new))
    return row(what, wall=round(b - a, 2), rewrite=(w.get("execution_ms") or 0) / 1000 or None, asked=len(asked) or None, drew=(d.get("execution_ms") or 0) / 1000, peak_mib=(((d.get("measurements") or {}).get("memory") or {}).get("peak_allocated_bytes") or 0) >> 20, sha=sha(to), prompt=hashlib.sha256(str((w.get("result") or {}).get("prompt")).encode()).hexdigest()[:8] if w else None, card=used(a, b), ram=ram(), why=why, kept=(p.returncode == 0 and not d.get("execution_ms")) or None, exit=p.returncode, state=d.get("status"))
def ram(): return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) >> 10
def walk(v, got):
    if isinstance(v, dict):
        if "timing" in v and "usage" in v and not got: got.update(v)
        for x in v.values(): walk(x, got)
    elif isinstance(v, list): [walk(x, got) for x in v]
def asks(what, chat, question, most=80):
    chat.append(dict(role="user", text=question)); f = OUT / "in.json"; f.write_text(json.dumps(dict(messages=chat, thinking=False, max_tokens=most, temperature=0))); a = time.time(); got = {}
    p = cozy("run", "_/qwen4/ask", "--on", "local", "--json", "--full", "-y", "--input", f); b = time.time(); [walk(v, got) for v in lines(p.stdout)]
    if not got: return row(what, failed=(p.stderr or p.stdout)[-300:])
    t, u = got["timing"], got["usage"]; words = (got.get("texts") or [got.get("text") or ""])[0]; chat.append(dict(role="assistant", text=words))
    return row(what, wall=round(b - a, 2), first=round((t.get("ttft_ms") or 0) / 1000, 2), per_s=round(1000 * (u["completion_tokens"] - 1) / max(t["decode_ms"], 1), 1), prompt=u["prompt_tokens"], cached=u["cached_tokens"], out=u["completion_tokens"], drafts={k: v for k, v in {**t, **u}.items() if 'draft' in k or 'accept' in k}, said=hashlib.sha256(words.encode()).hexdigest()[:8], card=used(a, b), ram=ram())
diary = lambda tokens, seed: "\n".join(f"Entry {seed}-{j:05}: {(seed + 3) * j * 7 % 90 + 10} boats, wind from the north, {j * 13 % 90 + 10} crates of fruit unloaded." for j in range(round(tokens / 32))) + "\n\nHow many boats does the last entry name? Answer in one short sentence."
NEXT = ["Which crate count comes up most? One sentence.", "Is there a day without boats? One sentence.", "What would you tell the harbour master? Two sentences.", "Write a short notice for the harbour's board from this. Three sentences."]
NEW = ["a glassblower turns a green bowl over the furnace", "a night train crosses a viaduct above a foggy valley", "an old gardener carries crates of quinces to a van", "a violinist tunes up in an empty swimming pool", "two divers mend a net beside a yellow submarine", "a cat sleeps on a warm printing press",
       "a girl flies a kite shaped like a carp over the dunes", "a cook lights a paper lantern in a narrow kitchen", "a horse waits at a level crossing in the rain", "a clockmaker holds a tiny brass wheel to the window"]
CLIPS = ["A potter in a sunlit studio pulls a tall clay vase upwards on a spinning wheel, wet hands, the camera circles slowly around the wheel.", "Two children in yellow raincoats race paper boats down a gutter after a storm, the camera glides along beside the boats.",
         "A barista pours steamed milk into a dark cup and draws a fern, close-up, steam rises, the camera moves in slowly."]
SCENES = ["A market square at noon seen from a balcony, striped awnings, a tiled fountain, photograph.", "A ferry leaves a small harbour in the evening, gulls behind it, long reflections, photograph.", "A workshop full of half-finished cellos, dust in the light, photograph.", "A snowed-in petrol station at night, one lamp on, photograph."]
REFS = ["A narrow alley with blue doors after rain, photograph.", "Portrait photograph of a fisherman with a red beard and an orange cap.", "Portrait photograph of a woman with a silver braid and a green coat, plain background.", "A wicker basket full of lemons on a stone step, photograph."]
def klein(what, words, seed, *more): return draws(what, "_/flux.3-klein/image", words, seed, "megapixels:=1", "aspect_ratio=1:1", *more)
CHANGES = ["The scene of <a>, but at night with a full moon.", "The scene of <a> in deep snow.", "The scene of <a>, everything made of folded paper."]
def edits(what, target, text, files, seed, size="megapixels:=1"):
    refs = [dict(key="abcd"[i], type="image", **({"role": "edit"} if i == 0 else {})) for i in range(len(files))]
    return draws(what, target, "prompt:=" + json.dumps(dict(text=text, references=refs)), seed, size, "--no-enhance", *[x for i, f in enumerate(files) for x in ("--file", f"prompt.references.{i}.file={f}")])
def video(what, clip, seed): return draws(what, "_/minimax-h3/generate", CLIPS[clip], seed, "duration_s:=5", "aspect_ratio=16:9", "turbo:=true", "--lane", "int8", "--no-enhance")
def pic(n): # the picture of a row; a plain one if that row failed, so that the rest is still asked for
    if got := made(OUT / f"pic-{n}"): return got[0]
    from PIL import Image; at = OUT / "plain.png"; Image.linear_gradient("L").resize((1024, 1024)).convert("RGB").save(at); return at
def hold(keep): # another program holds all but `keep` GiB of what the rental may use
    most = next(f.read_text().strip() for f in map(Path, ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")) if f.exists()); total = os.sysconf("SC_PHYS_PAGES") * 4096; most = min(int(most) if most.isdigit() else total, total); part = max(most - (keep << 30), 0) // 8
    code = f"import time; b=bytearray({part}); b[::4096]=bytes([1])*len(range(0,{part},4096)); print(1,flush=True); time.sleep(7200)"; got = [subprocess.Popen(["python3", "-I", "-c", code], stdout=subprocess.PIPE) for _ in range(8)]
    if [p.stdout.readline() for p in got] != [b"1\n"] * 8: sys.exit("the RAM isn't held")
    say(f"another program holds {8 * part >> 30} of {most >> 30} GiB"); return got
N, PART = 0, ""; say(cozy("--version").stdout.strip(), f"{END - time.time():.0f} s left"); NEWP = json.loads(cozy("new", P, "--unencrypted", "--no-open", "--json", cwd=OUT).stdout or "{}"); cozy("machine", "use", "local"); began = time.time()
for PART in PARTS:
    what, _, gib = PART.partition(":")
    if what == "models":
        def gets(m): p = cozy("model", "install", *m.split(), "--on", "local", "-y"); say("model", m, p.returncode, p.stdout[-120:].replace("\n", " "))
        got = [threading.Thread(target=gets, args=(m,)) for m in open("/opt/room/models").read().splitlines()]; [t.start() for t in got]; [t.join() for t in got]
        # What else each of them takes by itself on this card comes with a first run.
        asks("first qwen4", [], "Say good morning."); klein("first klein", NEW[0], 1, "--no-enhance"); draws("first h3-image", "_/minimax-h3-image/generate", SCENES[0], 1, "megapixels:=4", "aspect_ratio=1:1", "--no-enhance"); draws("first qwen-image", "_/qwen-image-2/image", SCENES[0], 1, "megapixels:=1", "--no-enhance")
        say(subprocess.run("df -h ~ | tail -1; free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.replace("\n", " | ")); continue
    if gib != GIB and (gib or GIB): cozy("machine", "update", "local", "--gpu-memory-limit", f"{gib}GiB" if gib else "off", "-y"); GIB = gib; time.sleep(1)
    # Each of these four in a start of its own, so nothing else was ever on the card. A new prompt each time, so the text encoder is needed again.
    if what == "klein":
        for i in range(4): left(20) and klein(f"klein {i}", NEW[i] + ", watercolour", 40 + i, "--no-enhance")
        for i in range(3): left(20) and edits(f"klein with a picture {i}", "_/flux.3-klein/image", CHANGES[i], [pic(i + 1)], 45 + i)
    if what == "qwenimage":
        for i in range(3): left(30) and draws(f"qwen-image {i}", "_/qwen-image-2/image", SCENES[i], 55 + i, "megapixels:=1", "aspect_ratio=1:1", "--no-enhance")
        for i in range(2): left(30) and edits(f"qwen-image with a picture {i}", "_/qwen-image-2/image", CHANGES[i], [pic(i + 1)], 58 + i)
    if what == "q30":
        chat = []; asks("a chat of 30,000 is read", chat, diary(33000, 7))
        for i in range(4): left(20) and asks(f"question {i}", chat, NEXT[i], 200)
    if what == "rounds":
        chat = []
        for i in range(2):
            if not left(90): say("!! no time for round", i); break
            a = time.time(); asks(f"round {i} chat", chat, diary(8000, 5) if not chat else NEXT[i - 1]); klein(f"round {i} klein", NEW[4 + i], 70 + i); video(f"round {i} h3 video", 1 + i, 80 + i); row(f"round {i} all", wall=round(time.time() - a, 2))
        asks("the chat after all", chat, NEXT[2])
    if what == "tight":
        chat = []; asks("tight chat", chat, diary(8000, 9)); klein("tight klein", NEW[6], 110, "--no-enhance"); one_pic = [pic(N)]
        if one_pic: edits("tight klein with a picture", "_/flux.3-klein/image", CHANGES[0], one_pic[:1], 111)
        draws("tight h3-image", "_/minimax-h3-image/generate", SCENES[3], 112, "megapixels:=4", "aspect_ratio=1:1", "--no-enhance")
        if one_pic: edits("tight qwen-image with two pictures", "_/qwen-image-2/image", "The scene of <a> in the light and colours of <b>.", [one_pic[0], one_pic[0]], 113)
        asks("tight chat goes on", chat, NEXT[0])
    if what in ("ltx", "more"):
        if what == "ltx": video("h3 before ltx", 0, 30)
        draws("ltx 2.5", "ltx-2.5/generate", "A lighthouse keeper climbs a spiral staircase with a lantern, his steps echo.", 755, "duration_s:=5", "--lane", "int8", "--no-enhance")
        klein("klein 0 after ltx", NEW[0] + ", watercolour", 40, "--no-enhance")
    if what in ("ideogram", "more"):
        draws("the source", "_/qwen-image-2/image", SCENES[0], 90, "megapixels:=4", "aspect_ratio=1:1", "--no-enhance"); from PIL import Image
        for i, size in enumerate([(2524, 1683)] if what == "more" else [(2524, 1683), (1700, 2392)]):
            p = Image.open(pic(N - i)).convert("RGB"); w, h = p.size; k = min(w / size[0], h / size[1]); at = OUT / f"source-{i}.png"; p.crop((0, 0, round(size[0] * k), round(size[1] * k))).resize(size, Image.LANCZOS).save(at)
            edits(f"ideogram edit {i}", "_/ideogram-4-6/image", "The scene of <a> at dusk, the lamps are lit.", [at], 91 + i, "megapixels:=4")
    if what == "qwen4":
        for i in range(5): left(20) and asks(f"qwen4 {i}", [], f"Describe {NEW[i]} for a painter, in some 200 words.", 260)
    if what == "h3":
        for i in range(3): left(75) and draws(f"h3 video {i}", "_/minimax-h3/generate", CLIPS[i], 30 + i, "duration_s:=5", "aspect_ratio=16:9", "turbo:=true", "--lane", "int8", "--no-enhance")
    if what == "h3image":
        for i in range(3): left(45) and draws(f"h3-image {i}", "_/minimax-h3-image/generate", SCENES[i], 50 + i, "megapixels:=4", "aspect_ratio=1:1", "--no-enhance")
    if what == "turns":
        chat = []
        for i in range(4):
            if not left(60): say("!! no time for round", i); break
            a = time.time(); asks(f"round {i} chat", chat, diary(2000, 5) if not chat else NEXT[i - 1]); klein(f"round {i} klein", NEW[i], 70 + i); draws(f"round {i} h3-image", "_/minimax-h3-image/generate", SCENES[i], 90 + i, "megapixels:=4", "aspect_ratio=1:1", "--no-enhance"); row(f"round {i} all", wall=round(time.time() - a, 2))
    if what == "chat":
        chat = []; asks("the chat is read", chat, diary(32000, 7))
        for i in range(2): left(40) and (klein(f"picture {i}", NEW[6 + i], 120 + i, "--no-enhance"), asks(f"question {i}", chat, NEXT[i]))
    if what == "edit":
        held = hold(31)
        try:
            chat = []; asks("a question first", chat, diary(8000, 3)); refs = [klein(f"reference {i}", w, 140 + i, "--no-enhance") and made(OUT / f"pic-{N}")[0] for i, w in enumerate(REFS)]
            words = "prompt:=" + json.dumps(dict(text="In the alley of <a>, the fisherman of <b> hands the basket of <d> to the woman of <c>, morning light.", references=[dict(key=k, type="image", **({"role": "edit"} if k == "a" else {})) for k in "abcd"])); files = [x for i, f in enumerate(refs) for x in ("--file", f"prompt.references.{i}.file={f}")]
            for i in range(2): left(60) and (asks(f"question {i}", chat, NEXT[i]), draws(f"edit {i}", "_/qwen-image-2/image", words, 160 + i, "megapixels:=1", "--no-enhance", *files))
            asks("question 2", chat, NEXT[2]); say("the other program lives:", all(p.poll() is None for p in held))
        finally: [p.kill() for p in held]
    if what == "raw":
        for i, w in enumerate(NEW): left(20) and draws(f"open {i}", "_/flux.3-klein/image", w, 180 + i, "megapixels:=1")
        if os.path.exists("/tmp/trial-raw.txt"): print(open("/tmp/trial-raw.txt").read()[-60000:])
    if what == "box": # the way a box in the canvas asks: settings it leaves open are asked for as JSON
        import urllib.request, urllib.error, uuid
        who = json.loads(next((HOME / ".cozy").rglob("calcifer.lock.holder")).read_text()); ID = NEWP.get("id") or (NEWP.get("project") or {}).get("id"); (OUT / "box.json").write_text(json.dumps({f"box{i}": {"kind": "image", "rewriter": "qwen4", "flux.3-klein/image": {"prompt": w}} for i, w in enumerate(NEW)})); say("box:", cozy("apply", "-f", OUT / "box.json", "--json").returncode)
        try: os.remove("/tmp/trial-raw.txt")
        except OSError: pass
        for i in range(len(NEW)):
            r = urllib.request.Request(f"http://{who['address']}/v1/projects/{ID}/assets/box{i}/enhance", json.dumps({"speculative": False, "force": True, "on": ["local"]}).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {who['token']}", "Idempotency-Key": str(uuid.uuid4())}, method="POST"); a = time.time()
            try: got = json.loads(urllib.request.urlopen(r, timeout=60).read())
            except urllib.error.HTTPError as e: got = {"error": f"{e.code} {e.read()[:300]}"}
            row(f"box {i}", wall=round(time.time() - a, 2), status=got.get("status"), error=got.get("error"), params=got.get("params"))
        if os.path.exists("/tmp/trial-raw.txt"): print(open("/tmp/trial-raw.txt").read()[-90000:])
seen = told(began, LINES + "|idle models|leaves the card|dropped|stage timings|tile_batch|tiles at a time|make way|pressure relief"); (OUT / "told.txt").write_text("\n".join(f"{a - began:8.2f} {l}" for a, l in seen)); (OUT / "all.txt").write_text("\n".join(f"{a - began:8.3f} {l}" for a, l in told(began, "INFO|WARN|DEBUG"))); (OUT / "card.json").write_text(json.dumps([(round(a - began, 2), m) for a, m in CARD])); say(len(seen), "lines of the logs; errors:", [l[:200] for _, l in seen if re.search("panicked|ERROR", l)][:6])
