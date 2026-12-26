#!/usr/bin/env python3
"""lone.py <out> <build> <round> [--bound seconds]: does a question with nothing else on the card take longer than before? (cl-1607)
As the user whose Cozy it is, with that build first in PATH and its machine's folder new (card.sh's `use`). A new project with five
chat boxes, each asked once with a prompt of the same length in the real page: the first brings Qwen4 onto the card (cold), the
others find it there (warm). The engine only starts when something needs it, so one word is asked and the card emptied again
before the first question: on 25 December the head's question was what started it, which alone took 0.7 s. Emptying the card also
stops loading ahead, for both builds.
lone.py <out> <build> behind <video>: a question asked while SeedVR2 enlarges that video to 1080p in a box of the same project (cr-586). Is it answered at
all? A second tab has the enlargement in Focus: `tile` is each of its states, with a picture of each, `left` the first time left said in each stage.
lone.py <out> judge: both builds beside each other. The limit is 3% later. `yes` and `slower` only if 19 of 20 redraws of the rounds say so,
else `again`: more rounds, not a wider limit. lone.py <folder of room.py> pairs: room.py's records and files of both builds, over every pass so far."""
import glob, hashlib, json, os, random, re, statistics, subprocess, sys, time
from pathlib import Path
OUT, BUILD = Path(sys.argv[1]).resolve(), sys.argv[2]; BASE, HEAD = "asked-base", "asked"; OUT.mkdir(parents=True, exist_ok=True)
if BUILD == "judge":
    rows = [json.loads(l) for l in open(OUT / "lone.jsonl")]; rules, LIMIT, dice = [], 0.03, random.Random(1607)
    print("| | | first word, s: median (each) | on the page before the run is there, ms | until it starts, ms | until its first token, ms | whole, s | tokens read |\n|---|---|---|---|---|---|---|---|")
    for kind in ("cold", "warm"):
        of = {b: [r for r in rows if r["build"] == b and r["kind"] == kind and r["first"]] for b in (BASE, HEAD)}; mid = lambda b, k: statistics.median(r[k] for r in of[b])
        if not all(of.values()): sys.exit(f"no answers: {kind}")
        for b in of: print(f"| {kind} | {b} | **{mid(b, 'first'):.2f}** ({', '.join(format(r['first'], '.2f') for r in of[b])}) | {mid(b, 'sent'):.0f} | {mid(b, 'waited'):.0f} | {mid(b, 'ttft'):.0f} | {mid(b, 'whole'):.2f} | {sorted({r['tokens'] for r in of[b]})} |")
        def more(rounds): return statistics.median(x for n in rounds for x in of[HEAD, n]) / statistics.median(x for n in rounds for x in of[BASE, n]) - 1
        of = {(b, n): [r["first"] for r in of[b] if r["round"] == n] for b in (BASE, HEAD) for n in {r["round"] for r in rows}}; both = sorted(n for n in {n for _, n in of} if of[BASE, n] and of[HEAD, n])
        drawn = sorted(more(dice.choices(both, k=len(both))) for _ in range(4000)); low, high = drawn[200], drawn[3800]; rules.append("yes" if high <= LIMIT else "slower" if low > LIMIT else "again")
        print(f"\n{kind}: the first word comes {more(both):+.1%} later than before, in 9 of 10 redraws of {len(both)} rounds between {low:+.1%} and {high:+.1%}: {rules[-1]}\n")
    print("RULE: " + ("slower" if "slower" in rules else "again" if "again" in rules else "yes")); sys.exit()
if BUILD == "pairs": # after each pass; the second of two alike is the warm one, and its median over all passes counts
    recs, kept, bad, slower = {Path(f).name.removesuffix(".show.json"): json.load(open(f)) for f in glob.glob(f"{OUT}/asked*.show.json")}, OUT / "passes.jsonl", 0, 0
    with open(kept, "a") as out:
        for name, r in sorted(recs.items()):
            r = r.get("run", r); m = (r.get("measurements") or {}).get("memory") or {}; files = [f for f in glob.glob(f"{OUT}/{name}/**/*", recursive=True) if f.endswith((".png", ".webp", ".jpg", ".mp4"))]
            out.write(json.dumps(dict(name=name, ms=r.get("execution_ms"), mib=(m.get("peak_allocated_bytes") or 0) >> 20, file=hashlib.sha256(open(files[0], "rb").read()).hexdigest()[:12] if files else None)) + "\n")
    of = {}
    for l in open(kept): r = json.loads(l); of.setdefault(r["name"], []).append(r)
    print("| | ms before | ms now | | MiB before | MiB now | file |\n|---|---|---|---|---|---|---|")
    for name in sorted(n for n in of if n.startswith(BASE + "-")):
        before, now = of[name], of.get(HEAD + name.removeprefix(BASE), []); a, b = ([r["ms"] for r in x if r["ms"]] for x in (before, now))
        if not a or not b: print(f"| {name.removeprefix(BASE + '-')} | {a} | {b} | A RUN IS MISSING | | | |"); bad += 1; continue
        slow, m, n = statistics.median(b) / statistics.median(a) - 1, max(r["mib"] for r in before), max(r["mib"] for r in now); files = [{r["file"] for r in x} for x in (before, now)]
        said = [w for w, is_so in (("NO FILE", None in files[0] | files[1]), ("SLOWER", name.endswith("-2") and slow > 0.03), ("MORE MEMORY", n > m + 100), ("another file: look", files[0] != files[1])) if is_so]; bad += bool(said); slower += "SLOWER" in said
        print(f"| {name.removeprefix(BASE + '-')} | {a} | {b} | {slow:+.1%} | {m} | {n} | {'the same' if files[0] == files[1] else files} {', '.join(said)} |")
    print("RULE: " + ("slower" if slower else "look" if bad else "yes")); sys.exit()

from playwright.sync_api import sync_playwright
BEHIND = Path(sys.argv[4]).resolve() if sys.argv[3] == "behind" else None; N, ASKED = (0, range(1, 2)) if BEHIND else (int(sys.argv[3]), range(1, 6))
BOUND = float(sys.argv[sys.argv.index("--bound") + 1]) if "--bound" in sys.argv else 1200 if BEHIND else 120; WORK = OUT / f"{BUILD}-{sys.argv[3]}"
def cozy(*a, cwd=None, most=600): return subprocess.run(["timeout", str(most), "cozy", *a], cwd=cwd or OUT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
def lines(text):
    for l in text.splitlines():
        try: yield json.loads(l)
        except ValueError: pass
p = cozy("new", str(WORK), "--unencrypted", "--no-open", "--json"); assert p.returncode == 0, p.stderr[-600:]
boxes = {f"chat{i}": {"kind": "text", "qwen4/write": {"prompt": ""}} for i in ASKED}
if BEHIND: boxes |= {"small": {"kind": "video", "takes": [{"file": str(BEHIND)}]}, "big": {"kind": "video", "seedvr2/upscale": {"video": "<small>", "resolution": "1080p", "seed": 607}}}
(WORK / "boxes.yaml").write_text(json.dumps(boxes)); p = cozy("apply", "-f", "boxes.yaml", cwd=WORK); assert p.returncode == 0, p.stderr[-600:]
url = next(lines(cozy("open", "--json", cwd=WORK).stdout)); url = url.get("url") or url["project"]["url"]
p = cozy("run", "qwen4/ask", "--on", "local", 'messages:=[{"role":"user","text":"Say hello."}]', "max_tokens=1", cwd=WORK, most=min(600, 3 * BOUND)); e = cozy("machine", "evict", "local", "-y"); time.sleep(2)
try: left = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except OSError: left = "?"
print(time.strftime("%H:%M:%S", time.gmtime()), BUILD, N, f"the engine has answered once and is empty again, {left} on the card" if p.returncode == e.returncode == 0 else f"NOT READY: {(str(p.returncode) + p.stderr + e.stderr)[-400:]}", flush=True)
TURN = """() => { const turn = [...document.querySelectorAll('section.focus-viewport .chat .chat-turn')].at(-1); if (!turn) return null; const text = (s) => [...turn.querySelectorAll(s)].map((e) => e.innerText.trim()).filter(Boolean).join(' | ')
  return [text('.chat-answer .md'), text('.run-face .face-words'), text('.chat-note, .chat-failed'), turn.hasAttribute('data-writing')] }"""
def newest(): return next(lines(cozy("run", "ls", "--limit", "1", "--json", cwd=WORK).stdout), {}).get("runs") or [{}]
if BEHIND: # asked once it's encoding; nothing can pause SeedVR2, so the answer comes after it
    log, was = OUT / "behind.jsonl", newest()[0].get("number"); p = cozy("render", "big", "--no-enhance", "--on", "local", "--detach", "--json", cwd=WORK); began = time.time()
    while (number := newest()[0].get("number")) == was and time.time() - began < min(60, BOUND): time.sleep(0.3)
    if number == was: number = 0; print("NO ENLARGEMENT:", (p.stdout + p.stderr)[-600:], flush=True)
    big = subprocess.Popen(["cozy", "run", "watch", str(number), "--json"], cwd=WORK, stdin=subprocess.DEVNULL, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    while big.poll() is None and "vae encode" not in log.read_text().lower() and time.time() - began < min(600, 3 * BOUND): time.sleep(0.5)
READY, AT = "() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", "(box) => { const at = document.querySelector('.canvas-root').canvasInspection; at.idle(); return at.pointFor(box, 'body') }"
def focus(p, box):
    p.goto(url); p.wait_for_function(READY, timeout=60000); p.keyboard.press("Shift+Digit1"); p.wait_for_timeout(700); at = p.wait_for_function(AT, arg=box, timeout=30000).json_value(); p.mouse.dblclick(at["x"], at["y"]); p.locator("section.focus-viewport").wait_for(timeout=20000)
TILE = "() => [...document.querySelectorAll('section.focus-viewport .take-now, section.focus-viewport .run-face')].map((e) => e.innerText.trim().replace(/\\n+/g, ' ')).filter(Boolean).join(' | ')"
ended = None
with sync_playwright() as pw:
    b = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    tile, side = [], b.new_page(viewport=dict(width=1400, height=900)) if BEHIND else None
    if side: focus(side, "big")
    for i in ASKED:
        p, bad = b.new_page(viewport=dict(width=1400, height=900)), []; p.on("console", lambda m: m.type == "error" and bad.append(m.text[:300])); focus(p, f"chat{i}")
        box = p.locator("section.focus-viewport .chat").get_by_role("textbox", name="Message"); box.wait_for(timeout=20000); box.click()
        p.keyboard.insert_text(f"In two sentences: why does snow squeak under a boot when it is very cold? ({'b' if BUILD == BASE else 'h'} {N:02} {i})"); p.wait_for_timeout(1500)
        t, first, shown, now = time.time(), None, [], None; p.keyboard.press("Enter")
        while time.time() - t < BOUND:
            now = p.evaluate(TURN); s = round(time.time() - t, 2)
            if now and any(now[1:3]) and (not shown or shown[-1][1:] != now[1:3]): shown.append([s, *now[1:3]])
            if now and now[0] and first is None: first = s
            if now and now[0] and not now[3]: break
            said = side.evaluate(TILE) if side else ""
            if said and (not tile or re.sub(r"\d+", "", tile[-1][1]) != re.sub(r"\d+", "", said)): tile.append([s, said]); side.screenshot(path=str(OUT / f"tile-{len(tile):02}.png"))
            elif said: tile[-1][2:] = [said]
            if BEHIND and big.poll() is not None:
                ended = ended or time.time()
                if first is None and time.time() - ended > 120: break
            time.sleep(0.02)
        r = dict(build=BUILD, round=N, kind="behind" if BEHIND else "cold" if i == 1 else "warm", first=first, whole=round(time.time() - t, 2), shown=shown, words=(now or [""])[0][:300], page_errors=bad); time.sleep(0.5)
        runs = newest()
        if runs[0]:
            v = json.loads(cozy("run", "show", str(runs[0]["number"]), "--full", "--json", cwd=WORK).stdout); v = v.get("run", v); q = (v.get("result") or {}).get("timing") or {}
            r.update(sent=v["created_at_ms"] - t * 1000, waited=(v.get("started_at_ms") or 0) - v["created_at_ms"], ttft=q.get("ttft_ms"), decode=q.get("decode_ms"), tokens=q.get("prefill_tokens"), loaded=q.get("pinned_uploaded_bytes"), engine=((v.get("measurements") or {}).get("software") or {}).get("engine_commit"))
        if BEHIND:
            if first is None: big.terminate()
            big.wait(); v = json.loads(cozy("run", "show", str(number), "--json", cwd=WORK).stdout or "{}"); left = {}
            for l in lines(log.read_text()):
                q = l.get("progress") or (l.get("run") or {}).get("progress") or {}; q.get("eta_s") is not None and left.setdefault(q.get("stage"), q["eta_s"])
            r.update(enlarged=v.get("run", v).get("status") == "completed", enlarged_after=ended and round(ended - t, 2), tile=tile, left=left); p.screenshot(path=str(OUT / "behind.png"))
            print(json.dumps(r), flush=True); print("RULE:", "yes" if first and r["enlarged"] else "NO ANSWER" if not first else "NOT ENLARGED", flush=True)
        open(OUT / ("behind-asked.jsonl" if BEHIND else "lone.jsonl"), "a").write(json.dumps(r) + "\n"); print("  ", r["kind"], f"first word {first} s, whole {r['whole']} s, {r.get('tokens')} tokens read, {(r.get('loaded') or 0) >> 20} MiB loaded, engine {str(r.get('engine'))[:10]}", bad[:2] or "", flush=True)
        if not first: p.screenshot(path=str(OUT / f"{BUILD}-{N}-{i}.png")); print("   NO ANSWER:", shown[-3:], flush=True)
        p.close()
    b.close()
