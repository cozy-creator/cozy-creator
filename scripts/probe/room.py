"""room.py <cozy> <folder> <arm> <part>...: what a new prompt costs when two models share a card (cr-571, entry 11).
way: five new prompts, each rewritten by Qwen4 and drawn by FLUX.3 Klein, one after the other. writer: five rewrites alone, Qwen4 already there. held: the same with a limit
that leaves Qwen4 about 13 GB. video: MiniMax H3, 5 s, and a question to Qwen4 while it runs. END: when it has to be over (Unix s)."""
import datetime, json, os, re, statistics as st, subprocess, sys, threading, time
from pathlib import Path
COZY, OUT, ARM, PARTS = os.path.abspath(sys.argv[1]), Path(sys.argv[2]).absolute(), sys.argv[3], sys.argv[4:]
T0, END, HOME = time.time(), float(os.environ.get("END", time.time() + 900)), Path(os.environ["HOME"]); OUT.mkdir(parents=True, exist_ok=True); P = OUT / "project"
def say(*a): print(f"{time.time() - T0:7.1f} {ARM}", *a, flush=True)
def cozy(*a, cwd=None, quiet=False):
    p = subprocess.run([COZY, *map(str, a)], cwd=cwd or (P if P.exists() else OUT), text=True, capture_output=True, env={**os.environ, "NO_COLOR": "1"}, timeout=max(5, END - time.time()))
    if p.returncode and not quiet: say("!! cozy", *[str(x)[:40] for x in a[:4]], "->", p.returncode, (p.stdout + p.stderr)[-500:].replace("\n", " "))
    return p
def lines(text):
    got = []
    for l in text.splitlines():
        try: got.append(json.loads(l))
        except ValueError: pass
    return [v for v in got if isinstance(v, dict)]
def one(name): return (lines(cozy("run", "show", name, "--json", "--full").stdout) or [{}])[-1]
def runs(): return {r["id"]: r for r in (json.loads(cozy("run", "ls", "--all", "--limit", "0", "--json").stdout or "{}").get("runs") or [])}
def timing(v):
    if isinstance(v, dict):
        if isinstance(v.get("timing"), dict) and v["timing"].get("decode_ms"): return v["timing"]
        for x in v.values():
            if t := timing(x): return t
    if isinstance(v, list):
        for x in v:
            if t := timing(x): return t
CARD = []
def card():
    if subprocess.run(["which", "nvidia-smi"], capture_output=True).returncode: return
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,pcie.link.gen.current", "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
    for l in p.stdout: CARD.append((time.time(), int(l.split(",")[0])))
threading.Thread(target=card, daemon=True).start()
def used(a, b): v = [m for t, m in CARD if a <= t <= b]; return f"{min(v)}-{max(v)} MiB" if v else "-"
WORDS = ["a lighthouse keeper polishes the great lamp at dusk", "two old friends play chess under a plane tree", "a tram climbs a wet street full of lanterns", "a potter lifts a tall blue vase from her wheel", "a heron stands in a flooded rice field at sunrise", "a baker opens the shutters of her shop in the snow"]
def picture(i, words, seed):
    a = time.time(); before = runs(); p = cozy("run", "_/flux.3-klein/image", f"prompt={words}", "megapixels:=1", "aspect_ratio=1:1", f"seed:={seed}", "--on", "local", "--json", "-o", OUT / f"pic-{i}"); b = time.time()
    new = [one(r["name"]) for k, r in runs().items() if k not in before]; w = next((r for r in new if "enhance" in r.get("target", "")), {}); d = next((r for r in new if "klein" in r.get("target", "")), {}); t = timing(w) or {}
    s = lambda r, x: r[x] / 1000 - a if r.get(x) else float("nan")
    row = {"round": i, "all": round(b - a, 2), "rewrite began": round(s(w, "started_at_ms"), 2), "rewrite ended": round(s(w, "settled_at_ms"), 2), "picture began": round(s(d, "started_at_ms"), 2), "picture ran": (d.get("execution_ms") or 0) / 1000, "rewrite ran": (w.get("execution_ms") or 0) / 1000, "read ms": t.get("prefill_ms"), "wrote ms": t.get("decode_ms"), "tokens": t.get("decode_steps"), "uploaded GB": round((t.get("pinned_uploaded_bytes") or 0) / 1e9, 1), "memoized": [c.get("memoized") for c in w.get("calls") or []], "words": len(((w.get("result") or {}).get("prompt") or "").split()), "card": used(a, b), "exit": p.returncode}
    say("ROUND", json.dumps(row)); (OUT / f"round-{i}.json").write_text(json.dumps(new)); return row
def write(i, words):
    p = cozy("run", "_/qwen4/ask", f"system={GUIDE}", f"prompt={words}", "thinking:=false", "max_tokens:=1024", "temperature:=0.35", "--on", "local", "--json"); a = time.time()
    r = next((v["run"] for v in lines(p.stdout) if v.get("type") == "run.completed"), {}); t = timing(r) or {}
    say("WRITE", json.dumps({"i": i, "ran": r.get("execution_ms"), "read ms": t.get("prefill_ms"), "read": t.get("prefill_tokens"), "wrote ms": t.get("decode_ms"), "tokens": t.get("decode_steps"), "uploaded GB": round((t.get("pinned_uploaded_bytes") or 0) / 1e9, 1), "exit": p.returncode})); return r, t
def logs(): return [f for f in (HOME / ".cozy").rglob("*.log*") if f.is_file() and f.stat().st_size]
def told(since, what):
    seen = set()
    for f in logs():
        for l in open(f, errors="replace"):
            l = re.sub(r"\x1b\[[0-9;]*m", "", l); m = re.match(r"\S*?(\d{4}-\d\d-\d\dT[\d:]+\.\d+)Z", l)
            if m and re.search(what, l) and (t := datetime.datetime.fromisoformat(m[1][:26] + "+00:00").timestamp()) >= since: seen.add((t, l[m.end():].strip()[:330]))
    return sorted(seen)
LINES = r"TRIAL|experts on the card|lets go of loaded|released confirmed|left the card|leave RAM|lacked|streamed|scheduler_yield.*job_(paused|resumed)|panicked|ERROR"
say(cozy("--version").stdout.strip(), f"{END - time.time():.0f} s left"); cozy("new", P, "--unencrypted", "--no-open", "--json", cwd=OUT); cozy("machine", "use", "local"); GUIDE = cozy("explain", "--guide", "flux.3-klein", quiet=True).stdout or "Rewrite the prompt for a picture in 120 words."; say("guide", len(GUIDE), "characters"); began = time.time()
if "way" in PARTS:
    rows = [picture(i, w + f", {ARM[-1]}", 100 + i) for i, w in enumerate(WORDS) if END - time.time() > 25]; whole = rows[1:]
    if whole: say("WAY middle of", len(whole), {k: round(st.median(r[k] or 0 for r in whole), 2) for k in ("all", "rewrite ran", "picture ran", "picture began", "read ms", "wrote ms", "tokens", "uploaded GB")})
for part in ("writer", "held"):
    if part not in PARTS: continue
    if part == "held": cozy("machine", "update", "local", "--gpu-memory-limit", "14GiB", "-y"); time.sleep(1)
    got = [write(i, w) for i, w in enumerate(WORDS) if END - time.time() > 20][1:]
    if got: say(part.upper(), "middle of", len(got), "ran", st.median(r.get("execution_ms") or 0 for r, _ in got), "read", round(st.median(t.get("prefill_ms") or 0 for _, t in got)), "tokens/s", round(st.median(1000 * (t.get("decode_steps") or 0) / max(t.get("decode_ms") or 1, 1) for _, t in got), 1), "card", CARD and CARD[-1][1])
if "video" in PARTS and END - time.time() > 100:
    t = time.time(); p = subprocess.Popen([COZY, "run", "_/minimax-h3/generate", "prompt=A red fox trots along a snowy ridge at sunrise, breath steaming, powder kicked up behind it. The camera tracks beside it at a steady pace.", "duration_s:=5", "aspect_ratio=16:9", "turbo:=true", "seed:=607", "--no-enhance", "--on", "local", "--json", "-o", str(OUT / "video")], cwd=P, stdout=open(OUT / "video.jsonl", "w"), stderr=subprocess.STDOUT); steps = {}; asked = answered = None
    while p.poll() is None and time.time() < END - 5:
        for v in lines(open(OUT / "video.jsonl").read()):
            g = v.get("progress") or {}
            if g.get("total") and not g.get("unit"): steps.setdefault(g["completed"], round(time.time() - t, 2))
        if asked is None and max(steps, default=0) >= 3: asked = time.time(); r, q = write(0, WORDS[0]); answered = time.time(); say("ANSWER after", round(answered - asked, 1), "s")
        time.sleep(.15)
    say("VIDEO", p.poll(), "in", round(time.time() - t, 1), "s; steps", steps, "asked at", asked and round(asked - t, 1), "card", used(asked or t, time.time())); say("last lines", open(OUT / "video.jsonl").read()[-300:].replace("\n", " "))
seen = told(began, LINES); (OUT / "told.txt").write_text("\n".join(f"{a - began:8.2f} {l}" for a, l in seen)); say(len(seen), "lines of the log; the last ones:")
for a, l in seen[-40:]: print(f"   {a - began:7.2f} {l[:250]}")
(OUT / "card.json").write_text(json.dumps([(round(a - began, 2), m) for a, m in CARD]))
