"""guides.py <folder>: for each model the old guides' program and the new one's render the same drafts with the same seeds, through a project's boxes, as a person would.
Then the assistant writes full prompts with the new program (#6659). END: when to stop, in seconds since 1970. It judges nothing: files, texts and times are kept."""
import hashlib, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request, uuid
from pathlib import Path
OUT, HERE, HOME = Path(sys.argv[1]).absolute(), Path(__file__).resolve().parent, Path.home()
T0, END, ON = time.time(), float(os.environ["END"]), os.environ.get("ON", "local")
A = json.loads((HERE / "drafts.json").read_text()); COZY = HOME / ".cozy/bin/cozy"; P = OUT / "project"; TOLD = OUT / "rows.jsonl"; NOW = None
for d in (OUT, OUT / "files", OUT / "raw"): d.mkdir(parents=True, exist_ok=True)
def say(*a): print(f"{time.time() - T0:7.1f}", *a, flush=True)
def left(): return END - time.time()
def cozy(*a, at=None, most=900):
    p = subprocess.run([str(COZY), *map(str, a)], cwd=at or P, text=True, capture_output=True, env={**os.environ, "NO_COLOR": "1"}, timeout=max(5, min(most, left())))
    if p.returncode: say("!! cozy", *[str(x)[:60] for x in a[:3]], "->", p.returncode, (p.stdout + p.stderr)[-500:].replace("\n", " "))
    return p
SUMS = {w: hashlib.sha256((HERE / f"cozy-{w}").read_bytes()).hexdigest() for w in ("old", "new")}
IS = {w: subprocess.run([str(HERE / f"cozy-{w}"), "--version"], text=True, capture_output=True).stdout.split()[-1] for w in ("old", "new")}
def programs():
    """Every process of Cozy's, Calcifer and engine, and the file it runs: whatever lies in its home."""
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try: exe = os.readlink(p / "exe")
            except OSError: continue
            if str(HOME / ".cozy") in exe: yield int(p.name), exe
def ran():
    """Which of the two programs is running now, by the bytes of what each process runs: `old`, `new`, or what's wrong."""
    found = set()
    for pid, exe in programs():
        try: h = hashlib.sha256(Path(f"/proc/{pid}/exe").read_bytes()).hexdigest()
        except OSError: continue
        found.add(next((w for w, s in SUMS.items() if s == h), exe))
    return "+".join(sorted(found)) or "none"
def use(which):
    """That program takes the other's place: every process of the one before is gone first."""
    global NOW
    if NOW == which: return
    COZY.parent.mkdir(parents=True, exist_ok=True)
    running = lambda: [pid for pid, _ in programs()]
    for sig in (15, 9):
        for pid in running():
            try: os.kill(pid, sig)
            except ProcessLookupError: pass
        for _ in range(40):
            if not running(): break
            time.sleep(.25)
    shutil.copy(HERE / f"cozy-{which}", str(COZY) + ".new"); os.chmod(str(COZY) + ".new", 0o755); os.replace(str(COZY) + ".new", COZY); NOW = which
    say("program:", which, cozy("--version", at=OUT).stdout.strip())
def http(how, path, body=None):
    who = json.loads(next((HOME / ".cozy").rglob("calcifer.lock.holder")).read_text())
    r = urllib.request.Request(f"http://{who['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {who['token']}", "Idempotency-Key": str(uuid.uuid4())}, method=how)
    try: return json.loads(urllib.request.urlopen(r, timeout=60).read() or b"{}")
    except urllib.error.HTTPError as e: say("!!", how, path[-70:], e.code, e.read()[:400]); return None
def project():
    """The project's id: `new` in a folder that has one says which it is."""
    for l in cozy("new", P, "--unencrypted", "--no-open", "--json", at=OUT).stdout.splitlines():
        try: d = json.loads(l)
        except ValueError: continue
        i = d.get("id") or (d.get("project") or {}).get("id")
        if i: return i
    say("NEWS no project"); sys.exit(3)
def box(name, kind, tool, fields, more=None):
    f = OUT / "raw" / f"{name}.node.json"; f.write_text(json.dumps({name: {"kind": kind, tool: fields, **(more or {})}})); return cozy("apply", "-f", f).returncode == 0
def walk(x, find):
    if isinstance(x, dict):
        if (r := find(x)) is not None: yield r
        for y in x.values(): yield from walk(y, find)
    elif isinstance(x, list):
        for y in x: yield from walk(y, find)
def row(ID, name): return next((r for r in (http("GET", f"/v1/projects/{ID}") or {}).get("assets") or [] if r["name"] == name), {})
def made(ID, name, seeds):
    """The takes of a box: the text its model was sent, its pictures, its time, and the file."""
    found = []; r = row(ID, name); (OUT / "raw" / f"{name}.row.json").write_text(json.dumps(r))
    for k, p in enumerate(sorted(r.get("prefixes") or [], key=lambda p: p["number"])):
        run = http("GET", f"/v1/projects/{ID}/runs/{p['run']}?detail=full") if p.get("run") else {}; (OUT / "raw" / f"{name}.{p['number']}.run.json").write_text(json.dumps(run))
        asked_for = run.get("request") or {}; sent = (asked_for.get("input") or {}).get("prompt")
        text = sent.get("text") if isinstance(sent, dict) else sent; refs = len(sent.get("references") or []) if isinstance(sent, dict) else 0
        path = next(walk(p, lambda d: d.get("path") if isinstance(d.get("path"), str) else None), None); file = None
        if path and (src := (P / path) if not path.startswith("/") else Path(path)).exists(): file = f"{name}.{p['number']}{src.suffix}"; shutil.copy(src, OUT / "files" / file)
        found.append({"take": p["number"], "rewriter": (asked_for.get("prompt") or {}).get("rewriter"), "engine": next(walk(run, lambda d: d["software"].get("engine") if isinstance(d.get("software"), dict) else None), None), "seed": seeds[k] if k < len(seeds) else None, "sent": text, "words": len(str(text or "").split()), "references": refs, "file": file, "failure": (p.get("failure") or {}).get("message")})
    return found
def render(ID, name, seeds, *more):
    a = time.time(); p = cozy("render", name, "--on", ON, "-y", "--seed", ",".join(map(str, seeds)), "-n", len(seeds), *more, most=600); s = round(time.time() - a, 1); t = made(ID, name, seeds)
    ok = p.returncode == 0 and len(t) == len(seeds) and all(x["file"] and x["sent"] for x in t); other = {x["engine"] for x in t if x["file"]} - {IS[NOW]}
    if other and not os.environ.get("PRETEND"): say("NEWS", name, "was rendered by", other, "and not by", IS[NOW]); sys.exit(6)
    say(f"{name}: {s} s, {[x['words'] for x in t]} words, {[x['references'] for x in t]} pictures", "" if ok else "NOT RIGHT"); return ok, s, t
def keep(**r):
    with TOLD.open("a") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
use("new"); ID = project(); cozy("config", "set", "machine.models_budget", "500GB")
# again.json: more seeds for the models whose result was close, with the first run's own pictures of the people and places (people/<name>.png).
AGAIN = json.loads((HERE / "again.json").read_text()) if (HERE / "again.json").exists() else None
if AGAIN: A["seeds"] = AGAIN["seeds"]; A["models"] = [m for m in A["models"] if m["short"] in AGAIN["models"]]; A["assistant"] = []; say("again:", AGAIN)
for name, f in A["people"].items():
    if AGAIN:
        f = OUT / "raw" / f"{name}.node.json"; f.write_text(json.dumps({name: {"kind": "image", "takes": [{"file": str(HERE / "people" / f"{name}.png")}]}})); ok = cozy("apply", "-f", f).returncode == 0; shutil.copy(HERE / "people" / f"{name}.png", OUT / "files" / f"{name}.1.png")
        keep(part="people", name=name, ok=ok, seconds=0, takes=[{"take": 1, "file": f"{name}.1.png", "engine": None}])
        if ok: continue
        say("NEWS", name, "can't be brought in"); sys.exit(4)
    box(name, "image", "flux.3-klein/image", {**f, "megapixels": 2}); ok, s, t = render(ID, name, [5], "--no-enhance"); keep(part="people", name=name, ok=ok, seconds=s, takes=t)
    if not ok: say("NEWS no picture of", name); sys.exit(4)
asked = {"left out": 0, "right": 0, "wrong": 0}; slowest = 60
def model(m, kind, drafts):
    global slowest
    if left() < len(drafts) * 2 * slowest * .5 + 120: say("NEWS no time for", m["id"], round(left()), "s left"); asked["left out"] += 2 * len(drafts); return
    for which in ("old", "new"):
        use(which)
        for d in drafts:
            if left() < 90: asked["left out"] += 1; continue
            n = f"{m['short']}_{d['id']}_{which}"; f = {**m["fields"], "prompt": d["prompt"], **({"aspect_ratio": d["aspect_ratio"]} if d.get("aspect_ratio") else {})}
            ok, s, t = render(ID, n, A["seeds"]) if box(n, kind, m["id"], f) else (False, 0, []); ok = ok and ran() == which; asked["right" if ok else "wrong"] += 1; slowest = max(slowest * .7, s); keep(part="pairs", model=m["short"], draft=d["id"], arm=which, prompt=d["prompt"], has=d["has"], program=ran(), ok=ok, seconds=s, takes=t)
def assistant():
    use("new")
    for q in A["assistant"]:
        if left() < 200: asked["left out"] += 1; say("NEWS no time for the assistant's", q["id"]); continue
        a = time.time(); the = lambda: next((r for r in (http("GET", f"/v1/projects/{ID}") or {}).get("assets") or [] if r.get("assistant")), {})
        had = {p["id"] for p in the().get("prefixes") or []}; http("POST", f"/v1/projects/{ID}/assistant", {"take": "project-" + uuid.uuid4().hex, "text": q["say"], "on": [ON]}); quiet = 0; new = []
        while time.time() - a < 240 and left() > 60 and quiet < 6:
            time.sleep(1); r = the(); new = [p for p in r.get("prefixes") or [] if p["id"] not in had]
            for w in r.get("work") or []:
                if w.get("asks"): http("POST", f"/v1/projects/{ID}/assets/{r['name']}/work", {"say": "refuse", "answer": w["answer"], "call": w["asks"]["call"]})
            quiet = 0 if not new or r.get("making") or r.get("takes") or r.get("messages") or r.get("work") else quiet + 1
        b = row(ID, q["box"]); calls = [c for p in new for c in p.get("calls") or []]; (OUT / "raw" / f"assistant-{q['id']}.json").write_text(json.dumps({"answers": new, "box": b, "row": the()}))
        say("assistant", q["id"], round(time.time() - a), "s:", [c.get("name") for c in calls], "box:", b.get("tool")); t, ok, s = [], bool(b), 0
        if q["tool"] and b: ok, s, t = render(ID, q["box"], [81])
        keep(part="assistant", id=q["id"], ok=ok, calls=calls, box={"tool": b.get("tool"), "fields": b.get("fields")}, takes=t); asked["right" if ok else "wrong"] += 1
def then(what, *a):
    try: what(*a)
    except subprocess.TimeoutExpired: say("NEWS out of time in", getattr(what, "__name__", what), a and isinstance(a[0], dict) and a[0]["id"]); asked["wrong"] += 1
for n, m in enumerate(A["models"]):
    then(model, m, "image", A["drafts"])
    if n == 1 and not AGAIN: then(assistant)
if not AGAIN: then(model, A["films"], "video", A["films"]["drafts"])
(OUT / "count.txt").write_text(f"{asked['right']} {asked['wrong']} {asked['left out']}\n"); say("COUNT", json.dumps(asked)); sys.exit(0 if not asked["wrong"] and not asked["left out"] else 5)
