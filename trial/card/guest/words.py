"""words.py <folder>: Ideogram 4.6 with a short text as it's typed (`plain`) and the same in its JSON, made by a template that adds nothing (`json`). No rewriter.
END: when to stop, in seconds since 1970. ON: the machine. COZY: the program (~/.cozy/bin/cozy). DRY=1: renders nothing, but goes the whole way with grey pictures.
Its rows.jsonl and files/ are as guides.py writes them, so page.py takes both. It has a project of its own and writes nothing outside its folder."""
import hashlib, json, os, re, shutil, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path
OUT, HERE, HOME = Path(sys.argv[1]).absolute(), Path(__file__).resolve().parent, Path.home()
T0, END, ON, DRY = time.time(), float(os.environ["END"]), os.environ.get("ON", "local"), os.environ.get("DRY") == "1"
COZY, P, MODEL = os.environ.get("COZY", str(HOME / ".cozy/bin/cozy")), OUT / "project", "ideogram-bare"
A = json.loads((HERE / "texts.json").read_text())
for d in (OUT / "files", OUT / "raw"): d.mkdir(parents=True, exist_ok=True)
def say(*a): print(f"{time.time() - T0:7.1f}", *a, flush=True)
def left(): return END - time.time()
def form(text):
    """The text in Ideogram's own form, with nothing that it doesn't say."""
    quoted = re.findall(r'"([^"]+)"|“([^”]+)”', text)
    return json.dumps({"high_level_description": text, "compositional_deconstruction": {"background": "", "elements": [{"type": "text", "text": a or b, "desc": ""} for a, b in quoted]}}, ensure_ascii=False)
def cozy(*a, at=None, most=600):
    p = subprocess.run([COZY, *map(str, a)], cwd=at or P, text=True, capture_output=True, stdin=subprocess.DEVNULL, env={**os.environ, "NO_COLOR": "1"}, timeout=max(5, min(most, left())))
    if p.returncode: say("!! cozy", *[str(x)[:60] for x in a[:3]], "->", p.returncode, (p.stdout + p.stderr)[-500:].replace("\n", " "))
    return p
def http(path):
    who = json.loads(next((HOME / ".cozy").rglob("calcifer.lock.holder")).read_text())
    return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://{who['address']}{path}", headers={"Authorization": f"Bearer {who['token']}"}), timeout=60).read() or b"{}")
def project():
    for l in cozy("new", P, "--unencrypted", "--no-open", "--json", at=OUT).stdout.splitlines():
        try: d = json.loads(l)
        except ValueError: continue
        if i := d.get("id") or (d.get("project") or {}).get("id"): return i
    say("NEWS no project"); sys.exit(3)
def grey(path, shade):
    chunk = lambda k, b: struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 64, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress((b"\0" + bytes([shade]) * 96) * 64)) + chunk(b"IEND", b""))
def takes(ID, name, seeds):
    """What each take was really sent, and its file. The run's own record says it, not this script."""
    found, row = [], next((r for r in http(f"/v1/projects/{ID}")["assets"] if r["name"] == name), {})
    for k, p in enumerate(sorted(row.get("prefixes") or [], key=lambda p: p["number"])):
        run = http(f"/v1/projects/{ID}/runs/{p['run']}?detail=full") if p.get("run") else {}; (OUT / "raw" / f"{name}.{p['number']}.run.json").write_text(json.dumps(run))
        asked = run.get("request") or {}; sent = (asked.get("input") or {}).get("prompt"); main = p.get("main") or {}; file = None
        if main.get("path") and (P / main["path"]).exists(): file = f"{name}.{p['number']}{Path(main['path']).suffix}"; shutil.copy(P / main["path"], OUT / "files" / file)
        found.append({"take": p["number"], "seed": (asked.get("input") or {}).get("seed", seeds[k] if k < len(seeds) else None), "sent": sent.get("text") if isinstance(sent, dict) else sent, "rewriter": (asked.get("prompt") or {}).get("rewriter"), "ms": run.get("execution_ms"), "engine": ((run.get("measurements") or {}).get("software") or {}).get("engine"), "file": file, "failure": (p.get("failure") or {}).get("message")})
    return found
def render(ID, name, text, prompt):
    seeds = A["seeds"]
    if DRY:
        made = []
        for k, s in enumerate(seeds): f = f"{name}.{k + 1}.png"; grey(OUT / "files" / f, 60 + 40 * k); made.append({"take": k + 1, "seed": s, "sent": prompt, "rewriter": None, "ms": 0, "engine": "dry", "file": f, "failure": None})
        return True, 0.0, made
    node = OUT / "raw" / f"{name}.node.json"; node.write_text(json.dumps({name: {"kind": "image", A["tool"]: {**A["fields"], "aspect_ratio": text["aspect_ratio"], "prompt": prompt}, "rewriter": "off"}}))
    if cozy("apply", "-f", node).returncode: return False, 0.0, []
    a = time.time(); p = cozy("render", name, "--on", ON, "-y", "--no-enhance", "--seed", ",".join(map(str, seeds)), "-n", len(seeds)); s = round(time.time() - a, 1); t = takes(ID, name, seeds)
    # Only what was sent to the word counts: a text that something wrote anew is another question.
    return p.returncode == 0 and len(t) == len(seeds) and all(x["file"] and x["sent"] == prompt for x in t), s, t
ID = "dry" if DRY else project(); each = 0
if not DRY: say(cozy("--version", at=OUT).stdout.strip(), "on", ON)
for n, text in enumerate(A["texts"]):
    # A text begins only if both ways fit: a half pair says nothing.
    if left() < max(180 if n == 0 else 60, 2.3 * each): say("NEWS no time for", text["id"], "and what follows"); break
    a = time.time(); rows = []
    for arm in (("plain", "json"), ("json", "plain"))[n % 2]:
        prompt = text["prompt"] if arm == "plain" else form(text["prompt"]); name = f"w{hashlib.sha256((text['id'] + arm).encode()).hexdigest()[:6]}"
        try: ok, s, t = render(ID, name, text, prompt)
        except subprocess.TimeoutExpired: say("NEWS", text["id"], arm, "wasn't over in time"); ok, s, t = False, 0, []
        say(f"ROW {text['id']} {arm}: {s} s, {[x['ms'] for x in t]} ms", "" if ok else f"NOT RIGHT {[(x['failure'], (x['sent'] or '')[:80]) for x in t]}")
        rows.append({"part": "pairs", "model": MODEL, "draft": text["id"], "arm": arm, "title": "Ideogram 4.6, without a language model", "prompt": text["prompt"], "has": text["has"], "ok": ok, "s": s, "takes": t})
    each = (time.time() - a) / 2
    if all(r["ok"] for r in rows):
        with (OUT / "rows.jsonl").open("a") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows]
    else: say("NEWS", text["id"], "isn't a pair, so it's left out")
say("DONE")
