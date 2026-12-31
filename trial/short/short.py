"""short.py <cozy> <folder>: each request of asks.json in a project of its own, over Cozy's own routes. rows.jsonl: what was asked, every call, the short and the full prompt that write_box was given and what the box holds.
It counts words, whether the two are the same, and which boxes the short one leaves out. It judges nothing else, and nothing is rendered."""
import json, os, subprocess, sys, time, urllib.error, urllib.request, uuid
from pathlib import Path
COZY, OUT, HERE = os.path.abspath(sys.argv[1]), Path(sys.argv[2]).absolute(), Path(__file__).resolve().parent
T0, END, ON, A = time.time(), float(os.environ["END"]), os.environ.get("ON", "local"), json.loads((HERE / "asks.json").read_text()); OUT.mkdir(parents=True, exist_ok=True)
def say(*a): print(f"{time.time() - T0:7.1f}", *a, flush=True)
def cozy(*a, at=OUT):
    p = subprocess.run([COZY, *map(str, a)], cwd=at, text=True, capture_output=True, stdin=subprocess.DEVNULL, env={**os.environ, "NO_COLOR": "1"}, timeout=max(5, min(300, END - time.time())))
    if p.returncode: say("!! cozy", *[str(x)[:60] for x in a[:3]], "->", p.returncode, (p.stdout + p.stderr)[-400:].replace("\n", " "))
    return p.stdout
def http(how, path, body=None):
    who = json.loads(next((Path.home() / ".cozy").rglob("calcifer.lock.holder")).read_text())
    r = urllib.request.Request(f"http://{who['address']}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {who['token']}", "Idempotency-Key": str(uuid.uuid4())}, method=how)
    try: return json.loads(urllib.request.urlopen(r, timeout=60).read() or b"{}")
    except urllib.error.HTTPError as e: say("!!", how, path[-70:], e.code, e.read()[:400]); return None
def rows(ID): return (http("GET", f"/v1/projects/{ID}") or {}).get("assets") or []
def the(ID): return next((r for r in rows(ID) if r.get("assistant")), {})
def project(folder):
    for l in cozy("new", folder, "--unencrypted", "--no-open", "--json").splitlines():
        try: d = json.loads(l)
        except ValueError: continue
        if i := d.get("id") or (d.get("project") or {}).get("id"): return i
    say("NEWS no project"); sys.exit(3)
done = wrong = 0
for go in range(1, A["goes"] + 1):
    for q in A["asks"]:
        if END - time.time() < 60: say("NEWS no time for", q["id"], go); wrong += 1; continue
        P = OUT / "projects" / f"{q['id']}-{go}"; P.parent.mkdir(exist_ok=True); ID = project(P); f = OUT / "boxes.json"
        f.write_text(json.dumps({n: {"kind": "image", "takes": [{"file": str(HERE / f"{n}.jpg")}]} for n in ("Ilse", "Dario", "Pantry", "Boatyard")})); cozy("apply", "-f", f, at=P); before = {r["name"] for r in rows(ID)}
        a = time.time(); http("POST", f"/v1/projects/{ID}/assistant", {"take": "project-" + uuid.uuid4().hex, "text": q["say"], "on": [ON]}); quiet = 0; new = []
        while time.time() - a < 150 and END - time.time() > 10 and quiet < 5:
            time.sleep(1); r = the(ID); new = r.get("prefixes") or []
            for w in r.get("work") or []:
                if w.get("asks"): http("POST", f"/v1/projects/{ID}/assets/{r['name']}/work", {"say": "refuse", "answer": w["answer"], "call": w["asks"]["call"]})
            quiet = 0 if not new or r.get("making") or r.get("takes") or r.get("messages") or r.get("work") else quiet + 1
        calls = [c for p in sorted(new, key=lambda p: p["number"]) for c in p.get("calls") or []]; wrote = []
        for c in calls:
            if c.get("name") != "write_box": continue
            g = json.loads(c.get("arguments") or "{}"); short, full = g.get("prompt") or (g.get("fields") or {}).get("prompt") or "", g.get("expanded") or ""
            wrote.append({"box": g.get("name"), "tool": g.get("tool"), "short": short, "full": full, "words": [len(short.split()), len(full.split())], "same": bool(full) and " ".join(short.split()) == " ".join(full.split()), "left out": [n for n in q["names"] if f"<{n.lower()}" not in short.lower()]})
        row = {"id": q["id"], "go": go, "asked": q["say"], "seconds": round(time.time() - a), "calls": calls, "wrote": wrote, "boxes": [{k: b.get(k) for k in ("name", "tool", "fields")} for b in rows(ID) if b["name"] not in before and not b.get("assistant")], "said": [(p.get("main") or {}).get("text") for p in new]}
        with (OUT / "rows.jsonl").open("a") as o: o.write(json.dumps(row, ensure_ascii=False) + "\n")
        done += bool(wrote); wrong += not wrote; say(q["id"], go, f"{row['seconds']} s", [c.get("name") for c in calls], *[f"{w['words'][0]} and {w['words'][1]} words{', THE SAME' if w['same'] else ''}, tool {w['tool']}, left out: {w['left out']}" for w in wrote])
(OUT / "count.txt").write_text(f"{done} {A['goes'] * len(A['asks'])}\n"); say("COUNT", done, "of", A["goes"] * len(A["asks"])); sys.exit(0 if not wrong else 5)
