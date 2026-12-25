#!/usr/bin/env python3
"""#5660 (records) against the RC it is on, with a real model on this machine's own card. Some six minutes once the model is there.

    python3 card.py <dir with the builds rc and records> <dir for the results>

As an ordinary user of the machine, whose Calcifer it stops and starts. It rents nothing, and removes the projects it makes. Each build has a plain project; `--kinds "plain encrypted"` where the machine has /dev/fuse and fusermount3 (containers mostly lack them):
  1. short answers, two of 400 tokens and one of 1,500: first word, tokens per second, the longest pause, memory (rc, records, records, rc)
  2. an answer of 400 tokens, Calcifer killed at half of it: what the run kept of what was read, and what the next answer in that conversation knows of it (rc, records)
  3. another program holds the project's records, before a run begins and in the middle of an answer (rc, records)
  4. another program writes to them whenever it can: from each answer's last word to its end, and a stop just after the last word; then a new run after a kill, the file still held (rc, records)
  5. two runs at the same time, each with seven files of 32 MB, three times, with short answers of the model beside them; one alone before (rc, records)
Without `--parts`, only 1, 4 and 5: what decides whether #5660 goes in.
Every number goes to <results>/card.jsonl, the tables to <results>/card.md."""
import argparse, array, hashlib, http.client, json, os, re, shutil, signal, sqlite3, statistics, subprocess, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse

a = argparse.ArgumentParser(); a.add_argument("bins"); a.add_argument("out"); a.add_argument("--rounds", default="rc records records rc"); a.add_argument("--parts", default="speed beside large", help="also: held cut"); a.add_argument("--kinds", default="plain")
a.add_argument("--tool", default="_/qwen3.5/write"); a.add_argument("--model", default="qwen/qwen3.5-9b@0.2.2"); a.add_argument("--stand-in", action="store_true", help="no card: a tool that says words, to try this script")
A = a.parse_args(); ROUNDS = A.rounds.replace(",", " ").split(); BINS, OUT = Path(A.bins).resolve(), Path(A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True); H = Path.home(); W = OUT / "projects"; W.mkdir(exist_ok=True); COZY = str(OUT / "cozy"); T0 = time.time(); RAW = open(OUT / "card.jsonl", "a"); BAD = []; FUSE = os.access("/dev/fuse", os.R_OK | os.W_OK) and (shutil.which("fusermount3") or shutil.which("fusermount"));
def say(*x): print(f"{time.time() - T0:7.1f}", *x, flush=True)
def keep(what, **v): print(json.dumps({"what": what, **v}), file=RAW, flush=True); return v
def check(what, ok, detail=""): keep("check", name=what, ok=bool(ok), detail=str(detail)[:2000]); say("PASS" if ok else "FAIL", what, "" if ok else str(detail)[:900]); ok or BAD.append(what); return ok
def smi(ask): return subprocess.run(["nvidia-smi", ask, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split("\n")[:-1] if not A.stand_in else []
def cozy(*x, cwd=None, bound=300):
    p = subprocess.run([COZY, *map(str, x)], cwd=cwd or H, capture_output=True, text=True, timeout=bound); p.json = None
    try: p.json = json.loads(p.stdout)
    except ValueError:
        for l in reversed(p.stdout.splitlines()):
            try: p.json = json.loads(l); break
            except ValueError: pass
    return p
def must(p, what):
    if p.returncode: raise SystemExit(f"{what}: exit {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return p
def mine():
    """This user's processes of cozy, by their numbers."""
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,comm="], capture_output=True, text=True).stdout; return [(int(l.split()[0]), l.split()[1]) for l in out.splitlines() if l.split()[1] in ("cozy", "calcifer")]
def calcifer():
    try: pid = json.loads((H / ".cozy/run/calcifer.lock.holder").read_text())["pid"]; os.kill(pid, 0); return pid
    except (OSError, ValueError, KeyError): return None
def stop(how=signal.SIGTERM):
    pid = calcifer()
    if pid: os.kill(pid, how)
    t = time.time()
    while time.time() - t < 60 and (calcifer() or how == signal.SIGTERM and mine()): time.sleep(0.1)
    return time.time() - t
def build(name):
    """`name` from here on, started by the next call of it."""
    stop(); left = mine()
    if left: raise SystemExit(f"still running as this user, so not touched: {left}")
    shutil.copy(BINS / name, COZY + ".new"); os.chmod(COZY + ".new", 0o755); os.replace(COZY + ".new", COZY); f = H / ".cozy/installed"; f.exists() and f.write_text(COZY)
class Project:
    def __init__(s, name, enc):
        s.dir, s.enc, s.key = W / name, enc, OUT / f"{name}.pass"; s.key.write_text("only-for-this-check"); more = ["--passphrase-file", s.key, "--recovery-out", OUT / f"{name}.recovery"] if enc else ["--unencrypted"]
        v = must(cozy("new", s.dir, *more, "--no-open", "--json"), "cozy new").json; s.id = (v.get("project") or v)["id"]; s.up(False)
    def up(s, unlock=True):
        """Calcifer runs and has the project open. Its address."""
        v = must(cozy("open", "--json", cwd=s.dir if not s.enc else H), "cozy open").json; url = v.get("url") or v["project"]["url"]; s.at = urlparse(url)
        if s.enc and unlock: must(cozy("unlock", "--passphrase-file", s.key, "--json", cwd=s.dir), "cozy unlock")
        s.view = Path((cozy("vault", "status", "--json", cwd=s.dir).json or {}).get("view") or s.dir) if s.enc else s.dir
    def args(s, ask, most): return [ask] if A.stand_in else [f"max_tokens={most}", "temperature=0", "thinking=false", "--model", f"model={A.model}", ask]
    def run(s, ask, most, at=None, then=None, bound=240):
        """An answer as `cozy run` gives it: its words, their times, what was said before them. `then()` once `at` of them are there."""
        t = time.time(); q = subprocess.Popen([COZY, "run", A.tool, "--on", "local", "--json", *s.args("prompt=" + ask, most)] if not A.stand_in else [COZY, "run", A.tool, "--json", "prompt=" + ask], cwd=s.dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        late = threading.Timer(bound, q.kill); late.start(); said, times, told, end, rid = "", [], [], {}, None
        for l in q.stdout:
            try: v = json.loads(l)
            except ValueError: continue
            r = v.get("run")
            if isinstance(r, dict): rid = s.rid = rid or r.get("id"); end = r if r.get("status") in ("completed", "failed", "canceled") else end
            if str(v.get("type")).endswith("output_text.delta"):
                said += v["delta"]; times.append(time.time() - t)
                if at and (said == at if isinstance(at, str) else len(times) == at): then()
            elif not times:
                m = v.get("reason") or v.get("message") or (isinstance(v.get("log"), dict) and v["log"].get("text")) or (isinstance(r, dict) and r.get("waiting"))
                if m and (not told or told[-1][1] != m): told.append((round(time.time() - t, 1), m))
        q.wait(); late.cancel(); gaps = [y - x for x, y in zip(times, times[1:])] or [0]
        return {"said": said, "first": times[0] if times else None, "pieces": len(times), "tail": time.time() - t - times[-1] if times else None, "longest": max(gaps), "told": told[:12], "status": end.get("status"), "reason": end.get("reason"), "run": rid, "took": time.time() - t, "stderr": q.stderr.read()[-400:], "t": t}
    def answer(s, ask, most, after=None):
        """The same through the address that apps use, which gives the count of tokens; `after` a run, as the next question of its conversation."""
        body = {"model": A.tool.removeprefix("_/") + ("" if A.stand_in else ":" + A.model), "input": ask, "stream": True, **({} if A.stand_in else {"reasoning": {"effort": "none"}, "max_output_tokens": most, "temperature": 0}), **({"previous_response_id": "resp_" + after} if after else {})}
        t = time.time(); c = http.client.HTTPConnection(s.at.hostname, s.at.port, timeout=240); c.request("POST", f"/v1/projects/{s.id}/openai/responses", json.dumps(body), {"content-type": "application/json"}); r = c.getresponse(); d, done, said = [], {}, ""
        if after and r.status >= 300: v = json.loads(r.read())["error"]; return {"said": "", "status": f"{v['code']}: {v['message'][:200]}"}
        if r.status >= 300: raise SystemExit(f"{r.status} {r.read()[:600]}")
        for l in r:
            if l.startswith(b"data:"):
                v = json.loads(l[5:]); 
                if v["type"] == "response.output_text.delta": d.append(time.time()); said += v["delta"]
                done = v.get("response") or done
        n = (done.get("usage") or {}).get("output_tokens") or len(d); gaps = [y - x for x, y in zip(d, d[1:])] or [0]
        return {"first_ms": (d[0] - t) * 1e3 if d else None, "tokens": n, "tok_s": (n - 1) / (d[-1] - d[0]) if len(d) > 1 else None, "longest_ms": max(gaps) * 1e3, "tail_ms": (time.time() - d[-1]) * 1e3 if d else None, "status": done.get("status"), "said": said}
    def shown(s, rid): v = cozy("run", "show", rid, "--json", "--full", cwd=s.dir).json or {}; return v.get("run", v)
    def text(s, rid): v = s.shown(rid); return v.get("status"), v.get("reason"), (v.get("result") or {}).get("text") or ""
    def settled(s, rid, bound=90):
        """A run's status and reason once it's over, or those it has after `bound` seconds."""
        t = time.time(); v = s.text(rid)
        while v[0] not in ("completed", "failed", "canceled") and time.time() - t < bound: time.sleep(0.5); v = s.text(rid)
        return v[0], (v[1] or {}).get("code") if isinstance(v[1], dict) else v[1]
    def gone(s): cozy("lock", "--json", cwd=s.dir) if s.enc else None; shutil.rmtree(s.dir, ignore_errors=True)
N = [time.time_ns() % 800]
def short(): N[0] += 1; return f"SAY 20 5 {N[0]}" if A.stand_in else f"Name five rivers, one line each. {100 + N[0]}"
def long(words=400): N[0] += 1; return f"SAY {words} 11 {N[0]}" if A.stand_in else f"Write a long story about a lighthouse keeper and a storm, number {100 + N[0]}." + " Tell it in twenty chapters, each as long as you can." * (words > 400)
class Peak:
    """The most memory the card had in use, all programs' together."""
    def __enter__(s): s.on, s.most = True, 0; s.t = threading.Thread(target=s.look, daemon=True); s.t.start(); return s
    def look(s):
        while s.on: s.most = max([s.most, *(int(x) for x in smi("--query-gpu=memory.used") if x.strip().isdigit())]); time.sleep(0.3)
    def __exit__(s, *_): s.on = False; s.t.join()
def ram(): return {name: round(int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) / 1024) for pid, name in mine() if Path(f"/proc/{pid}/status").exists()}
P, SPEED, WORDS = {}, [], {}
def project(b, kind):
    if (b, kind) not in P: P[b, kind] = Project(f"{b}-{kind}", kind == "encrypted")
    else: P[b, kind].up()
    return P[b, kind]
def speed(b, turn):
    build(b); say(f"== {b}, turn {turn}"); N[0] = 0  # The same questions in each turn, to a program just started, so the words can be compared.
    for kind in A.kinds.split():
        p = project(b, kind)
        with Peak() as peak:
            for _ in range(2): p.run(short(), 60)
            for name, n, ask, most in (("short", 6, short, 60), ("400 tokens", 3, long, 400), ("1,500 tokens", 2, lambda: long(1500), 1500)):
                for _ in range(n): v = p.answer(ask(), most); WORDS.setdefault((kind, N[0]), []).append((b, v["said"])); SPEED.append({"build": b, "turn": turn, "kind": kind, "path": name, **v}); keep("speed", **SPEED[-1], load=os.getloadavg()[0]); say(b, kind, name, {k: round(x, 1) if isinstance(x, float) else x for k, x in v.items() if k != "said"})
        SPEED.append({"build": b, "turn": turn, "kind": kind, "path": "memory", "gpu_mib": peak.most, "ram_mib": ram()}); keep("speed", **SPEED[-1]); say(b, kind, "peak MiB on the card", peak.most, "in memory", SPEED[-1]["ram_mib"])
def flat(t): return " ".join(t.split())
CUT, HELD = [], []
def cut(b):
    build(b); say(f"== {b}, an answer cut at its half")
    for kind in A.kinds.split():
        p = project(b, kind); p.run(short(), 60); back = threading.Thread(target=lambda: (time.sleep(1), p.up()))
        r = p.run(long(), 400, 150, lambda: (stop(signal.SIGKILL), back.start())); back.is_alive() and back.join(); status, reason, kept = p.text(r["run"]); read, had = flat(r["said"]), flat(kept)
        v = {"build": b, "kind": kind, "read": len(read), "kept": len(had), "begins_the_same": bool(had) and (read.startswith(had) or had.startswith(read)), "status": status, "reason": reason, "reader_told": r["reason"] or r["stderr"][-200:]}; CUT.append(v); keep("cut", **v, said=r["said"], text=kept); say(v)
        check(f"{b}, {kind}: the run keeps what was read, less an eighth at most", v["begins_the_same"] and len(read) - len(had) <= max(256, len(had) // 8 + 60), v)
        begin = " ".join(had.split()[:6]); v = p.answer("Quote the first sentence of your story exactly as you wrote it, and nothing else." if not A.stand_in else "RECALL SAY 0 5", 80, r["run"]); CUT[-1]["next"] = " ".join(v["said"].split())[:160] or v["status"]; keep("next", build=b, kind=kind, **v); say("the next question in that conversation:", CUT[-1]["next"])
        check(f"{b}, {kind}: the next answer knows the cut one", begin.lower() in flat(v["said"]).lower() if not A.stand_in else had.split()[-1] in v["said"], (begin, v["said"]))
        after = p.run(short(), 60); check(f"{b}, {kind}: the next run answers", after["status"] == "completed" and after["pieces"], after)
HOLD = "import sqlite3, sys\nc = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=5)\ntry: c.execute('BEGIN IMMEDIATE'); print('held', flush=True)\nexcept sqlite3.OperationalError as e: print('refused:', e, flush=True)\nsys.stdin.read()\n"
def hold(p):
    q = subprocess.Popen([sys.executable, "-c", HOLD, str(p.view / ".vault-machine/objects.sqlite3")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); return q, q.stdout.readline().strip()
def drop(q): q.stdin.close(); q.wait()
def held(b):
    build(b); say(f"== {b}, its records held by another program")
    for kind in A.kinds.split():
        p = project(b, kind); p.run(short(), 60); stop()
        if p.enc: p.up()  # Its file is only there while it's unlocked.
        q, got = hold(p)
        if not p.enc: p.up()
        let = []; t = time.time(); threading.Timer(12, lambda: (let.append(time.time() - t), drop(q))).start(); r = p.run(short(), 60, bound=120)
        v = {"build": b, "kind": kind, "how": "a write of 12 s before a run begins", "other_program": got, "told": r["told"], "first_after_release_s": round(r["first"] - let[0], 1) if r["first"] and let else None, "first_s": r["first"], "status": r["status"], "reason": r["reason"]}; HELD.append(v); keep("held", **v); say(v)
        check(f"{b}, {kind}: a run asked while the file is held completes", r["status"] == "completed", v); let or time.sleep(12)
        if b == "records": check(f"{b}, {kind}: its reader is told which file", any("objects.sqlite3" in str(m) for _, m in r["told"]), r["told"])
        q = []
        def holding(p=p, q=q): q.append(hold(p)); time.sleep(8); drop(q[0][0])
        def begin(): threading.Thread(target=holding).start()  # Beside the reader, which goes on reading.
        r = p.run(long(), 400, 60, begin); status, _, kept = p.text(r["run"]) if r["run"] else (None, None, ""); time.sleep(max(0, 14 - r["took"]))
        v = {"build": b, "kind": kind, "how": "a write of 8 s in the middle of an answer", "other_program": q and q[0][1], "longest_ms": round(r["longest"] * 1e3), "status": status, "whole": bool(kept) and flat(kept) == flat(r["said"])}; HELD.append(v); keep("held", **v); say(v)
        check(f"{b}, {kind}: an answer goes on while the file is held", status == "completed" and v["whole"], v)
GREEDY = "import sqlite3, sys, time\nc = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=0); n = 0; go = time.time() + float(sys.argv[2])\nwhile time.time() < go:\n    try: c.execute('BEGIN IMMEDIATE')\n    except sqlite3.OperationalError: time.sleep(0.004); continue\n    n += 1; time.sleep(1); c.execute('ROLLBACK'); time.sleep(0.3)\nprint(n)\n"
BESIDE = []
def beside(b):
    build(b); say(f"== {b}, beside a program that writes whenever it can")
    for kind in A.kinds.split():
        p = project(b, kind); p.run(short(), 60); f = str(p.view / ".vault-machine/objects.sqlite3"); go = lambda s: subprocess.Popen([sys.executable, "-c", GREEDY, f, str(s)], stdout=subprocess.PIPE, text=True)
        q = go(600); time.sleep(1.5)
        with Peak() as peak: got = [p.run(short(), 60, bound=60) for _ in range(6)]
        stops, ask = [], short(); whole = p.run(ask, 60, bound=60); has = {k for k, x in p.shown(whole["run"]).items() if x}
        for _ in range(4):
            # The same question gives the same words again, so the stop comes just after the last one.
            at = []; r = p.run(ask, 60, whole["said"], lambda: (at.append(time.time()), cozy("run", "cancel", p.rid, "--json", cwd=p.dir)), bound=60); v = p.shown(r["run"]); stops.append((r["status"], round(r["t"] + r["took"] - at[0], 2) if at else "not reached", "lacks " + ", ".join(sorted(has - {k for k, x in v.items() if x})) if has - {k for k, x in v.items() if x} else "nothing lacking", flat((v.get("result") or {}).get("text") or "") == flat(r["said"])))
        q.kill(); q.wait()
        v = {"build": b, "kind": kind, "how": "beside a program that writes whenever it can", "gpu_mib": peak.most, "statuses": [x["status"] for x in got], "first_s": [x["first"] and round(x["first"], 2) for x in got], "last_word_to_end_s": [x["tail"] and round(x["tail"], 2) for x in got], "stopped_just_after_the_last_word": "status, s to its end, what `run show` lacks beside one not stopped, whether its text is what was read", "stops": stops}; BESIDE.append(v); keep("beside", **v); say(v)
        if b == "records": check(f"{b}, {kind}: beside a program that writes whenever it can, each answer completes and ends within 2 s of its last word", all(x["status"] == "completed" and x["tail"] is not None and x["tail"] < 2 for x in got), v)
        r = p.run(short(), 60); check(f"{b}, {kind}: after those stops the next run answers", r["status"] == "completed", r)
        q, more = [], []; others = [threading.Thread(target=lambda a=long(): more.append(p.run(a, 400, bound=30))) for _ in range(6)]
        back = lambda: ([x.start() for x in others], time.sleep(0.5), stop(signal.SIGKILL), q.append(hold(p)))
        cut = p.run(long(), 400, 60, back, bound=30) if not p.enc else (stop(signal.SIGKILL), p.up(), q.append(hold(p)))
        if not p.enc: p.up()
        let = []; t = time.time(); threading.Timer(12, lambda: (let.append(time.time() - t), drop(q[0][0]))).start(); r = p.run(short(), 60, bound=120 if b == "records" else 45); let or time.sleep(12)
        v = {"build": b, "kind": kind, "how": "a new run after a kill, the file held for 12 s", "other_program": q[0][1], "told": r["told"], "first_after_release_s": round(r["first"] - let[0], 1) if r["first"] and let else None, "status": r["status"], "reason": r["reason"]}; BESIDE.append(v); keep("beside", **v); say(v)
        if b == "records": check(f"{b}, {kind}: a new run after a kill waits for the file, and answers", r["status"] == "completed", v)
        if p.enc: continue
        [x.join() for x in others]; late = time.time() + (60 if b == "records" else 20); ends = [p.settled(x["run"], max(0, late - time.time())) if x["run"] else ("not sent", None) for x in [cut, *more]]; v = {"build": b, "kind": kind, "how": "seven runs of the project cut by that kill", "ended": ends}; BESIDE.append(v); keep("beside", **v); say(v)
        if b == "records": check(f"{b}, {kind}: each run that the kill cut ends, none refused its project", all(x in ("completed", "failed", "canceled", "not sent") and "scope" not in str(why) and "private" not in str(why) for x, why in ends), v)
LARGE = []
def large(b):
    build(b); say(f"== {b}, two runs with large outputs that end together"); p = project(b, "plain"); d = OUT / "big"; fresh = not d.exists(); d.mkdir(exist_ok=True); p.run(short(), 60)
    if fresh:
        shutil.copy(Path(__file__).parent / "big.wasm", d / "module.wasm")
        (d / "cozy.toml").write_text('[package]\nname = "journeys/big"\nversion = "0.1.0"\nsummary = "Answers with seven files of 32 MB"\n\n[[functions]]\nname = "big"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [' + ", ".join('{ name = "f%d", type = { asset = "video" } }' % i for i in range(7)) + "]\n")
        must(cozy("package", "build", d, "--json"), "cozy package build"); shutil.copy(d / "manifest.json", d / "interface.json")
    def one(n, into):
        t = time.time(); q = subprocess.Popen([COZY, "run", f"{d}/module.wasm/big", f"input={n}", "--json"], cwd=p.dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); late = threading.Timer(120, q.kill); late.start(); rid, end, at, files, kinds = None, {}, None, [], {}
        for l in q.stdout:
            try: v = json.loads(l); r = v.get("run")
            except (ValueError, AttributeError): continue
            now = round(time.time() - t, 2); kinds.setdefault(str(v.get("type")), [now, now, 0])[1:] = [now, kinds.get(str(v.get("type")), [0, 0, 0])[2] + 1]
            if not at and str(v.get("type")).endswith("output_item.added"): files.append(time.time())
            if isinstance(r, dict):
                rid = rid or r.get("id")
                if r.get("status") in ("completed", "failed", "canceled") and not at: end, at = r, time.time()
        q.wait(); late.cancel(); into.append({"n": n, "run": rid, "status": end.get("status"), "reason": end.get("reason"), "asked": t, "at": at or time.time(), "took_s": round((at or time.time()) - t, 2), "files_told": len(files), "events_first_last_count": kinds, "last_file_to_end_s": round((at or time.time()) - files[-1], 2) if files else None, "stderr": q.stderr.read()[-300:]})
    def whole(v):
        """Its seven files as they come out of the project are those it made."""
        to = OUT / "files"; shutil.rmtree(to, ignore_errors=True); o = cozy("run", "show", v["run"], "-o", to, "--json", cwd=p.dir); at = v["n"] << 32; size = 1 << 22
        want = {hashlib.sha256(array.array("Q", range(at + i * size, at + (i + 1) * size)).tobytes()).hexdigest() for i in range(7)}; got = {hashlib.sha256(f.read_bytes()).hexdigest() for f in to.rglob("*") if f.is_file()}; shutil.rmtree(to, ignore_errors=True); return want <= got or f"{len(want & got)} of 7: {o.stderr[-300:]}"
    first = (1 + sorted({"rc", "records"}).index(b)) * 100; alone, runs = [], []; one(first, alone); keep("large", build=b, how="alone", **alone[0]); say(alone[0]); beside, gaps = [], []
    for turn in range(3):
        two = []; both = [threading.Thread(target=one, args=(first + 1 + turn * 2 + i, two)) for i in range(2)]; [x.start() for x in both]
        while any(x.is_alive() for x in both): r = p.run(short(), 60, bound=60); beside.append((r["status"], r["first"] and round(r["first"], 2), r["tail"] and round(r["tail"], 2)))
        [x.join() for x in both]; runs += two; gaps.append(round(abs(two[0]["at"] - two[1]["at"]), 2)); [keep("large", build=b, how="two at once", **x) for x in two]
    idle = [p.run(short(), 60, bound=60) for _ in range(3)]
    v = {"build": b, "alone_s": alone[0]["took_s"], "two_at_once_s": [x["took_s"] for x in runs], "last_file_to_end_s": {"alone": alone[0]["last_file_to_end_s"], "two": [x["last_file_to_end_s"] for x in runs]}, "files_told": [x["files_told"] for x in alone + runs], "between_their_ends_s": gaps, "statuses": [x["status"] for x in runs], "files_whole": [whole(x) for x in alone + runs], "short_answers_beside": "status, s to the first word, s from the last word to the end", "beside": beside, "with_nothing_beside": [(r["status"], r["first"] and round(r["first"], 2), r["tail"] and round(r["tail"], 2)) for r in idle]}; LARGE.append(v); keep("large", **v); say(v); say("what a reader was told, and when:", runs[-1]["events_first_last_count"])
    check(f"{b}: two runs with large outputs that end together complete, their files whole", all(x["status"] == "completed" for x in alone + runs) and all(x is True for x in v["files_whole"]), (v, [x["reason"] or x["stderr"] for x in runs]))
    check(f"{b}: the answers beside them complete", all(x[0] == "completed" for x in beside), beside)
def table(rows, head): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])
def told():
    md = ["The RC, #5660 (`records`) and cl-1541 on it (`apart`, where it's there), medians; each turn on its own line.\n"]; rows = []
    for turn, b in enumerate(ROUNDS, 1):
        for kind in A.kinds.split():
            of = lambda path, k: [x[k] for x in SPEED if (x["build"], x["turn"], x["kind"], x["path"]) == (b, turn, kind, path) and x.get(k)]; mid = lambda v: round(statistics.median(v), 1) if v else "none"; m = [x for x in SPEED if (x["build"], x["turn"], x["kind"], x["path"]) == (b, turn, kind, "memory")]
            rows.append([turn, b, kind, mid(of("short", "first_ms")), mid(of("400 tokens", "tok_s")), mid(of("1,500 tokens", "tok_s")), mid([max(of(x, "longest_ms")) for x in ("400 tokens", "1,500 tokens") if of(x, "longest_ms")]), m and m[0]["gpu_mib"], m and m[0]["ram_mib"]])
    md += [table(rows, ["Turn", "Build", "Project", "First word, ms", "Tokens/s, 400", "Tokens/s, 1,500", "Longest pause, ms", "Card, MiB", "Memory, MiB"]), "", table([[v["build"], v["kind"], v["read"], v["kept"], v["status"], v["reason"], v.get("next")] for v in CUT], ["Cut at its half", "Project", "Characters read", "Kept", "Status", "Reason", "Asked for its first sentence"]), ""]
    md += [table([[v["build"], v["kind"], v["how"], v["other_program"], v.get("told", ""), v.get("first_after_release_s", ""), v.get("longest_ms", ""), v["status"]] for v in HELD], ["Held", "Project", "How", "The other program", "What the reader was told", "First word after release, s", "Longest pause, ms", "Status"]), "", *(json.dumps(v) for v in BESIDE + LARGE), "", "Failed: " + ("; ".join(BAD) or "nothing")]
    (OUT / "card.md").write_text("\n".join(md) + "\n"); print("\n".join(md), flush=True)
def main():
    need = sorted({*ROUNDS, "rc", "records"}); lacks = [b for b in need if not (BINS / b).is_file()]
    if lacks: raise SystemExit(f"no build {lacks} in {BINS}")
    if "encrypted" in A.kinds and not FUSE: raise SystemExit("this machine can't mount an encrypted project: it lacks /dev/fuse or fusermount3")
    say("projects:", A.kinds, "" if FUSE else "(no /dev/fuse here, so no encrypted one)")
    if not A.stand_in: say("on the card before:", smi("--query-gpu=memory.used"), "MiB,", smi("--query-compute-apps=pid,name,used_memory"))
    if mine(): raise SystemExit(f"this user already runs cozy, and it isn't ours to stop: {mine()}")
    if os.environ.get("COZY_HOME"): raise SystemExit("COZY_HOME is set; it must not be")
    say(*[f"{b} {subprocess.run([BINS / b, '--version'], capture_output=True, text=True).stdout.strip()}" for b in need], *smi("--query-gpu=name,driver_version,memory.total"), "cores", os.cpu_count())
    t = time.time()
    try:
        for b in need if not A.stand_in else ():
            build(b); r = project(b, "plain").run(short(), 60, bound=1500); check(f"{b}: the model is there and answers", r["status"] == "completed", r); project(b, "plain").run(long(), 400); say(f"{b}: its first answer took {r['took']:.0f} s, with whatever had to be downloaded")
        if BAD: raise SystemExit("so nothing was measured")
        t = time.time(); parts = A.parts.split(); [speed(b, i) for i, b in enumerate(ROUNDS, 1) if "speed" in parts]; [f(b) for f in (large, beside, held, cut) if f.__name__ in parts for b in ("rc", "records")]
    except BaseException as error: BAD.append(f"it ended early: {type(error).__name__} {str(error)[:300]}"); raise
    finally:
        for (kind, n), l in WORDS.items(): say(f"question {n}, {kind}: {len({x for _, x in l})} different answers in {len(l)} turns", [(b, len(x), hex(hash(x) & 0xffff)) for b, x in l])
        say(f"the measuring took {(time.time() - t) / 60:.1f} min"); told(); [p.gone() for p in P.values()]; stop(); left = mine(); say("left running:", left or "nothing", "| on the card:", smi("--query-compute-apps=pid") or "nothing")
    raise SystemExit(1 if BAD else 0)
if __name__ == "__main__": main()
