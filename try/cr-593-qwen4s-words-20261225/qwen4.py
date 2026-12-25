#!/usr/bin/env python3
"""cozy-creator#5898 (cr-593) and #5908 (cr-598), the RC against #5908's head, which has #5898 in it: Qwen4 in 4 bits, and the three chats start.

    python3 qwen4.py <dir with the builds `base` and `head`> <dir for the results>

As an ordinary user of the machine, whose Calcifer it stops and starts (as card.py does). It rents nothing. Asks 20 questions at temperature 0, in the
same order to each build just started: ten that both read alike, so their answers have to be the same, and ten with words that only the head reads as
Qwen4's own tokenizer does. Then two of them again, three times each, for the speed, and the next question of a conversation that the base began.
Then the head: a chat with the 9B and one with the 27B, one question each, and Qwen4's original (113.7 GB), which it has to refuse at once.
If one of the ten differs, the base is asked those once more: does it differ from itself? Results: <results>/qwen4.jsonl, qwen4.md."""
import http.client, json, os, shutil, signal, statistics, subprocess, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asks import PLAIN, WORDS

BINS, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); MODEL = "openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"
OUT.mkdir(parents=True, exist_ok=True); H = Path.home(); COZY = str(OUT / "cozy"); DIR = OUT / "projects" / "qwen4"; T0 = time.time(); RAW = open(OUT / "qwen4.jsonl", "a")
def say(*x): print(f"{time.time() - T0:7.1f}", *x, flush=True)
def keep(**v): print(json.dumps(v, ensure_ascii=False), file=RAW, flush=True); return v
def cozy(*x, cwd=H, bound=600):
    p = subprocess.run([COZY, *map(str, x)], cwd=cwd, capture_output=True, text=True, timeout=bound)
    if p.returncode: raise SystemExit(f"cozy {x[0]}: exit {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return json.loads(p.stdout)
def named(p): # the engine gives itself a name of its own, and one that outlives its build would answer for the next
    try: return open(f"/proc/{p}/comm").read().strip() in ("cozy", "calcifer") or os.path.basename(os.readlink(f"/proc/{p}/exe")).startswith("cozy")
    except OSError: return False
def mine(): return [int(d.name) for d in Path("/proc").iterdir() if d.name.isdigit() and named(d.name) and d.exists() and d.stat().st_uid == os.getuid()]
def stop():
    try: os.kill(json.loads((H / ".cozy/run/calcifer.lock.holder").read_text())["pid"], signal.SIGTERM)
    except (OSError, ValueError, KeyError): pass
    end = time.time() + 60
    while mine() and time.time() < end: time.sleep(0.1)
    if mine(): raise SystemExit(f"still running as this user, so not touched: {mine()}")
def build(name):
    """`name` from here on, with the project open. Where Calcifer listens, and the project's id."""
    stop(); shutil.copy(BINS / name, COZY + ".new"); os.chmod(COZY + ".new", 0o755); os.replace(COZY + ".new", COZY)
    if not DIR.exists(): DIR.parent.mkdir(exist_ok=True); cozy("new", DIR, "--unencrypted", "--no-open", "--json")
    v = cozy("open", "--json", cwd=DIR); p = v.get("project") or v; return urlparse(v.get("url") or p["url"]), p["id"]
def answer(at, ask, most=120, after=None, model="qwen4:" + MODEL, bound=900):
    body = {"model": model, "input": ask, "stream": True, "reasoning": {"effort": "none"}, "max_output_tokens": most, "temperature": 0, **({"previous_response_id": after} if after else {})}
    url, project = at; t = time.time(); c = http.client.HTTPConnection(url.hostname, url.port, timeout=bound)
    c.request("POST", f"/v1/projects/{project}/openai/responses", json.dumps(body), {"content-type": "application/json"}); r = c.getresponse()
    if r.status >= 300: raise SystemExit(f"{r.status} {r.read()[:600]}")
    times, said, end = [], "", {}
    for l in r:
        if l.startswith(b"data:") and l[5:].strip() != b"[DONE]":
            v = json.loads(l[5:])
            if v["type"] == "response.output_text.delta": times.append(time.time()); said += v["delta"]
            end = v.get("response") or end
    use = end.get("usage") or {}; n = use.get("output_tokens") or len(times)
    return {"id": end.get("id"), "status": end.get("status"), "error": end.get("error"), "said": said, "asked_tokens": use.get("input_tokens"), "cached": (use.get("input_tokens_details") or {}).get("cached_tokens"), "tokens": n,
            "first_ms": round((times[0] - t) * 1e3) if times else None, "tok_s": round((n - 1) / (times[-1] - times[0]), 1) if len(times) > 1 else None}
class Peak:
    """The most memory the card had in use, all programs' together."""
    def __enter__(s): s.on, s.most = True, 0; s.t = threading.Thread(target=s.look, daemon=True); s.t.start(); return s
    def look(s):
        while s.on:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(); s.most = max([s.most, *(int(x) for x in o if x.isdigit())]); time.sleep(0.3)
    def __exit__(s, *_): s.on = False; s.t.join()
SAID, SPEED, PEAK, TALK = {}, {}, {}, {}; SUM = "What is the sum of the whole numbers from 1 to 125? End with the number." # the RC once ended it with a broken `= 7875**7875**`
def turn(name, asks, more=True):
    at = build(name); say("==", name)
    with Peak() as peak:
        warm = answer(at, "Say hello.", 8); say("ready", warm["status"], warm["first_ms"], "ms")
        for ask in asks:
            v = keep(build=name, ask=ask, **answer(at, ask)); SAID.setdefault(ask, []).append((name, v)); say(v["status"], v["asked_tokens"], v["tok_s"], ask[:50])
        if more:
            for ask in (PLAIN[0], WORDS[0]):
                for _ in range(3): SPEED.setdefault((name, ask), []).append(keep(what="speed", build=name, ask=ask, **answer(at, ask, 300)))
            keep(what="sum", build=name, ask=SUM, **(v := answer(at, SUM, 400))); say("1 to 125:", v["status"], repr(v["said"][-160:]))
            if name == "base": TALK["base"] = [keep(what="talk", build=name, **answer(at, WORDS[2]))]; TALK["base"].append(keep(what="talk", build=name, **answer(at, "Yang mana paling besar?", after=TALK["base"][0]["id"])))
            else: TALK["head"] = [keep(what="talk", build=name, **answer(at, "Yang mana paling besar?", after=TALK["base"][0]["id"]))]
    PEAK[name] = peak.most; say(name, "peak MiB", peak.most)
turn("base", PLAIN + WORDS); turn("head", PLAIN + WORDS)
STARTED, at = [], build("head")
for model in ("qwen3.5:qwen/qwen3.5-9b@0.2.2", "qwen3:llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0", "qwen4:openuncensored/qwen4-35b-a3b-uncensored@0.1.0"):
    t = time.time()
    try: v = answer(at, PLAIN[0], model=model, bound=60 if model.endswith("@0.1.0") and model.startswith("qwen4") else 900); v = f"{v['status']}, {v['said']!r}" + (f", {v['error']}" if v["error"] else "")
    except (SystemExit, OSError) as e: v = f"not answered: {e}"
    STARTED.append(f"- {model}, after {time.time() - t:.1f} s: {v}"); keep(what="started", model=model, said=v); say(STARTED[-1])
other = [ask for ask in PLAIN if SAID[ask][0][1]["said"] != SAID[ask][1][1]["said"]]
if other: say(len(other), "of the ten differ; the base once more"); turn("base", PLAIN, more=False)
stop(); mid = lambda name, ask, k: statistics.median(v[k] for v in SPEED[name, ask] if v[k])
md = [f"Same answer to {len(PLAIN) - len(other)} of the {len(PLAIN)} questions that both read alike." + (f" The base against itself: {sum(SAID[a][0][1]['said'] == SAID[a][2][1]['said'] for a in PLAIN)} of {len(PLAIN)}." if other else ""), "", "| Build | Question | First word, ms | Tokens/s | Peak MiB |", "|---|---|---|---|---|"]
md += [f"| {name} | {ask} | {mid(name, ask, 'first_ms')} | {mid(name, ask, 'tok_s')} | {PEAK[name]} |" for name, ask in SPEED]
md += ["", "**The other chats on the head;** the last one has to be refused:"] + STARTED
md += ["", "**The conversation that the base began:** tokens asked, of them from the cache, answer"] + [f"- {k}: {v['asked_tokens']}, {v['cached']}, {v['said']!r}" for k, l in TALK.items() for v in l]
for ask in other + WORDS: md += ["", f"**{ask}**"] + [f"- {name} ({v['asked_tokens']} tokens): {' '.join(v['said'].split())}" for name, v in SAID[ask]]
(OUT / "qwen4.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); shutil.rmtree(DIR.parent, ignore_errors=True)
bad = [v for l in SAID.values() for _, v in l if v["status"] != "completed" and v["status"] != "incomplete"]; say("DONE", "not completed:", len(bad)); sys.exit(bool(bad))
