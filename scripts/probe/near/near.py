#!/usr/bin/env python3
"""near.py <step> <home> <project> <out> …: how close the 9B's answer was in the check before a deletion, and whether its numbers are nearer llama.cpp's since #6186 (cl-1816). A build says what it says through `cozy run`; `last` needs one that writes a prompt's tokens and last logits into <the worker's home>/last (last.py).
take: the check's own question, as the last chat of whole.py's `refused` sent it, into <out>/check.json. seeds <model> [count, 100]: that question at temperature 0 three times, then so often at temperature 1, each with its seed. last <model>: 20 prompts of some 2,000 tokens, that question the first.
llama <server> <out of a build>…: a llama-server on the same GGUF is asked the same tokens; its 40 likeliest next words are held against each build's, and it answers the question with 100 seeds itself.
Rules, written before the run: about 45 against 55 answers is an edge, 5 against 95 means that the numbers moved. The newer build is right if its 40 likeliest words are on average over the 20 prompts no further off llama.cpp's than the older one's."""
import array, concurrent.futures, json, math, os, pathlib, random, re, subprocess, sys, time, urllib.request
step, home, project, out, *more = sys.argv[1:]; out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); here = pathlib.Path(__file__).resolve().parent; shared = pathlib.Path("/opt/fit/check.json")
def say(text): print(f"{time.strftime('%T', time.gmtime())} {text}", flush=True)
def cozy(*x, cwd=project): return subprocess.run(["cozy", *map(str, x)], cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
def parsed(text):
    for line in reversed(text.splitlines()):
        try: record = json.loads(line)
        except ValueError: continue
        record = record.get("run") if isinstance(record.get("run"), dict) else record
        if isinstance(record, dict) and (record.get("result") or record.get("request")): return record
def check(): given = json.loads(shared.read_text()); return given["target"], given["input"]
def ask(target, body, model, name):
    at = out / f"{name}.input.json"; at.write_text(json.dumps(body, ensure_ascii=False)); done = cozy("run", target, "--on", "local", "--input", at, *(["--model", f"model={model}"] if model != "-" else []), "--json"); at.unlink(); record = parsed(done.stdout) or {}
    result = record.get("result") or {}; text = result.get("text") or (result.get("texts") or [None])[0]; return {"text": text, "usage": result.get("usage"), "error": None if text is not None else (done.stderr or done.stdout)[-600:]}
def asked(text):
    try: return json.loads(text)["asked"]
    except (TypeError, ValueError, KeyError): return None
def count(texts):
    said = [asked(text) for text in texts]; return {"none": sum(one == [] for one in said), "all": sum(one is not None and len(one) == 7 for one in said), "some": sum(one is not None and 0 < len(one) < 7 for one in said), "unread": sum(one is None for one in said)}
if step == "take":
    newest = max(pathlib.Path(home).glob("own-*"), key=lambda one: one.stat().st_mtime)
    for n in range(1, 30):
        record = parsed(cozy("run", "show", n, "--json", "--full", cwd=newest).stdout) or {}; given = (record.get("request") or {}).get("input") or {}
        if "asked" in ((given.get("schema") or {}).get("properties") or {}): shared.write_text(json.dumps({"target": record["target"].split("@")[0], "input": given}, ensure_ascii=False)); say(f"run {n} of {newest.name}, {record['target']}: {record['result'].get('usage')} {record['result'].get('text')}"); say(f"fields: {', '.join(given)}"); sys.exit(0)
    sys.exit("no check in that project")
elif step == "seeds":
    model, times = more[0], int((more[1:] or ["100"])[0]); target, body = check(); zero = [ask(target, body | {"temperature": 0}, model, "zero") for _ in range(3)]
    for one in zero: say(f"temperature 0: {one['usage']} {one['text'] or one['error']}")
    with concurrent.futures.ThreadPoolExecutor(4) as pool: many = list(pool.map(lambda seed: ask(target, body | {"temperature": 1.0, "seed": seed}, model, f"seed{seed}"), range(1, times + 1)))
    (out / "seeds.json").write_text(json.dumps({"model": model, "zero": zero, "many": many}, ensure_ascii=False, indent=1)); unread = sum(one["text"] is None for one in many); say(f"{model}, {times} seeds: {count([one['text'] for one in many])}; first errors: {[one['error'] for one in many if one['error']][:2]}"); sys.exit(unread > 5)
elif step == "last":
    target, body = check(); body |= {"temperature": 0, "max_tokens": 8}; lines = [line for turn in json.loads((here.parent / "long-chat.json").read_text())["turns"] for line in re.split(r"(?<=[.!?])\s+", turn) if len(line) > 30]; dice = random.Random(1816)
    prose = lambda n: "\n".join(dice.sample(lines, n)); asks = ["What is this about? Say it in one sentence.", "Which sentence is the most surprising, and why?", "Write the next sentence.", "Is anything here wrong?", "Fasse das in zwei Sätzen zusammen."]
    code = (here / "near.py").read_text(); questions = [prose(70) + "\n\n" + asks[n % 5] for n in range(9)] + [code[n * 900:n * 900 + 5200] + "\n\n" + ask_ for n, ask_ in enumerate(("What does this do?", "Find a mistake in it.", "Which function is called last?"))]
    cases = [row["text"] for row in json.loads((here.parent / "own/results-3/qwen3.5-counted/own.json").read_text()) if row["id"] in ("y03", "y12", "n04", "n11", "o05", "t02", "z08")]
    bodies = [(target, body)] + [(target.rsplit("/", 1)[0] + "/ask", {"messages": [{"role": "user", "text": text}], "thinking": False, "temperature": 0, "max_tokens": 1}) for text in questions] + [(target, body | {"prompt": text}) for text in cases]
    # A worker's home is a folder of its own in the engine's.
    ask(target, body, more[0], "first"); folders = [one / "last" for one in pathlib.Path(home, ".cozy").rglob("executor-home")]; assert folders, "no executor-home"
    for folder in folders: folder.mkdir(exist_ok=True); [one.unlink() for one in folder.iterdir()]
    answers = [ask(*one, more[0], "last") for one in bodies]; written = [one for folder in folders for one in folder.iterdir()]; ids = sorted(one for one in written if one.suffix == ".ids")
    (out / "last.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1)); [os.replace(one, out / one.name) for one in written]; say(f"{len(bodies)} prompts, {len(ids)} written down, of {[array.array('I', (out / one.name).read_bytes()).__len__() for one in ids]} tokens; errors {[one['error'] for one in answers if one['error']][:2]}"); sys.exit(len(ids) != len(bodies))
elif step == "llama":
    server, builds = more[0], [pathlib.Path(one) for one in more[1:]]
    def post(body): return json.load(urllib.request.urlopen(urllib.request.Request(server + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
    rows = []
    for n in range(20):
        each = [array.array("I", (build / f"{n:04}.ids").read_bytes()).tolist() for build in builds]
        if any(ids != each[0] for ids in each): say(f"prompt {n}: the builds had other tokens"); continue
        there = post({"prompt": each[0], "n_predict": 1, "temperature": 0, "n_probs": 40, "cache_prompt": False})["completion_probabilities"][0]["top_logprobs"]; row = {"n": n, "tokens": len(each[0]), "llama": there[0]["token"]}
        for build in builds:
            logits = array.array("f", (build / f"{n:04}.f32").read_bytes()); top = max(logits); norm = top + math.log(sum(math.exp(v - top) for v in logits)); off = [abs(logits[one["id"]] - norm - one["logprob"]) for one in there]
            row[build.parent.name if build.name == "last" else build.name] = {"mean": sum(off) / len(off), "most": max(off), "odds": sum(abs(math.exp(logits[one["id"]] - norm) - math.exp(one["logprob"])) for one in there) / 2, "same_first": logits.index(top) == there[0]["id"]}
        rows.append(row); say(json.dumps(row, ensure_ascii=False))
    names = [key for key in rows[0] if key not in ("n", "tokens", "llama")]
    for name in names: say(f"{name}: off by {sum(row[name]['mean'] for row in rows) / len(rows):.4f} on average over {len(rows)} prompts, {max(row[name]['most'] for row in rows):.3f} at most; the odds by {sum(row[name]['odds'] for row in rows) / len(rows):.4f}; the same first word {sum(row[name]['same_first'] for row in rows)} times")
    if len(names) == 2: say(f"{names[1]} is nearer in {sum(row[names[1]]['mean'] < row[names[0]]['mean'] for row in rows)} of {len(rows)}")
    ids = array.array("I", (builds[0] / "0000.ids").read_bytes()).tolist(); schema = check()[1]["schema"]; zero = post({"prompt": ids, "temperature": 0, "n_predict": 300, "json_schema": schema})["content"]; say(f"llama.cpp at temperature 0: {zero}")
    many = [post({"prompt": ids, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": seed, "n_predict": 300, "json_schema": schema, "cache_prompt": True})["content"] for seed in range(1, 101)]
    (out / "llama.json").write_text(json.dumps({"rows": rows, "zero": zero, "many": many}, ensure_ascii=False, indent=1)); say(f"llama.cpp, 100 seeds: {count(many)}")
