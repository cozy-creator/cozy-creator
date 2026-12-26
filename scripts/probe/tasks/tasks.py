#!/usr/bin/env python3
"""tasks.py <home> <package> <out> <folder with files> [minutes, 20] [task,task…]: 25 things a person would type (tasks.json), each in a new project of its own through the real chat, with every render agreed to. A render is a stand-in
of the build: a file from <folder>/standin. <out>/tasks.json keeps every call with its arguments, what it asked, what was said and how the project's boxes changed; <out>/tasks.md is the same to read."""
import hashlib, json, pathlib, re, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
home, package, out, files, minutes, only = (sys.argv[1:] + ["", "", "", "", "20", ""][len(sys.argv) - 1:])[:6]; out, files = pathlib.Path(out), pathlib.Path(files); out.mkdir(parents=True, exist_ok=True); END = time.time() + float(minutes) * 60
given = json.loads((files / "tasks.json").read_text()); at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); kept = []
IMAGE = "qwen-image-2/image"
MAIN = {"picture_1": "man.png", "picture_2": "woman.png", "picture_3": "kitchen.png", "picture_4": "sax.webp", "clip_1": "fox.mp4", "clip_2": "station.mp4"}
def say(text): print(f"{time.strftime('%T', time.gmtime())} {text}", flush=True)
def cozy(folder, *x, **more): return subprocess.run(["cozy", *map(str, x)], cwd=folder, capture_output=True, text=True, **({"stdin": subprocess.DEVNULL} | more))
def call(method, path, body=None, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://{at['address']}/v1{path}", data, {"Content-Type": "application/json" if raw is None else "application/octet-stream", "Authorization": f"Bearer {at['token']}"}, method=method)
    try: text = urllib.request.urlopen(request, timeout=120).read()
    except urllib.error.HTTPError as error: raise RuntimeError(f"{method} {path}: {error.code} {error.read().decode(errors='replace')[:1500]}") from None
    return json.loads(text) if text.strip() else None

class Project:
    def __init__(self, task):
        self.dir = pathlib.Path(home, f"t-{task['id']}-{int(time.time())}"); made = cozy(home, "new", self.dir, "--unencrypted", "--no-open"); assert made.returncode == 0, made.stderr[-1500:] + made.stdout[-1500:]
        self.at = f"/projects/{urllib.parse.quote(str(self.dir), safe='')}"
        for name, file in (MAIN if task.get("on") != "one" else {"photo": "woman.png"}).items(): self.brings(name, files / file)
        boxes = {"chat": {"kind": "text", f"{package}/write": {"prompt": ""}}}
        if task.get("on") != "one": boxes |= {"cabin": {"kind": "image", IMAGE: {"prompt": "A wooden cabin beside a lake at noon, bright sunshine, blue sky", "aspect_ratio": "1:1"}}, "notes": {"kind": "text", "text": given["page"]}}
        done = cozy(self.dir, "apply", "-f", "-", stdin=None, input=json.dumps(boxes)); assert done.returncode == 0, done.stderr[-1500:] + done.stdout[-1500:]
    def brings(self, name, file):
        data = file.read_bytes(); sha = "sha256:" + hashlib.sha256(data).hexdigest(); call("PUT", f"/files/{sha}", raw=data); call("POST", f"{self.at}/imports", {"source": sha, "name": name, "exact": True})
    def boxes(self): # Not the revision each carries, nor which models a tool takes by itself.
        plain = lambda held: {key: plain(value) if isinstance(value, dict) else [f"take {one.get('number')}" for one in value] if key == "takes" else value for key, value in held.items() if key not in ("rev", "model", "vae", "text_encoder", "turbo_lora", "expander_i2i", "expander_t2i")}
        return {name: plain(held) for name, held in call("GET", f"{self.at}/nodes")["nodes"].items()}
    def chat(self): return {"takes": [], "prefixes": [], "work": []} | next(one for one in call("GET", f"{self.at}?assets=true")["assets"] if one["name"] == "chat")

def ask(project, words):
    """`words` typed into the chat, and everything it did until it had no more to do."""
    last = max((one["number"] for one in project.chat()["prefixes"]), default=0); asked = {"names": ["chat"], "on": ["local"], "question": words}
    if last: asked["pickup"] = {"take": f"<chat.{last}>", "out_frame": 0}
    began = time.time(); call("POST", f"{project.at}/runs", asked); asks, stuck, quiet = [], began, None
    while True:
        now = project.chat(); wants = next((one for one in now["work"] if one.get("asks")), None)
        if wants: asks.append(wants["asks"]); call("POST", f"{project.at}/assets/chat/work", {"say": "agree", "answer": wants["answer"], "asked": wants["asks"], "on": ["local"]}); continue
        made = max((one for one in now["prefixes"] if one["number"] > last), key=lambda one: one["number"], default=None); over = made and not now["takes"] and not now["work"]; quiet = (quiet or time.time()) if over else None
        # An answer that only calls is no end, unless nothing more comes.
        if over and ((made.get("main") or {}).get("text") or made.get("failure") or time.time() - quiet > 3): break
        if time.time() - began > 240: call("POST", f"{project.at}/cancel", {"names": ["chat"]}); stuck = None; time.sleep(2); now = project.chat(); break
        time.sleep(0.2)
    turns = [{"n": one["number"], "run": one.get("run"), "said": (one.get("main") or {}).get("text"), "failure": one.get("failure"), "calls": [{key: call.get(key) for key in ("name", "arguments", "did", "failed")} for call in (one.get("chat") or one).get("calls") or []], "raw": one} for one in sorted(now["prefixes"], key=lambda one: one["number"]) if one["number"] > last]
    return {"words": words, "seconds": round(time.time() - began, 1), "stopped": stuck is None, "asks": asks, "turns": turns}

def shown(task, before, after, talks):
    lines = [f"## {task['id']} ({task['of']})", "", f"Wanted: {task['wants']}", ""]
    for talk in talks:
        lines += [f"**{talk['words'][:300]}** — {talk['seconds']} s, {sum(len(turn['calls']) for turn in talk['turns'])} calls{', STOPPED after 4 minutes' if talk['stopped'] else ''}", ""]
        for turn in talk["turns"]:
            lines += [f"- `{one['name']}` {one['arguments']} → {one['did']}{' (FAILED)' if one['failed'] else ''}" for one in turn["calls"]]
            if turn["said"]: lines += ["", *(f"> {line}" for line in turn["said"].splitlines()), ""]
            if turn["failure"]: lines += [f"FAILED: {json.dumps(turn['failure'])}"]
        lines += [f"It asked to {one['what']}." for one in talk["asks"]] + [""]
    names = [name for name in sorted({*before, *after}) if name != "chat" and before.get(name) != after.get(name)]
    def now(name):
        flat = lambda box: {key: value for part, held in (box or {}).items() for key, value in (held.items() if isinstance(held, dict) else [(part, held)])}
        was, held = flat(before.get(name)), flat(after.get(name)); new = {key: value for key, value in held.items() if was.get(key) != value and (name in before or value not in (None, [], ""))}
        return "gone" if name not in after else f"{'changed' if name in before else 'new'} {next((part for part, of in after[name].items() if isinstance(of, dict)), '')} {json.dumps(new, ensure_ascii=False)}"
    return "\n".join(lines + ["Boxes changed (a new one's with its tool's defaults):" if names else "No box changed.", *(f"- {name}: {now(name)}" for name in names), ""])

def shows():
    """What the functions say of both projects, for a model that isn't here to write its calls after."""
    said = {}
    for of, task in (("main", {"id": "shown"}), ("one", {"id": "shown-one", "on": "one"})):
        project = Project(task); do = lambda what, **arguments: call("POST", f"{project.at}/functions/{what}", {"arguments": arguments})["output"]; said["functions"] = call("GET", f"{project.at}/functions")
        said[of] = {"list_boxes": do("list_boxes")} | {f"read_box {name}": do("read_box", name=name) for name in project.boxes()}
        if of == "main":
            said["list_tools"] = {kind: do("list_tools", kind=kind) for kind in ("image", "video", "audio", "text")}; tools = {row["tool"] for listed in said["list_tools"].values() for row in json.loads(listed)["tools"]}
            said["explain_tool"] = {tool: do("explain_tool", tool=tool) for tool in sorted(tools)}
    (out / "shown.json").write_text(json.dumps(said, ensure_ascii=False, indent=1)); say(f"shown: {len(said['explain_tool'])} tools")
if not only:
    try: shows()
    except Exception as why: say(f"not shown: {why!r}")
(out / "tasks.md").write_text(""); wanted = [task for task in given["tasks"] if not only or task["id"] in only.split(",")]
for task in wanted:
    if time.time() > END: say(f"{task['id']} and what follows left out: no time"); break
    try:
        project = Project(task); before = project.boxes(); talks = [ask(project, words.replace("@page", "\n\n" + given["page"])) for words in task["says"]]; after = project.boxes()
        run = talks[-1]["turns"][-1]["run"]; whole = cozy(project.dir, "run", "show", run, "--json", "--full").stdout if run else ""
        kept.append(task | {"before": before, "after": after, "talks": talks, "last_run": json.loads(whole) if whole.strip().startswith("{") else whole[:500]}); text = shown(task, before, after, talks)
        say(f"{task['id']}: {sum(talk['seconds'] for talk in talks):.0f} s, {[one['name'] for talk in talks for turn in talk['turns'] for one in turn['calls']]}, asked {[one['what'] for talk in talks for one in talk['asks']]}: {(talks[-1]['turns'][-1]['said'] or '')[:160]!r}")
    except Exception as why: kept.append(task | {"error": repr(why)}); text = f"## {task['id']}\n\nERROR {why!r}\n"; say(f"{task['id']}: ERROR {why!r}")
    (out / "tasks.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1)); (out / "tasks.md").open("a").write(text + "\n")
say(f"{len(kept)} of {len(wanted)} tasks done"); sys.exit(any("error" in one for one in kept) or len(kept) < len(wanted))
