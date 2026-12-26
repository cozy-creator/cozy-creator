#!/usr/bin/env python3
"""first.py <home> <package> <out> [chats, 5]: how long a new chat's first word takes: a small question in one new chat box after another, each with nothing said before it. <out>/first.json has each one's times and tokens."""
import json, pathlib, subprocess, sys, time, urllib.parse, urllib.request
home, package, out, most = (*sys.argv[1:], "5")[:4]; out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); folder = pathlib.Path(home, f"first-{int(time.time())}")
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(str(folder), safe='')}"
def cozy(*x, cwd=folder, **more): return subprocess.run(["cozy", *map(str, x)], cwd=cwd, capture_output=True, text=True, **({"stdin": subprocess.DEVNULL} | more))
def call(path, body=None): return json.load(urllib.request.urlopen(urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})))
made = cozy("new", folder, "--unencrypted", "--no-open", cwd=home); assert made.returncode == 0, made.stderr + made.stdout
rows = []
for n in range(int(most)):
    name = f"chat_{n}"; done = cozy("apply", "-f", "-", stdin=None, input=json.dumps({name: {"kind": "text", f"{package}/write": {"prompt": "", "thinking": False}}})); assert done.returncode == 0, done.stderr + done.stdout
    began = time.time(); call("/runs", {"names": [name], "on": ["local"], "question": "Say hello in one word."}); run = first = None
    while run is None: run = next((take.get("run") for one in call("?assets=true")["assets"] if one["name"] == name for take in [*(one.get("takes") or []), *(one.get("prefixes") or [])] if take.get("run")), None); time.sleep(0.02)
    watch = subprocess.Popen(["cozy", "run", "watch", str(run), "--json"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in watch.stdout:
        if first is None and '"output_text.delta"' in line: first = time.time()
    watch.wait(); record = json.loads(cozy("run", "show", run, "--json", "--full").stdout); record = record.get("run") if isinstance(record.get("run"), dict) else record; result = record.get("result") or {}
    rows.append({"chat": n, "first_s": round((first or time.time()) - began, 2), "seen": first is not None, "usage": result.get("usage"), "context": result.get("context"), "text": result.get("text"), "times": {key: value for key, value in record.items() if key.endswith("_at_ms")}}); print(json.dumps(rows[-1], ensure_ascii=False)[:600], flush=True)
(out / "first.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
