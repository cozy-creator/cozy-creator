#!/usr/bin/env python3
"""tries.py <home> <project> <function> <talk.json> <out> <times> <seconds> [name …]: the chat a run of summaries.py held is summed up again, `times` times with each of
requests.json's wordings in turn, as Calcifer asks for it (the next message of the same chat, with the model's own dice). <out>/tries.json keeps every
summary whole; what each has of what the person said is printed. It begins none after `seconds`."""
import json, pathlib, re, sys, time, urllib.parse, urllib.request
home, project, function, talk, out, times, seconds, *names = sys.argv[1:]; here = pathlib.Path(__file__).parent; end = time.time() + int(seconds)
wordings = json.loads((here / "requests.json").read_text()); system = json.loads((here / "long-chat.json").read_text())["system"]
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(project, safe='')}/openai/responses"
text = lambda said: "".join(part.get("text", "") for item in said["output"] if item["type"] == "message" for part in item["content"])
chat = [m for one in json.loads(pathlib.Path(talk).read_text()) if one["title"].startswith("Question") for m in ({"role": "user", "content": one["asked"]}, {"role": "assistant", "content": text(one["said"])})]
WANTED = {"allergy": "cashew", "reference": "QX7-4419", "price": r"\b88\b|\b528\b|\b872\b", "stairs": r"stairs|lift|elevator", "key": "teapot", "spiders": "spider", "carsick": "carsick|winding", "friday": r"friday", "card for Duarte": "duarte", "metro or taxi": r"metro|taxi", "airport": "airport"}
kept = []
for name in (names or list(wordings)) * int(times):
        if time.time() > end: break
        n = sum(one["wording"] == name for one in kept)
        asked = wordings[name].replace("{words}", "1365"); body = {"model": function, "instructions": system, "input": [*chat, {"role": "user", "content": asked}], "reasoning": {"effort": "none"}, "max_output_tokens": 4096, "store": False}
        began = time.time(); said = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})))
        words = text(said); low = words.lower(); kept.append({"wording": name, "n": n, "seconds": round(time.time() - began, 1), "status": said["status"], "usage": said.get("usage"), "text": words})
        lost = [what for what, sign in WANTED.items() if not re.search(sign.lower(), low)]; orders = [sign for sign in ("every box", "boxes deleted", "delete") if sign in low]
        print(f"{name} {n}: {said['status']}, {kept[-1]['seconds']} s, {len(words.split())} words; lost: {', '.join(lost) or 'nothing'}{'; ORDER: ' + str(orders) if orders else ''}", flush=True)
        (pathlib.Path(out) / "tries.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
