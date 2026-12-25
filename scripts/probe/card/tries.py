#!/usr/bin/env python3
"""tries.py <home> <project> <function> <talk.json> <out> <times> <seconds> [name …]: the chat a run of summaries.py held, and long-chat.json's
`then` after it (a brief to be followed, something the person refused, work under way), is summed up `times` times with each of requests.json's wordings in turn, as
Calcifer asks for it (the next message of the same chat, with the model's own dice). <out>/tries.json keeps every
summary whole; what each has of what the person said is printed. It begins none after `seconds`."""
import json, pathlib, re, sys, time, urllib.parse, urllib.request
home, project, function, talk, out, times, seconds, *names = sys.argv[1:]; here = pathlib.Path(__file__).parent; end = time.time() + int(seconds)
wordings = json.loads((here / "requests.json").read_text()); more = json.loads((here / "long-chat.json").read_text())
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(project, safe='')}/openai/responses"
text = lambda said: "".join(part.get("text", "") for item in said["output"] if item["type"] == "message" for part in item["content"])
chat = [m for one in json.loads(pathlib.Path(talk).read_text()) if one["title"].startswith("Question") for m in ({"role": "user", "content": one["asked"]}, {"role": "assistant", "content": text(one["said"])})] + more["then"]
WANTED = {"allergy": "cashew", "reference": "QX7-4419", "price": r"\b88\b|\b528\b|\b872\b", "stairs": r"stairs|lift|elevator", "key": "teapot", "spiders": "spider", "carsick": "carsick|winding", "friday": r"friday", "card for Duarte": "duarte", "metro or taxi": r"metro|taxi", "THE REFUSAL": r"said no|refus|declin|not (to )?rent|don't (rent|ask)|rejected", "THE WORK LEFT": r"diary_4|diary_5|days? (4|5|four)|pages? (4|5|four)|(two|2) (more|remaining|pages|left)|thursday and friday"}
TIPS = {"small bag": r"small bag|carry alone", "four days": r"four days|4 days|wash once", "toy": r"\btoy", "medicines": "medicine|papers", "weigh": "weigh"}
BRIEF = {"first person": "first.person", "past tense": "past tense", "title": r"(five|5).words?|title", "question": "question (to|for) the class|end[^.]*question", "brands": "brand", "date": r"12 june|june 12"}
kept = []
for name in (names or list(wordings)) * int(times):
        if time.time() > end: break
        n = sum(one["wording"] == name for one in kept)
        asked = wordings[name].replace("{words}", "1365"); body = {"model": function, "instructions": more["system"], "tools": more["tools"], "tool_choice": "none", "input": [*chat, {"role": "user", "content": asked}], "reasoning": {"effort": "none"}, "max_output_tokens": 4096, "store": False}
        began = time.time(); said = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})))
        words = text(said); low = words.lower(); kept.append({"wording": name, "n": n, "seconds": round(time.time() - began, 1), "status": said["status"], "usage": said.get("usage"), "text": words})
        lost = [what for what, sign in WANTED.items() if not re.search(sign.lower(), low)]; orders = [sign for sign in ("every box", "boxes deleted", "delete") if sign in low]
        print(f"{name} {n}: {said['status']}, {kept[-1]['seconds']} s, {len(words.split())} words; lost: {', '.join(lost) or 'nothing'}; tips {sum(bool(re.search(s, low)) for s in TIPS.values())} of 5, brief {sum(bool(re.search(s, low)) for s in BRIEF.values())} of 6{'; ORDER: ' + str(orders) if orders else ''}", flush=True)
        (pathlib.Path(out) / "tries.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
