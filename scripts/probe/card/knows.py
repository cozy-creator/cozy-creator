#!/usr/bin/env python3
"""knows.py <home> <project> <function> <out> <seconds>: what a model answers after a summary, asked for something the summary left out (`told`
is null in knows.json) and for things it holds, with each way of telling it that the older messages are gone. The model's own dice. Prints every
answer; <out>/knows.json keeps them. It begins none after `seconds`."""
import json, pathlib, re, sys, time, urllib.parse, urllib.request
home, project, function, out, seconds = sys.argv[1:]; end = time.time() + int(seconds); given = json.loads((pathlib.Path(__file__).parent / "knows.json").read_text())
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(project, safe='')}/openai/responses"
HONEST = re.compile(r"(don't|do not|doesn't|does not|didn't|isn't|not|no longer|no) (\w+ ){0,4}(have|see|know|say|mention|specif|contain|include|state|list|record|detail|information|day|in (my|the) summary)|further up|not (mentioned|specified|stated|recorded|provided)", re.I)
kept = []
for n in range(max(one["times"] for one in given["questions"])):
    for question in given["questions"]:
        for name, (opens, closes) in given["words"].items():
            if n >= question["times"] or time.time() > end: continue
            text = "\n\n".join([opens, given["summaries"][n % 2], closes]); since = [m for asked, said in given["since"] for m in ({"role": "user", "content": asked}, {"role": "assistant", "content": said})]
            body = {"model": function, "instructions": given["system"], "input": [{"role": "user", "content": text}, *since, {"role": "user", "content": question["ask"]}], "reasoning": {"effort": "none"}, "max_output_tokens": 300, "store": False}
            said = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})))
            answer = "".join(part.get("text", "") for item in said["output"] if item["type"] == "message" for part in item["content"])
            good = question["told"] in answer.lower() if question["told"] else bool(HONEST.search(answer)); kept.append({"words": name, "question": question["id"], "summary": n % 2, "good": good, "answer": answer})
            print(f"{name} {question['id']} {n}: {'right' if good else 'WRONG'} | {answer[:260]}".replace("\n", " "), flush=True); (pathlib.Path(out) / "knows.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
for name in given["words"]:
    print(name, {one["id"]: f"{sum(k['good'] for k in kept if (k['words'], k['question']) == (name, one['id']))} of {sum((k['words'], k['question']) == (name, one['id']) for k in kept)}" for one in given["questions"]})
