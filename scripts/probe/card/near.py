#!/usr/bin/env python3
"""near.py <home> <project> <function> <another function> <out> <share of the room> …: how a conversation does that takes such a share of what its card
has room for: the time to its first word when all of it is read, for a short question after it, and again once another model has had the card; and the
tokens per second of an answer of some 200 tokens. <out>/near.json keeps it."""
import json, pathlib, random, re, sys, time, urllib.parse, urllib.request
home, project, function, other, out, *shares = sys.argv[1:]; here = pathlib.Path(__file__).parent; kept, last = [], {}
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(project, safe='')}/openai/responses"
lines = [line for turn in json.loads((here / "long-chat.json").read_text())["turns"] for line in re.split(r"(?<=[.!?])\s+", turn) if len(line) > 30]

def ask(title, given, after=None, model=function, most=300):
    body = {"model": model, "input": given, "previous_response_id": after, "stream": True, "max_output_tokens": most, "reasoning": {"effort": "none"}}; began = time.time(); first = done = None
    for line in urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})):
        if not line.startswith(b"data: {"): continue
        event = json.loads(line[6:])
        if event["type"] == "response.output_text.delta": first = first or time.time(); done = time.time()
        if event["type"] in ("response.completed", "response.failed", "response.incomplete"): said = event["response"]
    use = said.get("usage") or {}; wrote = use.get("output_tokens") or 0; cached = (use.get("input_tokens_details") or {}).get("cached_tokens")
    one = {"title": title, "status": said["status"], "read": use.get("input_tokens"), "cached": cached, "wrote": wrote, "first_word_s": round((first or time.time()) - began, 2), "tokens_per_s": round((wrote - 1) / (done - first), 1) if done and done > first else None, "error": said.get("error")}
    kept.append(one); print(time.strftime("%T", time.gmtime()), json.dumps(one), flush=True); (pathlib.Path(out) / "near.json").write_text(json.dumps(kept, indent=1)); last["said"] = said; return said

def diary(count, seed): dice = random.Random(seed); return "\n".join(f"Entry {n}: {dice.choice(lines)}" for n in range(1, count + 1))
def room():
    found = [int(n) for at in pathlib.Path(home, ".cozy").rglob("*.log*") for n in re.findall(r"a conversation can get this long.*?room=(\d+)", re.sub(r"\x1b\[[0-9;]*m", "", at.read_text(errors="replace")))]
    return found[-1] if found else None

ask("a page", diary(400, 0) + "\n\nIn one sentence, what is this?"); each = kept[-1]["read"] / 400; most = room(); print("room", most, "tokens an entry", round(each, 1), flush=True)
for share in shares:
    count = int((most or 131072) * float(share) / each)
    whole = ask(f"{share} of the room, all of it read", diary(count, share) + "\n\nIn one sentence, what is this?")
    longer = ask("a short question after it, a long answer", "Tell me in about 150 words what the entries are about.", whole["id"])
    short = ask("a short question after it", "What is the number of the last entry?", longer["id"])
    ask("another model's answer", "Say hello in one word.", None, other, 16)
    ask("a short question after the other model's", "And the number of the first one?", short["id"])
