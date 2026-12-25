#!/usr/bin/env python3
"""summaries.py <home of the account Calcifer runs in> <project> <function> <out>: its model holds the chat in long-chat.json, one answer after the
other, and sums it up when asked to. The two questions `after` are asked of the whole chat and, one after the other, of what the summary leaves.
<out>/talk.json has every request's answer whole, <out>/talk.md all of it to be read."""
import base64, json, os, pathlib, sys, time, urllib.error, urllib.parse, urllib.request
home, project, function, out = sys.argv[1:]; out = pathlib.Path(out); chat = json.loads((pathlib.Path(__file__).parent / "long-chat.json").read_text())
at = json.loads((pathlib.Path(home) / ".cozy/run/calcifer.lock.holder").read_text()); url = f"http://{at['address']}/v1/projects/{urllib.parse.quote(project, safe='')}/openai/responses"
kept, told = [], []

def put():
    (out / "talk.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1)); (out / "talk.md").write_text("\n".join(told))

def ask(title, given, after):
    body = {"model": function, "instructions": chat["system"], "input": given, "previous_response_id": after, "temperature": 0, "reasoning": {"effort": "none"}}
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"}); began = time.time()
    try: said = json.load(urllib.request.urlopen(request))
    except urllib.error.HTTPError as error: said = {"status": f"HTTP {error.code}", "error": error.read().decode(errors="replace")}
    took = time.time() - began; kept.append({"title": title, "asked": given, "seconds": round(took, 1), "said": said})
    text = "".join(part.get("text", "") for item in said.get("output", []) if item["type"] == "message" for part in item["content"]); usage = said.get("usage") or {}
    print(f"{time.strftime('%T', time.gmtime())} {title}: {said['status']}, {took:.1f} s, read {usage.get('input_tokens')}, wrote {usage.get('output_tokens')}", flush=True)
    if isinstance(given, str): told.append(f"\n## {title}\n\n**Person:** {short(given)}\n\n**Model:** {text}\n")
    if said["status"] != "completed": told.append(f"*{json.dumps(said)[:2000]}*\n"); put(); sys.exit(f"{title}: {json.dumps(said)[:2000]}")
    put(); return said

def short(text):
    words = text.split(" "); return text if len(words) < 250 else f"{' '.join(words[:70])} … *{len(words) - 90:,} words more* … {' '.join(words[-20:])}"

out.mkdir(parents=True, exist_ok=True); last = None; told.append(f"# {function}, asked for a summary after {len(chat['turns'])} questions\n")
for n, say in enumerate(chat["turns"], 1): last = ask(f"Question {n}", say, last)["id"]
summed = ask("The summary", [{"type": "compaction_trigger"}], last); item = next(item for item in summed["output"] if item["type"] == "compaction")
held = json.loads(base64.b64decode(item["encrypted_content"] + "==")); summary = held["summary"]; (out / "summary.json").write_text(json.dumps(held, ensure_ascii=False, indent=1))
told.append(f"\n## The summary ({len(summary['text'].split())} words; {len(held.get('messages') or [])} messages stay as they are)\n\n" + "\n".join(f"> {line}" for line in summary["text"].splitlines()) + "\n"); put()
then = summed["id"]
for n, say in enumerate(chat["after"], 1): then = ask(f"After the summary, question {n}", say, then)["id"]
then = last
for n, say in enumerate(chat["after"], 1): then = ask(f"For comparison, of the whole chat, question {n}", say, then)["id"]
