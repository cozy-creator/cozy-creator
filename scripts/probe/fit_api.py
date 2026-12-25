"""cl-1543 for an app written for OpenAI's Responses API, with OpenAI's own client and nothing of ours."""
import openai
from fit_lib import *
p = Project(h, "plain", True); installed(p); pid = p.info.get("id") or p.info["project"]["id"]
c = openai.OpenAI(base_url=f"http://127.0.0.1:{h.port}/v1/projects/{pid}/openai", api_key="none", max_retries=0); say("openai", openai.__version__)
user = lambda text: {"role": "user", "content": text}
managed = [{"type": "compaction", "compact_threshold": 2000}]
kinds = lambda r: [i.type for i in r.output]
# 1. An app that keeps its history itself and adds each response's output to it, as OpenAI's guide shows.
history, compacted = [user(FIRST)], 0
for n in range(1, 14):
    r = c.responses.create(model=TOOL, input=history, context_management=managed, store=False); history += r.output; compacted += "compaction" in kinds(r); history.append(user(page_of_log(n)))
    if r.status != "completed": check("each answer comes", False, r)
history[-1] = user(ASK); r = c.responses.create(model=TOOL, input=history, context_management=managed)
check("a history of its own, summed up as it goes, still knows how it began", compacted >= 2 and all(f in r.output_text for f in FACTS), (compacted, r.output_text))
# 2. The same by previous_response_id.
r = c.responses.create(model=TOOL, input=FIRST, context_management=managed); compacted = 0
for n in range(1, 14): r = c.responses.create(model=TOOL, input=page_of_log(n), previous_response_id=r.id, context_management=managed); compacted += "compaction" in kinds(r)
r = c.responses.create(model=TOOL, input=ASK, previous_response_id=r.id); check("and so does one by previous_response_id", compacted >= 2 and all(f in r.output_text for f in FACTS), (compacted, r.output_text))
# 3. Compacted by itself.
long = [user(FIRST)] + [m for n in range(4) for m in (dict(role="assistant", content="Noted."), user(page_of_log(n)))]
done = c.responses.compact(model=TOOL, input=long); check("responses.compact answers", done.object == "response.compaction" and any(i.type == "compaction" for i in done.output), done)
r = c.responses.create(model=TOOL, input=[*[i.model_dump(exclude_none=True) for i in done.output], user(ASK)]); check("and its output is gone on from", all(f in r.output_text for f in FACTS), r.output_text)
# Or asked for in the conversation, which its id then names.
done = c.responses.create(model=TOOL, input=[*long, {"type": "compaction_trigger"}]); check("a compaction_trigger answers with the summary alone", kinds(done) == ["compaction"], done)
for n in range(2): # Its id works again and again.
    r = c.responses.create(model=TOOL, input=ASK, previous_response_id=done.id); check("and its id is gone on from", all(f in r.output_text for f in FACTS), r.output_text)
r = c.responses.create(model=TOOL, input="And then?", previous_response_id=r.id); r = c.responses.create(model=TOOL, input=[{"type": "compaction_trigger"}], previous_response_id=r.id); r = c.responses.create(model=TOOL, input=ASK, previous_response_id=r.id)
check("summed up again after that too", all(f in r.output_text for f in FACTS), r.output_text)
# 4. Streamed.
with c.responses.stream(model=TOOL, input=[*long, user("And?")], context_management=[{"type": "compaction", "compact_threshold": 1000}]) as stream: seen = [e.type for e in stream]; r = stream.get_final_response()
check("a stream says it too", "response.compaction.compacting" in seen and kinds(r)[-1] == "compaction", (seen[-6:], kinds(r)))
# 5. An app that doesn't ask for it: refused as OpenAI refuses, and nothing summed up behind its back.
had = len(p.runs()); r = c.responses.create(model=TOOL, input=[user(FIRST)] + [user(page_of_log(n)) for n in range(14)])
check("not asked for, nothing is summed up", r.status == "failed" and r.error.code == "context_length_exceeded" and len(p.runs()) == had + 1, (r.status, r.error, len(p.runs()) - had))
finish()
