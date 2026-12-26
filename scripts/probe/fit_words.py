"""How often the line of a summary under way shows how far it is, and if it doesn't, why: what the page was told on its stream (taken as it arrives, before the page has it) beside what it drew, each with the page's own clock."""
import statistics
from fit_page import *
SPY = """() => { window.told = []; window.drawn = []
  const note = (event) => {
    if (event.type === 'run.updated') window.told.push([performance.now(), 'run', event.run.number, event.run.status, (event.run.text ?? []).map((one) => one.text ?? '').join('').length, event.run.target ?? ''])
    if (event.type === 'project.changed') for (const row of event.rows ?? []) if (row.name === 'chat') window.told.push([performance.now(), 'row', event.seq ?? null, event.cursor?.sequence ?? null, JSON.stringify(row.sums ?? []), JSON.stringify((row.takes ?? []).map((take) => [take.run, take.summing]))])
    if (event.type === 'project.changed' && !event.rows) window.told.push([performance.now(), 'no rows', event.whole, JSON.stringify(event.assets ?? null)])
  }
  const real = window.fetch
  window.fetch = async (...of) => { const answer = await real(...of); const url = String(of[0]?.url ?? of[0])
    if (/\\/v1\\/events(\\?|$)/.test(url) && answer.body) { const copy = answer.clone(); (async () => { const reader = copy.body.pipeThrough(new TextDecoderStream()).getReader(); let held = ''
      for (;;) { const { done, value } = await reader.read(); if (done) break; held += value; const lines = held.split('\\n'); held = lines.pop(); for (const line of lines) if (line.startsWith('data:')) try { note(JSON.parse(line.slice(5))) } catch {} } })().catch(() => {}) }
    if (/\\/runs\\/\\d+(\\?|$)/.test(url)) window.told.push([performance.now(), 'read', url.replace(/.*\\/runs\\//, '')])
    return answer }
  const look = () => { const said = [...document.querySelectorAll('.chat-note[data-summing]')].at(-1)?.childNodes; const words = said ? [...said].filter((node) => node.nodeType === 3).map((node) => node.data).join('') : ''; if (window.drawn.at(-1)?.[1] !== words) window.drawn.push([performance.now(), words]) }
  new MutationObserver(look).observe(document, { subtree: true, childList: true, characterData: true }) }"""
p = Project(h, "plain", True); installed(p); chatted(p); missed, never, first = [], [], []
with sync_playwright() as pw:
    launched = pw.chromium.launch; keep = {}
    class Spied(Page):
        def open(s): s.page.add_init_script(f"({SPY})()") if not keep.get("spied") else None; keep["spied"] = True; super().open()
    g = Spied(pw, p)
    try:
        for n in range(int(os.environ.get("ROUNDS", "24"))):
            if n: g.click("New conversation"); g.page.wait_for_timeout(200)
            start = g.page.evaluate("() => performance.now()"); tight(g, f"This is trip {n}. " + FIRST); t = time.time()
            while time.time() - t < 15 and g.says(): g.page.wait_for_timeout(50)
            g.page.wait_for_timeout(300); drawn = g.page.evaluate("(start) => window.drawn.filter((one) => one[0] >= start)", start); told = g.page.evaluate("(start) => window.told.filter((one) => one[0] >= start)", start)
            line = next((one[0] for one in drawn if one[1].startswith("Summing up")), None); gone = next((one[0] for one in drawn if line and one[0] > line and not one[1]), None); count = next((one[0] for one in drawn if "so far" in one[1]), None)
            number = next((json.loads(one[4])[0].get("run") for one in reversed(told) if one[1] == "row" and json.loads(one[4]) and json.loads(one[4])[0].get("run")), None); words = [one for one in told if one[1] == "run" and one[2] == number and one[4]]
            ms = lambda at: None if at is None or line is None else round(at - line)
            say(n, f"summary run {number}: line for {ms(gone)} ms; its words told {len(words)} times, first after {ms(words[0][0]) if words else None} ms; first count drawn after {ms(count)} ms")
            if count is None:
                (missed if words and gone and words[0][0] < gone else never).append(n); g.shot(f"nothing-{n}"); say("   drawn", [(ms(one[0]), one[1][:70]) for one in drawn][-8:])
                for one in [one for one in told if line and line - 1500 < one[0] < (gone or line + 8000) + 500][:70]: say("   told", ms(one[0]), *one[1:])
            else: first.append(ms(count))
    except Exception as e: check("got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
say("first count drawn after, ms: middle", statistics.median(first) if first else None, "longest", max(first, default=None)); check("no count was told and not drawn", not missed, missed); check("none was never told", not never, never); finish()
