"""cl-1543 in the page, as a person uses it: a chat that passes what its model reads twice and still knows how it began, summed up after an answer while they go on. Real mouse and keys, a screenshot of each step, and no error in the console."""
import re
from fit_lib import *

# What the page is told on its stream, as it arrives, and what a summary's line says, by the page's own clock.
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

class Page:
    """The chat box, open in Focus in a real browser."""
    def __init__(s, pw, p, profile=None):
        """`profile`: a folder on the disk, as a person's browser has one."""
        s.p, s.bad, s.shots = p, [], 0
        if profile: s.b = pw.chromium.launch_persistent_context(str(profile), viewport=dict(width=1400, height=1000), **CHROME); s.page = page = s.b.pages[0]
        else: s.b = pw.chromium.launch(**CHROME); s.page = page = s.b.new_page(viewport=dict(width=1400, height=1000))
        note = lambda kind, what: s.bad.append((kind, what[:400]))
        page.on("console", lambda m: m.type == "error" and note("console", f"{m.text} {(m.location or {}).get('url', '')}"))
        page.on("pageerror", lambda e: note("page", str(e))); page.on("response", lambda r: r.status >= 500 and note("5xx", f"{r.status} {r.request.method} {r.url}"))
        page.add_init_script(f"({SPY})()"); s.open()
    def open(s):
        page = s.page; page.goto(s.p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000)
        page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
        at = page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.pointFor('chat', 'body')"); page.mouse.dblclick(at["x"], at["y"]); s.box.wait_for()
    @property
    def chat(s): return s.page.locator("section.focus-viewport .chat")
    @property
    def box(s): return s.chat.get_by_role("textbox", name="Message")
    @property
    def turns(s): return s.chat.locator(".chat-turn")
    @property
    def lines(s): return s.chat.locator(".chat-thoughts[data-summary]")
    def shot(s, name): s.shots += 1; s.page.screenshot(path=str(SHOTS / f"{s.p.dir.name}-{s.shots:02}-{name}.png")); s.boxes(name)
    def boxes(s, name):
        """What the canvas says it draws, beside each picture: a box seen behind the chat at opacity 0 is an old picture on the screen (cl-1602)."""
        say(f"{s.p.dir.name}-{s.shots:02}-{name}: " + s.page.evaluate("""() => { const canvas = document.querySelector('.canvas-root').canvasInspection
            return JSON.stringify({ zoom: canvas.camera().zoom, boxes: canvas.names().map((name) => { const at = canvas.card(name)?.rendered?.transform; return [name, at?.alpha ?? null, at?.visible ?? null] }) }) }"""))
    def press(s, target):
        target.scroll_into_view_if_needed(); at = target.bounding_box(); s.page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    def click(s, button): s.press(s.chat.get_by_role("button", name=button, exact=True).last)
    def ask(s, words):
        """Typed when short, pasted when long."""
        s.box.click(); s.page.keyboard.type(words, delay=5) if len(words) < 300 else s.page.keyboard.insert_text(words); s.page.wait_for_timeout(150); s.page.keyboard.press("Enter")
        s.page.wait_for_function("(words) => [...document.querySelectorAll('.chat-turn')].at(-1)?.querySelector('.chat-asked')?.innerText.replace(/\\s/g, '').toLowerCase().includes(words)", arg="".join(words[:40].split()).lower(), timeout=20000)
    @property
    def now(s): return s.chat.locator(".chat-note[data-summing]")
    def says(s):
        """What the line of a summary under way says. '': there's none."""
        try: return s.now.last.inner_text(timeout=300) if s.now.count() else ""
        except Exception: return ""
    def sends(s): return s.chat.locator(".chat-send").get_attribute("aria-label") == "Send"
    def till(s, what, ok, wait=60):
        t = time.time()
        while time.time() - t < wait:
            if ok(): return True
            s.page.wait_for_timeout(50)
        for kind in ("drawn", "told"): say("   ", kind, s.page.evaluate("(kind) => { const now = performance.now(); return window[kind].filter((one) => now - one[0] < 45000).slice(-160).map((one) => [Math.round(one[0] - now), ...one.slice(1)]) }", kind))
        s.shot("missing"); return check(f"{s.p.dir.name}: {what}", False, (s.says(), s.last()))
    def last(s):
        return s.page.evaluate("() => { const turn = [...document.querySelectorAll('section.focus-viewport .chat-turn')].at(-1); return turn ? [turn.querySelector('.chat-answer > .md, .chat-answer .chat-text')?.innerText.trim() ?? [...turn.querySelectorAll('.chat-answer .md')].at(-1)?.innerText.trim() ?? '', turn.hasAttribute('data-writing'), [...turn.querySelectorAll('.chat-note, .chat-failed')].map((e) => e.innerText).join(' | ')] : ['', false, ''] }")
    def until(s, ok, wait=60):
        t = time.time()
        while time.time() - t < wait:
            now = s.last()
            if ok(*now): return now
            s.page.wait_for_timeout(20)
        return s.last()
    def answer(s, wait=90):
        """Waits for the newest answer: it, and what's said beside it at its end."""
        text, _, note = s.until(lambda text, writing, note: not writing and (text or note), wait); return text, note

def runs(p): return [r for r in p.runs() if "chat" in str(r.get("target", ""))]

def squash(text): return " ".join(text.split())
def plainly(note): return "" if "Summing up the older messages" in note else note # A summary under way is no complaint.

def tight(g, first=None, most=25):
    """Pages of the log until an answer leaves so little room that the chat is summed up: how many questions."""
    n = 0
    if first: g.ask(first); n = 1; text, note = g.answer(); check(f"{g.p.dir.name}: its first question is answered", text and not note, (text[:80], note))
    while n < most:
        n += 1; g.ask(page_of_log(n)); text, note = g.answer()
        if not text or plainly(note): check(f"{g.p.dir.name}: question {n} is answered", False, (text[:80], note)); break
        t = time.time()
        while time.time() - t < 1.5:
            if g.says(): return n
            g.page.wait_for_timeout(30)
    check(f"{g.p.dir.name}: it's summed up", False, n); return n

def talk(pw, p):
    tag = p.dir.name; g = Page(pw, p); lasting = lambda: [r for r in runs(p) if r.get("status") not in ("completed", "failed", "canceled")]
    try:
        # Summed up twice, while they go on.
        n = tight(g, FIRST); g.till("how far it is", lambda: "so far" in g.says(), 20); told = g.says(); g.shot("summing-up")
        check(f"{tag}: after an answer it says that older messages are being summed up, and how far that is", "Summing up the older messages" in told and "so far" in told, told)
        check(f"{tag}: meanwhile the next question can be sent", g.sends(), told)
        t = time.time(); g.ask(ASK); n += 1; text, note = g.answer(); took = time.time() - t; check(f"{tag}: it's answered from all of the conversation", all(fact in text for fact in FACTS) and not plainly(note), (text, note, took)); say("a question while it's summed up", round(took, 2), "s", g.says()); g.shot("asked-meanwhile")
        g.till("the summary is done", lambda: not g.says(), 60); check(f"{tag}: nothing in the chat goes on from it yet", g.lines.count() == 0, g.lines.count())
        # The first that doesn't fit with all of it: what every chat is told comes on top, so that may be the one after the next.
        for _ in range(2):
            g.ask(page_of_log(n)); n += 1; g.answer()
            if g.lines.count(): break
        rooms = [((p.cozy("run", "show", str(r["number"]), "--json", "--full").json() or {}).get("result") or {}).get("context") for r in runs(p)][:6]; say("room, the newest first:", rooms)
        check(f"{tag}: the next question that doesn't fit does", g.lines.count() == 1, (g.lines.count(), rooms))
        n += tight(g); g.till("the second summary is done", lambda: not g.says(), 60); g.page.wait_for_timeout(300)
        while g.lines.count() < 2 and n < 30: g.ask(page_of_log(n)); n += 1; g.answer()
        g.ask(ASK); text, note = g.answer(); n += 1; g.page.wait_for_timeout(400); g.shot("still-knows")
        check(f"{tag}: summed up twice, it still knows what it was told first", all(fact in text for fact in FACTS) and not note, (text, note))
        check(f"{tag}: every message is there", g.turns.count() == n and "Hello!" in g.turns.first.inner_text(), (g.turns.count(), n))
        check(f"{tag}: a line where each summary begins", g.lines.count() == 2 and all("summary of the older messages" in g.lines.nth(i).inner_text() for i in range(2)), [g.lines.nth(i).inner_text() for i in range(g.lines.count())])
        line = g.lines.last; g.press(line.get_by_role("button")); g.page.wait_for_timeout(300); g.shot("summary-opened"); read = squash(line.inner_text())
        check(f"{tag}: the summary can be read", all(fact in read for fact in FACTS) and "planning a week at sea" in read, read)
        g.press(line.get_by_role("button")); g.page.wait_for_timeout(200); check(f"{tag}: and closed", "planning a week" not in line.inner_text(), line.inner_text())
        # One run at a time here: a question asked meanwhile has the summary called off, which is made again after it.
        gone = [r.get("status") for r in runs(p)].count("canceled"); had = len(runs(p)); check(f"{tag}: one run for each question and each summary", had - gone == n + 2 and gone <= 1, (had, gone, n))
        g.click("Answer again"); g.page.wait_for_timeout(300); text, note = g.answer(); check(f"{tag}: answered again without another summary", FACTS[0] in text and not note and len(runs(p)) == had + 1, (text, note, len(runs(p)), had)); g.shot("answered-again")
        g.open(); g.page.wait_for_timeout(1000); check(f"{tag}: all of it is there when the page is loaded again", g.turns.count() == n and g.lines.count() == 2, (g.turns.count(), g.lines.count())); g.shot("loaded-again")

        # A question that doesn't fit waits for the summary under way.
        g.click("New conversation"); k = tight(g, "SLOWLY. " + FIRST); t = time.time(); g.ask(MUCH); g.till("it waits", lambda: g.last()[1] and "so far" in g.last()[2], 30); g.shot("a-question-waits"); note = g.last()[2]
        check(f"{tag}: a question that doesn't fit says that it waits, and how far that is", "Summing up the older messages" in note and g.now.count() == 1 and not g.sends(), (note, g.now.count()))
        text, note = g.answer(); say("a question that waited", round(time.time() - t, 2), "s"); g.page.wait_for_timeout(300); g.shot("a-question-waited"); check(f"{tag}: and is answered from the summary", all(fact in text for fact in FACTS) and not note and g.lines.count() == 1, (text, note, g.lines.count()))

        # Stopped by itself, and with the question that waits for one.
        g.click("New conversation"); k = tight(g, "SLOWLY, please. " + FIRST); g.till("how far it is", lambda: "so far" in g.says(), 20); g.press(g.now.get_by_role("button", name="Stop")); g.till("Stop ends it", lambda: not g.says(), 20); g.page.wait_for_timeout(500); g.shot("summary-stopped")
        t = time.time()
        while time.time() - t < 20 and lasting(): time.sleep(0.3)
        ends = [r.get("status") for r in runs(p)]; check(f"{tag}: its run ends, nothing else does", ends.count("canceled") == 1 + gone and set(ends) == {"completed", "canceled"} and g.sends() and not g.last()[2], (ends, g.last()))
        g.ask(MUCH); g.till("the question's own summary", lambda: g.last()[1] and "Summing up" in g.last()[2], 30); g.page.wait_for_timeout(700); g.click("Stop"); g.till("its end", lambda: not g.last()[1], 30); g.page.wait_for_timeout(500); g.shot("question-stopped")
        t = time.time()
        while time.time() - t < 20 and lasting(): time.sleep(0.3)
        ends = [r.get("status") for r in runs(p)]; check(f"{tag}: Stop ends that summary with its question", ends.count("canceled") == 2 + gone and set(ends) == {"completed", "canceled"}, ends)
        check(f"{tag}: the question is there", g.turns.count() == k + 1, (g.turns.count(), k))
        g.ask(ASK); text, note = g.answer(); check(f"{tag}: a short one is answered without a summary", all(fact in text for fact in FACTS) and g.lines.count() == 0, (text, note, g.lines.count()))

        # No summary comes.
        g.click("New conversation"); g.ask("NOSUMMARY. " + FIRST); g.answer(); k, seen, slow = 1, "", 0
        while k < 40:
            k += 1; g.ask(page_of_log(k)); text, note = g.answer(); g.page.wait_for_timeout(400); note = g.last()[2]
            if "couldn't sum up the older messages" in note and not seen: seen = note; g.shot("no-summary-comes")
            if "answers can be slow" in note and not slow: slow = k; g.shot("long-for-this-gpu")
            if not text: break
        g.page.wait_for_timeout(300); g.shot("no-summary-at-the-end"); check(f"{tag}: without a summary it says why, and goes on while it can", "its model wrote no summary" in seen and "slow" not in seen and k > 7, (k, seen))
        check(f"{tag}: past what fits its card it goes on, and says that it can be slow", 1 < slow < k - 1, (slow, k))
        check(f"{tag}: then it says why it can't", "couldn't sum up the older messages" in note and "longer than its model can read" in note, (k, text[:80], note))
        told = g.page.locator(".note", has_text="didn't render").count(); check(f"{tag}: and is told once", told == 1, told)

        # The GPU ran out of memory in the middle of a short chat.
        g.click("New conversation"); g.ask("NOMEMORY, please."); text, note = g.answer(); g.page.wait_for_timeout(400); note = g.last()[2]; g.shot("no-memory"); check(f"{tag}: an answer the GPU had no room for says so, and nothing of the conversation's length", text == "No room for more" and "The GPU ran out of memory here" in note and "as long as" not in note, (text, note))

        views = g.page.get_by_role("button", name=re.compile(r"^View v\d+$")).all_inner_texts(); check(f"{tag}: a failure is told once", len(views) == len(set(views)) and views, views)

        # A picture its model no longer sees.
        g.page.keyboard.press("Escape"); g.page.wait_for_timeout(800)
        g.page.evaluate("""async (bytes) => { const root = document.querySelector('.canvas-root'), at = root.getBoundingClientRect(), data = new DataTransfer()
            data.items.add(new File([Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0))], 'boat.png', { type: 'image/png' }))
            for (const type of ['dragenter', 'dragover', 'drop']) root.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: data, clientX: at.x + 900, clientY: at.y + 700 })) }""", PICTURE)
        g.page.wait_for_timeout(1500); g.page.keyboard.press("Enter"); g.page.wait_for_timeout(1500); g.shot("picture-dropped"); g.open(); g.click("New conversation"); g.ask("Look at <boat>. " + FIRST); g.answer(); g.page.wait_for_timeout(500); g.shot("picture-asked")
        check(f"{tag}: the picture is in the question", g.turns.first.locator(".chat-files img").count() == 1, g.turns.first.inner_text()[:200])
        tight(g); g.till("its summary", lambda: not g.says(), 60); g.ask(MUCH); g.answer(); line = g.lines.last; said = line.inner_text(); g.press(line.get_by_role("button")); g.page.wait_for_timeout(900); g.shot("picture-unseen")
        check(f"{tag}: it says that its model no longer sees the picture, and shows which", "no longer sees one image" in said and line.locator(".chat-unseen img").count() == 1 and "boat" in line.locator(".chat-unseen").inner_text(), (said, line.inner_text()))
        check(f"{tag}: no console error, no broken page and no 5xx answer", not g.bad, g.bad)
        if tag == "encrypted":
            view = p.view(); hit, seen = leaks(T, "Marigold", "a week at sea and pastes"); out = [f for f in hit if not f.startswith(str(view)) and "/projects/plain/" not in f] # The plain project was told the same.
            inside, _ = leaks(view, "a week at sea and pastes"); check(f"{tag}: its summary is in the project", inside, view); check(f"{tag}: and nowhere else on the disk", not out, (out[:5], seen))
    except Exception as e: g.shot("broke"); check(f"{tag}: got to the end", False, f"{type(e).__name__}: {e} {g.page.inner_text('body')[:1200]} {g.bad}")
    finally: g.b.close()

def picture():
    import struct, zlib
    row = lambda y: b"\0" + b"".join(bytes((30, 90, 200) if (x - 80) ** 2 + (y - 60) ** 2 < 1600 else (235, 240, 245)) for x in range(160)); chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 160, 120, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(map(row, range(120))))) + chunk(b"IEND", b"")).decode()
PICTURE = picture(); MUCH = f"{ASK} Here is much more of the log. " + (LOG * 20).strip()

if __name__ == "__main__":
    for plain in (True, False):
        p = Project(h, "plain" if plain else "encrypted", plain)
        if plain: installed(p)
        chatted(p)
        with sync_playwright() as pw: talk(pw, p)
    finish()
