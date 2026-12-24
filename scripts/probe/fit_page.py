"""cl-1543 in the page, as a person uses it: a chat that passes what its model reads twice and still knows how it began. Real mouse and keys, a screenshot of each step, and no error in the console."""
from fit_lib import *

class Page:
    """The chat box, open in Focus in a real browser."""
    def __init__(s, pw, p):
        s.p, s.bad, s.shots = p, [], 0
        s.b = pw.chromium.launch(**CHROME); s.page = page = s.b.new_page(viewport=dict(width=1400, height=1000))
        note = lambda kind, what: s.bad.append((kind, what[:400]))
        page.on("console", lambda m: m.type == "error" and note("console", f"{m.text} {(m.location or {}).get('url', '')}"))
        page.on("pageerror", lambda e: note("page", str(e))); page.on("response", lambda r: r.status >= 500 and note("5xx", f"{r.status} {r.request.method} {r.url}"))
        s.open()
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
    def shot(s, name): s.shots += 1; s.page.screenshot(path=str(SHOTS / f"{s.p.dir.name}-{s.shots:02}-{name}.png"))
    def press(s, target):
        target.scroll_into_view_if_needed(); at = target.bounding_box(); s.page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    def click(s, button): s.press(s.chat.get_by_role("button", name=button, exact=True).last)
    def ask(s, words):
        """Typed when short, pasted when long."""
        s.box.click(); s.page.keyboard.type(words, delay=5) if len(words) < 300 else s.page.keyboard.insert_text(words); s.page.wait_for_timeout(150); s.page.keyboard.press("Enter")
        s.page.wait_for_function("(words) => [...document.querySelectorAll('.chat-turn')].at(-1)?.querySelector('.chat-asked')?.innerText.includes(words)", arg=words[:40], timeout=20000)
    def last(s):
        return s.page.evaluate("() => { const turn = [...document.querySelectorAll('section.focus-viewport .chat-turn')].at(-1); return turn ? [turn.querySelector('.chat-answer > .md, .chat-answer .chat-text')?.innerText.trim() ?? [...turn.querySelectorAll('.chat-answer .md')].at(-1)?.innerText.trim() ?? '', turn.hasAttribute('data-writing'), [...turn.querySelectorAll('.chat-note, .chat-failed')].map((e) => e.innerText).join(' | ')] : ['', false, ''] }")
    def until(s, ok, wait=60):
        t = time.time()
        while time.time() - t < wait:
            now = s.last()
            if ok(*now): return now
            s.page.wait_for_timeout(20)
        return s.last()
    def answer(s):
        """Waits for the newest answer: it, what is said beside it at its end, and whether older messages were summed up meanwhile."""
        summed = False
        def over(text, writing, note):
            nonlocal summed
            if "Summing up older messages" in note and not summed: summed = True; s.page.wait_for_timeout(300); s.shot("summing-up")
            return not writing and (text or note)
        text, _, note = s.until(over, 90); return text, note, summed

def runs(p): return [r for r in p.runs() if "chat" in str(r.get("target", ""))]

def grows(g, first, times, most=40):
    """Pages of the log until it was summed up `times` times: how many questions, and those that began with a summary."""
    g.ask(first); text, note, _ = g.answer(); check(f"{g.p.dir.name}: its first question is answered", text and not note, (text[:80], note)); at, n = [], 1
    while len(at) < times and n < most:
        n += 1; g.ask(page_of_log(n - 1)); text, note, summed = g.answer()
        if not text or note: check(f"{g.p.dir.name}: question {n} is answered", False, (text[:80], note)); break
        if summed: at.append(n)
    return n, at

def talk(pw, p):
    tag = p.dir.name; g = Page(pw, p); squash = lambda text: " ".join(text.split())
    try:
        n, at = grows(g, FIRST, 2); check(f"{tag}: it was summed up twice, and said so while it was", len(at) == 2, (n, at)); g.page.wait_for_timeout(400); g.shot("summed-up-twice")
        g.ask(ASK); text, note, _ = g.answer(); g.page.wait_for_timeout(400); g.shot("still-knows"); n += 1
        check(f"{tag}: it still knows what it was told first", all(fact in text for fact in FACTS) and not note, (text, note))
        check(f"{tag}: every message is there", g.turns.count() == n and "Hello!" in g.turns.first.inner_text(), (g.turns.count(), n))
        check(f"{tag}: a line where each summary begins", g.lines.count() == 2 and all("summary of the older messages" in g.lines.nth(i).inner_text() for i in range(2)), [g.lines.nth(i).inner_text() for i in range(g.lines.count())])
        where = g.page.evaluate("() => [...document.querySelectorAll('.chat-turn')].flatMap((turn, i) => turn.querySelector('.chat-thoughts[data-summary]') ? [i + 1] : [])"); check(f"{tag}: on the questions that waited for it", where == at, (where, at))
        line = g.lines.last; g.press(line.get_by_role("button")); g.page.wait_for_timeout(300); g.shot("summary-opened"); read = squash(line.inner_text())
        check(f"{tag}: the summary can be read", all(fact in read for fact in FACTS) and "planning a week at sea" in read, read)
        g.press(line.get_by_role("button")); g.page.wait_for_timeout(200); check(f"{tag}: and closed", "planning a week" not in line.inner_text(), line.inner_text())
        had = len(runs(p)); check(f"{tag}: one run for each question and each summary", had == n + 2, (had, n))
        g.click("Answer again"); g.page.wait_for_timeout(300); text, note, summed = g.answer(); check(f"{tag}: answered again without another summary", FACTS[0] in text and not note and not summed and len(runs(p)) == had + 1, (text, note, summed, len(runs(p)), had)); g.shot("answered-again")
        g.open(); g.page.wait_for_timeout(1000); check(f"{tag}: all of it is there when the page is loaded again", g.turns.count() == n and g.lines.count() == 2, (g.turns.count(), g.lines.count())); g.shot("loaded-again")

        # Stopped while it's summed up.
        g.click("New conversation"); g.ask("SLOWLY. " + FIRST); g.answer(); had = len(runs(p)); k = 1
        while True:
            k += 1; g.ask(page_of_log(k)); _, writing, note = g.until(lambda text, writing, note: "Summing up older messages" in note or not writing and (text or note), 90)
            if "Summing up" in note or k > 20: break
        check(f"{tag}: another chat is summed up", "Summing up" in note, note); g.page.wait_for_timeout(1000); g.click("Stop"); text, note, _ = g.answer(); g.page.wait_for_timeout(500); g.shot("stopped-while-summing-up")
        t = time.time()
        while time.time() - t < 20 and any(r.get("status") not in ("completed", "failed", "canceled") for r in runs(p)): time.sleep(0.3)
        ends = [r.get("status") for r in runs(p)]; check(f"{tag}: Stop ends the summary too, and nothing goes on", ends.count("canceled") == 1 and set(ends) == {"completed", "canceled"}, ends)
        check(f"{tag}: the question is there", g.turns.count() == k, (g.turns.count(), k))
        g.ask(ASK); text, note, summed = g.answer(); g.page.wait_for_timeout(300); g.shot("asked-after-stop"); check(f"{tag}: asked in its place, it's summed up and answered", summed and all(fact in text for fact in FACTS) and not note, (text, note, summed))

        # No summary comes.
        g.click("New conversation"); g.ask("NOSUMMARY. " + FIRST); g.answer(); k = 1
        while k < 25:
            k += 1; g.ask(page_of_log(k)); text, note, _ = g.answer()
            if not text: break
        g.page.wait_for_timeout(300); g.shot("no-summary-comes"); check(f"{tag}: without a summary it goes on while it can, then says why it can't", k > 9 and "couldn't sum up the older messages" in note, (k, text[:80], note))
        told = g.page.locator(".note-row", has_text="didn't render").count(); check(f"{tag}: and is told once", told == 1, told)
        check(f"{tag}: no console error, no broken page and no 5xx answer", not g.bad, g.bad)
        if tag == "encrypted":
            view = p.view(); hit, seen = leaks(T, "Marigold", "a week at sea and pastes"); out = [f for f in hit if not f.startswith(str(view)) and "/projects/plain/" not in f] # The plain project was told the same.
            inside, _ = leaks(view, "a week at sea and pastes"); check(f"{tag}: its summary is in the project", inside, view); check(f"{tag}: and nowhere else on the disk", not out, (out[:5], seen))
    except Exception as e: g.shot("broke"); check(f"{tag}: got to the end", False, f"{type(e).__name__}: {e} {g.page.inner_text('body')[:1200]} {g.bad}")
    finally: g.b.close()

for plain in (True, False):
    p = Project(h, "plain" if plain else "encrypted", plain)
    if plain: installed(p)
    chatted(p)
    with sync_playwright() as pw: talk(pw, p)
finish()
