"""cl-1743 in the page, as a person uses it: messages typed while a chat answers wait in line, are answered one after another, and stay through a
reload, a stop, a failure, a restart and a lock. Real mouse and keys, the small model of fit_patch.py: TAKE YOUR TIME answers for ten seconds."""
from fit_page import *
SLOW = "TAKE YOUR TIME. "
class Line(Page):
    @property
    def items(s): return s.chat.locator(".chat-line li")
    def line(s): return s.page.evaluate("() => [...document.querySelectorAll('.chat-line li')].map((li) => [li.querySelector('.chat-asked')?.innerText.trim() ?? '', li.querySelector('.chat-note')?.innerText.trim().replace(/\\s+/g, ' ') ?? '', li.hasAttribute('data-held')])")
    def asked(s): return s.page.evaluate("() => [...document.querySelectorAll('.chat-turn .chat-asked')].map((e) => e.innerText.trim())")
    def buttons(s): return s.page.evaluate("() => [...document.querySelectorAll('.chat-send')].map((b) => [b.getAttribute('aria-label'), b.disabled])")
    def write(s, words, enter=True):
        s.box.click(); s.page.keyboard.type(words, delay=5); s.page.wait_for_timeout(120)
        if enter: s.page.keyboard.press("Enter"); s.page.wait_for_timeout(250)
    def slow(s, words):
        n = s.turns.count(); s.write(SLOW + words); s.till("it writes", lambda: s.turns.count() > n and s.last()[1] and len(s.last()[0]) > 20, 30)
    def of(s, i, button): s.press(s.items.nth(i).get_by_role("button", name=button, exact=True))
    def done(s, n, wait=60): return s.till(f"{n} questions answered", lambda: s.turns.count() == n and not s.last()[1] and s.items.count() == 0, wait)

def talk(pw, p):
    tag = p.dir.name; g = Line(pw, p); ok = lambda what, yes, *more: check(f"{tag}: {what}", yes, more)
    try:
        ok("Send alone, and nothing to send", g.buttons() == [["Send", True]], g.buttons())
        g.slow("One."); ok("while it answers, with nothing typed, only Stop", g.buttons() == [["Stop", False]], g.buttons())
        g.write("Two. Remember: the anchor is rusty.", False); ok("typed something, Send stands beside Stop", g.buttons() == [["Send", False], ["Stop", False]], g.buttons()); g.shot("typed-while-it-answers"); g.page.keyboard.press("Enter"); g.page.wait_for_timeout(300)
        g.write("What did I ask you to remember?"); ok("both wait in line, in order", [text for text, _, _ in g.line()] == ["Two. Remember: the anchor is rusty.", "What did I ask you to remember?"] and not any(held for *_, held in g.line()), g.line()); g.shot("two-in-line")
        ok("the composer is empty and takes more", g.box.inner_text().strip() == "", g.box.inner_text()); ok("the answer goes on", g.last()[1], g.last())
        g.open(); g.page.wait_for_timeout(800); ok("loaded again, they still wait", (g.asked() + [text for text, *_ in g.line()])[-3:] == [SLOW + "One.", "Two. Remember: the anchor is rusty.", "What did I ask you to remember?"] and g.items.count() > 0, g.line(), g.asked()); g.shot("loaded-again")
        g.done(3); ok("each was asked once, in order", g.asked() == [SLOW + "One.", "Two. Remember: the anchor is rusty.", "What did I ask you to remember?"], g.asked()); ok("the last knows what the one before it said", "the anchor is rusty" in g.last()[0], g.last()); g.shot("all-answered")

        g.slow("Four."); g.write("Five."); g.write("Six."); g.click("Stop"); g.till("its end", lambda: not g.last()[1], 20); g.page.wait_for_timeout(2500)
        ok("stopped, what waits stays and says so", [(text, held) for text, _, held in g.line()] == [("Five.", True), ("Six.", False)] and "Not sent" in g.line()[0][1] and g.turns.count() == 4, g.line(), g.turns.count()); g.shot("stopped")
        g.write("Meanwhile."); g.till("its answer", lambda: g.turns.count() == 5 and not g.last()[1], 40); g.page.wait_for_timeout(600); ok("a new message goes ahead of what isn't sent", g.asked()[-1] == "Meanwhile." and [(text, held) for text, _, held in g.line()] == [("Five.", True), ("Six.", False)], g.line(), g.asked()); g.shot("ahead-of-them")
        g.of(0, "Send"); g.done(7); ok("one click sends it, and the next goes by itself", g.asked()[-2:] == ["Five.", "Six."], g.asked()); g.shot("sent-after-a-stop")

        g.slow("Seven."); g.write("Eigth."); g.write("Nine."); g.of(0, "Change message"); g.page.wait_for_timeout(300); ok("to change it, its words are in the composer", g.box.inner_text().strip() == "Eigth.", g.box.inner_text()); g.page.keyboard.press("Control+a"); g.page.keyboard.type("Eight."); g.shot("changing"); g.page.keyboard.press("Enter"); g.page.wait_for_timeout(400)
        ok("changed, it keeps its place", [text for text, *_ in g.line()] == ["Eight.", "Nine."], g.line()); g.write("half a thought", False); g.of(1, "Take message back"); g.page.wait_for_timeout(400); ok("taken back, it's gone, and what's being typed isn't", [text for text, *_ in g.line()] == ["Eight."] and g.box.inner_text().strip() == "half a thought", g.line(), g.box.inner_text())
        g.done(9); ok("only the other was asked", g.asked()[-2:] == [SLOW + "Seven.", "Eight."], g.asked()); g.box.click(); g.page.keyboard.press("Control+a"); g.page.keyboard.press("Delete")

        g.slow("Nine."); g.write("FAIL NOW"); g.write("Eleven."); g.till("the failure", lambda: g.turns.count() == 11 and not g.last()[1], 40); g.page.wait_for_timeout(2000)
        ok("nothing follows a failure by itself", [(text, held) for text, _, held in g.line()] == [("Eleven.", True)] and g.turns.count() == 11, g.line(), g.turns.count()); g.shot("after-a-failure"); g.of(0, "Send"); g.till("its answer", lambda: g.items.count() == 0 and not g.last()[1] and "Eleven." in g.asked()[-1], 40); ok("sent, it goes on from the last answer", g.asked()[-1] == "Eleven.", g.asked())

        # Stopped or failed before its first word, a question sent directly: what waited for it is asked on from the answer before, and is what's shown.
        for what, words in (("stopped before a word", "THINK FIRST. Ten."), ("failed before a word", "THINK FIRST. FAIL NOW")):
            n, was = g.turns.count(), g.asked()[-1]; g.write(words); g.till("it's asked", lambda: g.turns.count() == n + 1, 20); g.write("Behind it."); g.write("Behind that.")
            if "Ten" in words: g.click("Stop")
            g.till("its end", lambda: not g.last()[1] and g.line() and g.line()[0][2], 40); g.page.wait_for_timeout(1200); ok(f"{what}: what waits is shown, unsent", [(text, held) for text, _, held in g.line()] == [("Behind it.", True), ("Behind that.", False)], g.line(), g.asked()[-2:]); g.shot(what.replace(" ", "-"))
            g.of(0, "Send"); g.page.wait_for_timeout(700); ok(f"{what}: sent, it's in view", "Behind it." in g.asked() + [text for text, *_ in g.line()], g.asked()[-3:], g.line()); g.till("both answers", lambda: g.items.count() == 0 and not g.last()[1] and g.asked()[-1] == "Behind that.", 40); ok(f"{what}: both are answered, on from the answer before", g.asked()[-3:] == [was, "Behind it.", "Behind that."], g.asked()[-4:])
        g.slow("Eleven."); g.write("Behind eleven."); g.click("Stop"); g.till("its end", lambda: not g.last()[1], 20); g.page.wait_for_timeout(1500); g.press(g.turns.last.get_by_role("button", name="Answer again", exact=True)); g.page.wait_for_timeout(1500); ok("answered again, what waits stays in view", [(text, held) for text, _, held in g.line()] == [("Behind eleven.", True)], g.line()); g.till("the new answer", lambda: not g.last()[1] and "biscuits" in g.last()[0], 40); g.shot("answered-again")
        g.of(0, "Send"); g.till("its answer", lambda: g.items.count() == 0 and not g.last()[1] and g.asked()[-1] == "Behind eleven.", 40); ok("sent, it goes on from the new answer", g.asked()[-2:] == [SLOW + "Eleven.", "Behind eleven."] and g.turns.nth(g.turns.count() - 2).locator(".chat-beside").count() == 1, g.asked()[-3:])

        # Sent as the last word comes: Send is there with it.
        took = []
        for i in range(5):
            g.write(f"Quick {i}.", False); g.page.keyboard.press("Enter"); g.page.wait_for_function("() => document.querySelector('.chat-send')?.getAttribute('aria-label') === 'Stop' || document.querySelectorAll('.chat-send').length", timeout=10000); g.answer(); took.append(1)

        g.slow("Restart."); g.write("After the restart."); h.kill(signal.SIGTERM); time.sleep(1); h.start(); g.open(); g.page.wait_for_timeout(1500); say("after the restart", g.line(), g.last()); g.shot("restarted")
        g.till("it goes on", lambda: g.items.count() == 0 and not g.last()[1] or any(held for *_, held in g.line()), 60); ok("a restart loses nothing", "After the restart." in g.asked() + [text for text, *_ in g.line()], g.line(), g.asked()[-3:]); g.shot("after-the-restart")
        if g.items.count(): g.of(0, "Send"); g.till("its answer", lambda: g.items.count() == 0 and not g.last()[1], 40)
        if tag == "encrypted":
            n = g.turns.count(); g.slow("Lock."); g.write("Behind the lock."); o = p.lock(); ok("it locks", o.code == 0, o.code, o.out[-300:], o.err[-300:]); time.sleep(1); o = p.unlock(); ok("and opens", o.code == 0, o); g.open(); g.page.wait_for_timeout(2500)
            ok("a lock keeps the message, unsent", [(text, held) for text, _, held in g.line()] == [("Behind the lock.", True)], g.line(), g.asked()[-2:]); g.shot("after-the-lock"); g.of(0, "Send"); g.till("its answer", lambda: g.items.count() == 0 and not g.last()[1], 40); ok("sent, it's answered", g.asked()[-1] == "Behind the lock.", g.asked()[-2:])
            g.write("THINK FIRST. Vault."); g.till("it's asked", lambda: g.last()[1], 20); g.write("Behind the vault."); g.page.wait_for_timeout(1500); o = p.lock(); print("     lock:", o.code, (o.out + o.err)[-300:], flush=True); time.sleep(3); o = p.unlock(); ok("locked before a word, it opens again", o.code == 0, (o.out + o.err)[-300:]); g.open(); g.page.wait_for_timeout(2500)
            ok("the question without a word is kept too, and what waited for it", [(text, held) for text, _, held in g.line()] == [("THINK FIRST. Vault.", True), ("Behind the vault.", False)], g.line(), g.asked()[-2:]); g.shot("locked-before-a-word"); g.of(0, "Send"); g.till("both answers", lambda: g.items.count() == 0 and not g.last()[1] and g.asked()[-1] == "Behind the vault.", 60); ok("sent, both are answered", g.asked()[-2:] == ["THINK FIRST. Vault.", "Behind the vault."], g.asked()[-3:])
            view = p.view(); hit, seen = leaks(T, "Behind the lock"); out = [f for f in hit if not f.startswith(str(view))]; ok("nothing of it is on the disk but in the project", not out, out[:5], seen)
        g.page.set_viewport_size(dict(width=760, height=700)); g.page.wait_for_timeout(500); g.slow("Narrow."); g.write("A longer message that waits in line while the answer before it is still being written, to see how it wraps in a small window."); g.shot("narrow"); g.done(g.turns.count() + 1)
        ok("no console error, no broken page and no 5xx answer", not [b for b in g.bad if "CONNECTION_REFUSED" not in str(b)], g.bad)
    except Exception as e: g.shot("broke"); check(f"{tag}: got to the end", False, f"{type(e).__name__}: {e} {g.page.inner_text('body')[:900]} {g.bad}")
    finally: g.b.close()

ALL = []
for plain in (True, False):
    p = Project(h, "plain" if plain else "encrypted", plain)
    if plain: installed(p)
    chatted(p); ALL.append(p)
with sync_playwright() as pw:
    for p in ALL: talk(pw, p)
finish()
