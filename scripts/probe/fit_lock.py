"""cl-1543 with cl-1706: an encrypted project locked with nothing going on, while its chat is being summed up, and while a question waits for that. How long the lock takes, and what the chat says once it's open again."""
from fit_page import *
SLOW = "SLOWLY. " + FIRST
def locked(p, when):
    t = time.time(); o = p.lock(); took = time.time() - t; state = (p.vault() or {}).get("state")
    while state != "locked" and time.time() - t < 90: time.sleep(0.2); state = (p.vault() or {}).get("state")
    all_of_it = time.time() - t; say(f"{when}: the lock answered {o.code} after {took:.1f} s, locked after {all_of_it:.1f} s", o.out.strip()[:600], o.err.strip()[:600])
    check(f"{when}: it locks within 5 s", o.code == 0 and state == "locked" and all_of_it < 5, (o, state, all_of_it)); return took
def opened(g, p):
    o = p.unlock(); check("it's unlocked", o.code == 0, o); g.open(); g.page.wait_for_timeout(2500)
of = {case: Project(h, f"encrypted-{case}") for case in ("summing", "waiting")}; installed(of["summing"]); [chatted(p) for p in of.values()]
with sync_playwright() as pw:
    for case in ("summing", "waiting"):
        p = of[case]; g = Page(pw, p)
        try:
            if case == "summing": locked(p, "with nothing going on"); opened(g, p)
            tight(g, SLOW); g.till("how far it is", lambda: "so far" in g.says(), 20)
            if case == "waiting": g.ask(MUCH); g.till("the question waits", lambda: g.last()[1], 10); g.page.wait_for_timeout(1000)
            say(case, "before", g.says(), g.last()); g.shot(f"{case}-before"); locked(p, case); opened(g, p)
            say(case, "after", g.says(), g.last(), [one.inner_text() for one in g.chat.locator(".chat-note").all()]); g.shot(f"{case}-after")
            check(f"{case}: nothing is said of a failed summary", not any("couldn't sum up" in one.inner_text() for one in g.chat.locator(".chat-note").all()))
            g.ask(ASK); text, note = g.answer(); check(f"{case}: it still knows how it began", "Marigold" in text, (text[:200], note)); g.shot(f"{case}-asked")
        except Exception as e: g.shot("broke"); check(f"{case}: got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
        finally: g.b.close()
finish()
