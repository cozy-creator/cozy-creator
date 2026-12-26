"""cl-1743 with a real model on a card: Send with the last word, messages in line, a stop and one sent by hand. One plain project, a few minutes."""
from chat_time import *
def seen(g):
    t = g.page.evaluate("() => window.__t"); H = [(at, d) for at, _, d in t["heard"]]
    last = max((at for at, d in H if '_text.delta"' in d and '"delta":""' not in d), default=0); end = min((at for at, d in H if '"ended":true' in d), default=None); done = min((at for at, d in H if '"type":"run.completed"' in d), default=None)
    back = min((at for at, label, *_ in t["seen"] if label == "Send" and at > last - 200), default=None); r = lambda at: None if at is None else round(at - last, 1)
    return dict(end=r(end), send=r(back), completed=r(done))
def ask(g, words):
    g.page.evaluate("() => { window.__t.heard.length = 0; window.__t.seen.length = 0 }"); n = g.page.locator(".chat-turn").count(); g.box.click(); g.page.keyboard.type(words, delay=4); g.page.wait_for_timeout(150); g.page.keyboard.press("Enter")
    g.page.wait_for_function("(n) => document.querySelectorAll('.chat-turn').length > n", arg=n, timeout=20000)
def still(g, n, wait=120): g.page.wait_for_function("(n) => document.querySelectorAll('.chat-turn').length === n && !document.querySelector('.chat-turn[data-writing]') && !document.querySelector('.chat-line li')", arg=n, timeout=wait * 1000)
def line(g): return g.page.evaluate("() => [...document.querySelectorAll('.chat-line li')].map((li) => [li.querySelector('.chat-asked')?.innerText.trim(), li.querySelector('.chat-note')?.innerText.trim().replace(/\\s+/g, ' ')])")
def types(g, words): g.box.click(); g.page.keyboard.type(words, delay=4); g.page.wait_for_timeout(120); g.page.keyboard.press("Enter"); g.page.wait_for_timeout(250)
p = project(True)
with sync_playwright() as pw:
    g = Chat(pw, p)
    try:
        ask(g, "Hello, who are you? One sentence."); still(g, 1, 400); say("warm")
        for q in ASKS[:2 if SHORT < 5 else 5]:
            n = g.page.locator(".chat-turn").count(); ask(g, q); still(g, n + 1); g.page.wait_for_timeout(500); say("ms after the last word:", seen(g), q)
        n = g.page.locator(".chat-turn").count(); ask(g, "Count from 1 to 300, one number on each line, nothing else."); g.page.wait_for_function("() => /\\b20\\b/.test(document.querySelector('.chat-turn[data-writing] .chat-answer')?.innerText ?? '')", timeout=60000)
        types(g, "My neighbour's goat is called Basil. Answer only: noted."); types(g, "What is my neighbour's goat called? One word."); say("in line:", line(g)); g.page.screenshot(path=str(SHOTS/"in-line.png"))
        still(g, n + 3); last = g.page.locator(".chat-turn").last.inner_text(); check("both were answered in turn", "Basil" in last.split("One word.")[-1], last[-200:]); g.page.screenshot(path=str(SHOTS/"answered.png"))
        n += 3; ask(g, "Count from 1 to 400, one number on each line, nothing else."); g.page.wait_for_function("() => /\\b20\\b/.test(document.querySelector('.chat-turn[data-writing] .chat-answer')?.innerText ?? '')", timeout=60000)
        types(g, "What number did I ask you to count to? Just the number."); g.page.get_by_role("button", name="Stop", exact=True).last.click(); g.page.wait_for_function("() => !document.querySelector('.chat-turn[data-writing]')", timeout=30000); g.page.wait_for_timeout(1500); say("stopped:", line(g)); g.page.screenshot(path=str(SHOTS/"stopped.png"))
        g.page.locator(".chat-line li").first.get_by_role("button", name="Send", exact=True).click(); still(g, n + 2, 60); last = g.page.locator(".chat-turn").last.inner_text(); check("sent by hand, it's answered", "400" in last.split("number.")[-1], last[-200:]); check("no console error", not g.bad, g.bad[:4])
    except Exception as e: g.page.screenshot(path=str(SHOTS/"broke.png")); check("got to the end", False, f"{type(e).__name__}: {e} {line(g)} {g.page.inner_text('body')[-600:]}")
    finally: g.b.close(); say("deleted", h.cozy("project", "delete", p.dir, "--yes", "--json").code)
say("done", len(FAILS), FAILS)
