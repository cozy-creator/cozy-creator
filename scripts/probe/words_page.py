"""cl-1500 in the page, as a person uses it: an answer that breaks off, one that fails without a word, and Calcifer away in the middle of one. Real mouse and keys, a screenshot of each step, and no error in the console."""
import os
import http.client, os, queue, threading
from lib import *
h = Home("home", os.environ["COZY_MINE" if os.environ.get("SIDE", "mine") == "mine" else "COZY_RC"])
say(h.cozy("--version").out.strip()); h.start(); package(h)
d = T / "talk"; d.mkdir(exist_ok=True); shutil.copy(T / "pkg/module.wasm", d / "module.wasm")
(d/"cozy.toml").write_text('''[package]
name = "journeys/talk"
version = "0.1.0"
summary = "Says words"

[[functions]]
name = "talk"
accelerator = false
tool = { label = "Talk" }
[functions.request]
fields = [
  { name = "prompt", type = { prompt = ["image"] }, wire = "required" },
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }] } }, default = [], wire = "optional" },
]
[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }]
''')
o = h.cozy("package", "build", d, "--json"); check("the talking package builds", o.code == 0, o)
shutil.copy(d/"manifest.json", d/"interface.json"); say((d/"interface.json").read_text())
TOOL = "journeys/talk/talk"
N, MS = 300, 10
full = "".join(f"w{i:05} " for i in range(N))

def most(kept, got):
    """`kept` is what was `got`, but for its last 256 bytes or an eighth of it; the one word under way when it was cut comes on top of the eighth."""
    kept, got = " ".join(kept.split()), " ".join(got.split()); gone = len(got) - len(kept)
    return bool(kept) and (kept.startswith(got) or got.startswith(kept)) and gone <= min(256, len(kept) // 8 + 7)

from playwright.sync_api import sync_playwright
SHOTS = T / "damaged"; SHOTS.mkdir(exist_ok=True)

def installed(p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

def chatted(p):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'chat:\n  kind: text\n  {TOOL}:\n    prompt: ""\n', text=True, capture_output=True); check(f"{p.dir.name}: its chat box", o.returncode == 0, o)

class Page:
    """The chat box, open in Focus in a real browser."""
    def __init__(s, pw, p):
        s.p, s.bad, s.away, s.shots, s.log = p, [], False, 0, []
        s.b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); s.page = page = s.b.new_page(viewport=dict(width=1400, height=1000))
        note = lambda kind, what: s.bad.append((kind, s.away, what[:400]))
        page.on("console", lambda m: m.type == "error" and note("console", f"{m.text} {(m.location or {}).get('url', '')}"))
        page.on("pageerror", lambda e: note("page", str(e))); page.on("response", lambda r: r.status >= 500 and note("5xx", f"{r.status} {r.request.method} {r.url}"))
        page.on("response", lambda r: r.request.method != "GET" and s.log.append((round(time.time() - T0, 2), r.status, r.request.method, r.url.split("/", 3)[-1], (r.request.post_data or "")[:300])))
        page.goto(p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000)
        page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
        at = page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.pointFor('chat', 'body')"); page.mouse.dblclick(at["x"], at["y"]); s.box.wait_for()
    @property
    def chat(s): return s.page.locator("section.focus-viewport .chat")
    @property
    def box(s): return s.chat.get_by_role("textbox", name="Message")
    @property
    def turns(s): return s.chat.locator(".chat-turn")
    def shot(s, name): s.shots += 1; s.page.screenshot(path=str(SHOTS / f"{SIDE}-{s.p.dir.name}-{s.shots:02}-{name}.png"))
    def click(s, button):
        at = s.chat.get_by_role("button", name=button, exact=True).last.bounding_box(); s.page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    def ask(s, words, by="Enter"):
        s.box.click(); s.page.keyboard.type(words, delay=5); had = s.turns.count(); s.page.keyboard.press("Enter") if by == "Enter" else s.click("Send")
        s.page.wait_for_function("(words) => [...document.querySelectorAll('.chat-turn')].at(-1)?.querySelector('.chat-asked')?.innerText.includes(words)", arg=words, timeout=20000)
    def last(s):
        """The newest answer, whether it's being written, and what is said beside it."""
        return s.page.evaluate("() => { const turn = [...document.querySelectorAll('section.focus-viewport .chat-turn')].at(-1); return turn ? [turn.querySelector('.chat-answer .md')?.innerText.trim() ?? '', turn.hasAttribute('data-writing'), [...turn.querySelectorAll('.chat-note, .chat-failed')].map((e) => e.innerText).join(' | ')] : ['', false, ''] }")
    def until(s, ok, wait=60):
        t = time.time()
        while time.time() - t < wait:
            now = s.last()
            if ok(*now): return now
            s.page.wait_for_timeout(20)
        return s.last()
    def answer(s): return s.until(lambda text, writing, note: not writing and (text or note), 90)
    def back(s):
        """Until the page has Calcifer again."""
        s.page.wait_for_timeout(3000); s.away = False

words = lambda n: " ".join(f"w{i:05}" for i in range(n)); squash = lambda text: " ".join(text.split())
def talk(pw, p):
    tag = f"{SIDE}, {p.dir.name}"; g = Page(pw, p)
    try:
        g.ask("SAY 40 5"); text, _, note = g.answer(); check(f"{tag}: an answer comes whole", squash(text) == words(40) and not note, (text[-60:], note)); g.shot("answered")
        g.ask("SAY 300 10 BREAK 120"); g.until(lambda text, *_: len(text) > 400); g.shot("being-written"); text, _, note = g.answer(); g.page.wait_for_timeout(500); g.shot("broke-off")
        check(f"{tag}: 1. an answer that fails partway keeps its words", squash(text) == words(120), text[-80:]); check(f"{tag}: 1. and has its reason beside them", "stopped working partway" in note, note)
        g.ask("What did you say just now? RECALL SAY 0 5", by="Send"); text, _, note = g.answer(); g.shot("next-question"); say("  it was given:", json.dumps(text))
        check(f"{tag}: 1. the next question is answered by one that knows the cut answer", "assistant said 120 words" in text and "w00119" in text and not note, (text, note))
        had = g.turns.count(); g.ask("SAY 300 10 BREAK 0"); text, _, note = g.answer(); g.page.wait_for_timeout(500); g.shot("failed-without-words"); check(f"{tag}: 2. an answer that fails without a word shows its reason", not text and "stopped working partway" in note, (text, note))
        g.ask("And now? RECALL SAY 0 5"); text, _, note = g.answer(); g.shot("asked-in-its-place"); say("  it was given:", json.dumps(text)); beside = g.turns.last.locator(".chat-beside"); beside = beside.inner_text() if beside.count() else ""
        check(f"{tag}: 2. it isn't gone on from: the next question is asked in its place", g.turns.count() == had + 1 and "2 / 2" in " ".join(beside.split()) and "BREAK 0" not in text, (g.turns.count(), had, beside, text))
        check(f"{tag}: 4. no console error, no broken page and no 5xx answer in 1 and 2", not g.bad, g.bad)
        g.click("New conversation"); g.ask("SAY 600 10"); before, *_ = g.until(lambda text, *_: len(text) > 1400); g.away = True; o = h.cozy("restart", "--json"); say(f"  restarted: {o.code}", o.out.strip()[-160:]); g.shot("while-it-restarts")
        after, writing, _ = g.until(lambda text, writing, note: writing and len(text) > len(before) + 200 or not writing and (text or note)); g.shot("after-the-restart"); g.back(); text, _, note = g.answer(); g.page.wait_for_timeout(500); g.shot("whole-after-the-restart")
        check(f"{tag}: 3. after a restart the page shows the words again and goes on to the end", squash(text) == words(600) and not note, (len(before), len(after), writing, len(text), note))
        g.click("New conversation"); had = {r["id"] for r in p.runs()}; g.ask("SAY 600 10"); text, writing, note = g.until(lambda text, writing, note: len(text) > 50 or not writing, 20); g.page.wait_for_timeout(500)
        say(f"  the same question again in a new conversation: {len(text)} characters, writing {writing}, {note!r}; runs", [{k: r.get(k) for k in ("number", "status", "reason", "error")} for r in p.runs() if r["id"] not in had]); g.shot("the-same-question"); [say("   ", *l) for l in g.log[-6:]]
        g.until(lambda text, writing, note: not writing, 30); g.click("New conversation"); g.ask("SAY 610 10"); before, *_ = g.until(lambda text, *_: len(text) > 1400); g.away = True; h.kill(); g.page.wait_for_timeout(700); g.shot("while-calcifer-is-gone"); h.start()
        text, writing, note = g.until(lambda text, writing, note: not writing and note and text); g.back(); g.shot("after-the-kill"); text, writing, note = g.last()
        kept = len(squash(text)); check(f"{tag}: 3. after a kill the page shows what was read, less an eighth at most, and says why it ended", words(610).startswith(squash(text)) and kept >= len(before) * 7 // 8 - 8 and note and not writing, (len(before), kept, note)); say(f"  read {len(before)} characters by the kill, shown {kept}: {note!r}")
        g.ask("What did you say just now? RECALL SAY 0 5"); text, _, note = g.answer(); g.shot("next-question-after-the-kill"); say("  it was given:", json.dumps(text)); check(f"{tag}: 3. and the chat goes on from it", f"assistant said {len(squash(words(600))[:kept].split())} words" in text and not note, (text, note))
        g.page.reload(); g.page.locator(".chat-turn").first.wait_for(timeout=30000); g.page.wait_for_timeout(1500); g.shot("the-page-loaded-again"); check(f"{tag}: 3. and all of it is there when the page is loaded again", g.turns.count() == 2 and kept == len(squash(g.turns.first.locator(".chat-answer .md").inner_text())), g.turns.count())
        there, away = [b for b in g.bad if not b[1]], [b for b in g.bad if b[1]]; check(f"{tag}: 4. no console error, no broken page and no 5xx answer while Calcifer is there", not there, there); check(f"{tag}: 4. nor a broken page or 5xx while it's away", not [b for b in away if b[0] != "console"], away)
        say(f"  in the console while it's away: {len(away)}", sorted({b[2] for b in away})[:8])
        one = p.cozy("run", "show", "3", "--json", "--full"); say("  what a run is given:", one.out[:1500])
    except Exception as e: g.shot("broke"); check(f"{tag}: got to the end", False, f"{type(e).__name__}: {e} {g.page.inner_text('body')[:1200]} {g.bad}")
    finally: g.b.close()

SIDE = os.environ.get("SIDE", "mine")
for plain in (True, False):
    p = Project(h, "plain" if plain else "encrypted", plain)
    if plain: installed(p)
    chatted(p)
    with sync_playwright() as pw: talk(pw, p)
finish()
