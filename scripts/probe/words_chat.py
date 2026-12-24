"""cl-1500: an answer being written while Calcifer restarts or is killed: what each reader got, against what the run kept."""
import os; os.environ["ONLY"] = "chat"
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
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }, { name = "thinking", type = "str", default = "", wire = "optional" }] } }, default = [], wire = "optional" },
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

class Reader:
    """Whoever reads an answer: every piece as it came, and how it was told it ended."""
    def __init__(s, p): s.p, s.text, s.pieces, s.run, s.ended, s.log, s.shrank, s.whole = p, "", 0, None, None, [], [], None
    def begin(s): s.t = threading.Thread(target=s.guard, daemon=True); s.t.start(); return s
    def guard(s):
        try: s.read()
        except Exception as e: s.ended = s.ended or f"{type(e).__name__}: {e}"

class Run(Reader):
    name = "cozy run"
    def read(s):
        q = s.p.h.popen("run", TOOL, f"prompt=SAY {N} {MS}", "--json", cwd=s.p.dir)
        for l in q.stdout:
            try: v = json.loads(l)
            except ValueError: s.log.append(l[:300]); continue
            k = str(v.get("type")); r = v.get("run"); s.run = s.run or (r.get("id") if isinstance(r, dict) else None)
            if k.endswith("output_text.delta"): s.text += v["delta"]; s.pieces += 1; s.last = v
            else: s.log.append(l[:1500])
            if isinstance(r, dict) and r.get("status") == "completed": s.whole = (r.get("result") or {}).get("text")
        s.ended = f"exit {q.wait()} {q.stderr.read()[-600:]}"

class Endpoint(Reader):
    name = "endpoint"
    def read(s):
        c = http.client.HTTPConnection("127.0.0.1", s.p.h.port, timeout=120)
        c.request("POST", f"/v1/projects/{s.p.id}/openai/responses", json.dumps({"model": TOOL, "input": f"SAY {N} {MS}", "stream": True}), {"content-type": "application/json"}); r = c.getresponse()
        if r.status >= 300: s.ended = f"{r.status} {r.read()[:600]}"; return
        for l in r:
            if not l.startswith(b"data:"): continue
            v = json.loads(l[5:]); k = v["type"]; s.run = s.run or (v.get("response") or {}).get("id", "")[5:] or None
            if k == "response.output_text.delta": s.text += v["delta"]; s.pieces += 1
            elif k in ("response.completed", "response.failed", "response.incomplete", "error"): s.ended = f"{k} {json.dumps(v)[-500:]}"
        s.ended = s.ended or "the stream just ended"

from playwright.sync_api import sync_playwright
class Chat(Reader):
    """The real page: a question typed into the chat box, and every state of its answer on the screen."""
    name = "chat box"
    def read(s):
        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = b.new_page(viewport=dict(width=1400, height=900))
            page.add_init_script("""(() => {
              const real = window.fetch; window.wire = []
              const say = (...what) => window.wire.push([Date.now() % 1000000, ...what])
              window.fetch = async (...asked) => {
                const url = String(asked[0]?.url ?? asked[0]).replace(location.origin, ''), init = asked[1] ?? {}, method = init.method ?? asked[0]?.method ?? 'GET'
                const started = Date.now() % 1000000
                try {
                  const answer = await real(...asked)
                  if (url.startsWith('/v1/events') && method === 'GET' && answer.body) {
                    say('events', answer.status); const [one, two] = answer.body.tee()
                    void (async () => { const reader = two.pipeThrough(new TextDecoderStream()).getReader(); try { for (;;) { const { value, done } = await reader.read(); if (done) break; say('heard', value.length > 900 ? value.slice(0, 600) + ' … ' + value.slice(-300) : value) } } catch (e) { say('events broke', String(e)) } say('events ended') })()
                    return new Response(one, { status: answer.status, headers: answer.headers })
                  }
                  answer.clone().text().then((text) => say(method, url, 'asked', started, answer.status, typeof init.body === 'string' ? init.body.slice(0, 300) : '', text.slice(0, 260)), () => {})
                  return answer
                } catch (e) { say(method, url, 'asked', started, String(e)); throw e }
              }
            })()""")
            try:
                page.goto(s.p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000)
                page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000)
                page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
                at = page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.pointFor('chat', 'body')")
                page.mouse.dblclick(at["x"], at["y"]); box = page.locator("section.focus-viewport .chat").get_by_role("textbox", name="Message"); box.wait_for()
                box.click(); page.keyboard.insert_text(f"SAY {N} {MS}"); page.wait_for_timeout(300)
                page.evaluate("""() => {
                  window.said = [] // An encrypted project's page is covered while Calcifer is away, and its chat is mounted anew after.
                  const look = () => { const turns = document.querySelectorAll('section.focus-viewport .chat .chat-turn'), turn = turns[turns.length - 1]; if (!turn) return
                    const now = [turn.querySelector('.chat-answer .md')?.innerText ?? '', turn.hasAttribute('data-writing'), [...turn.querySelectorAll('.chat-note, .chat-failed')].map((e) => e.innerText).join(' | ')]
                    if (JSON.stringify(window.said.at(-1)) !== JSON.stringify(now)) window.said.push(now) }
                  new MutationObserver(look).observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true }) }""")
                page.keyboard.press("Enter"); went = False; t = time.time(); quiet = None; moved = time.time(); s.still = None
                while time.time() - t < 90:
                    said = page.evaluate("() => window.said.splice(0)")
                    for text, writing, note in said:
                        text = text.strip(); went |= writing
                        if len(text) < len(s.text): s.shrank.append((len(s.text), len(text), note)); s.final = text
                        else: s.text = s.final = text; s.pieces += 1
                        s.log.append((round(time.time() - t, 2), len(text), writing, note)); s.writing, s.note = writing, note
                    if said: moved = time.time()
                    elif went and s.writing and not s.still and time.time() - moved > 8:
                        s.still = page.inner_text("body")[:1500]; s.log.append(("still", len(s.still), page.url))
                        wire = page.evaluate("() => window.wire"); broke = next((i for i, w in enumerate(wire) if w[1] in ("events ended", "events broke")), 0)
                        for w in wire[max(0, broke - 4):broke + 120]: say("wire", json.dumps(w)[:900])
                        say("the page 8 s after its last change:", json.dumps(s.still), "in the page now:", page.evaluate("() => [document.querySelectorAll('.chat-turn').length, [...document.querySelectorAll('.chat-turn')].at(-1)?.querySelector('.chat-answer .md')?.innerText.length]"))
                    elif s.still and time.time() - moved > 20: break
                    if said: quiet = None
                    elif went and not s.writing:
                        quiet = quiet or time.time()
                        if time.time() - quiet > 4: break
                    page.wait_for_timeout(20)
                page.screenshot(path=str(T / f"chat-{int(time.time())}.png")); s.ended = f"writing {s.writing}, on screen {len(s.final)} characters, note {s.note!r}"
            except Exception as e: s.ended = f"{type(e).__name__}: {e}"; page.screenshot(path=str(T / "page.png")); s.log.append(page.inner_text("body")[:1500])
            finally: b.close()

def installed(p):
    """The CLI can't install a .wasm of this computer; the page's own address does."""
    ask = {"package": "journeys/talk", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome"); page = b.new_page(); page.goto(p.cozy("open", "--json").json()["url"])
        o = page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); b.close()
    check("it installs", o[0] < 300, o)

def reopened(p):
    """The page opened anew: the newest answer on the screen, and what is said beside it."""
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); page = b.new_page(viewport=dict(width=1400, height=900))
        try:
            page.goto(p.cozy("open", "--json").json()["url"]); page.locator(".canvas-root").wait_for(timeout=30000)
            page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
            at = page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.pointFor('chat', 'body')"); page.mouse.dblclick(at["x"], at["y"])
            page.locator("section.focus-viewport .chat").get_by_role("textbox", name="Message").wait_for(); page.wait_for_timeout(1500)
            return page.evaluate("() => { const turns = document.querySelectorAll('section.focus-viewport .chat-turn'), turn = turns[turns.length - 1]; return turn ? [turn.querySelector('.chat-answer .md')?.innerText.trim() ?? '', turn.hasAttribute('data-writing'), [...turn.querySelectorAll('.chat-note, .chat-failed')].map((e) => e.innerText).join(' | ')] : ['', false, 'no turn'] }")
        except Exception as e: return ["", None, f"{type(e).__name__}: {e} {page.inner_text('body')[:800]}"]
        finally: b.close()

def chatted(p):
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'chat:\n  kind: text\n  {TOOL}:\n    prompt: ""\n', text=True, capture_output=True); check(f"{p.dir.name}: its chat box", o.returncode == 0, o)

def at_first(kind): return not any(ok for what, ok, _ in RESULTS if kind.name in what and 'no hole' in what) or not trial.said

def ends(r, wait=60):
    r.t.join(wait); return not r.t.is_alive()

def newest(p, had):
    return next((r for r in p.runs() if r["id"] not in had), {})

def trial(p, kind, how, at):
    tag = f"{how} at {at} ({kind.name}, {p.dir.name})"; had = {r["id"] for r in p.runs()}; r = kind(p).begin(); t = time.time()
    want = {"5%": N * 7 // 20, "50%": N * 7 // 2, "95%": N * 7 * 19 // 20, "the last word": N * 7 - 1, "never": 1 << 30}[at]
    while len(r.text) < want and r.t.is_alive() and time.time() - t < 90: time.sleep(0.001)
    seen = r.text; out = None; trial.said = bool(seen)
    if at != "never" and r.t.is_alive():
        if how == "restart": out = h.cozy("restart", "--json")
        else: h.kill(); out = h.start()
        say(tag, "seen by then", len(seen), "|", out.code, out.out[-200:].strip(), out.err[-200:].strip(), f"{out.ms:.0f} ms")
    over = ends(r); check(f"{tag}: the reader is told an end", over and r.ended, (r.ended, r.log[-3:]))
    run = newest(p, had); rid = run.get("id") or r.run; t = time.time()
    while rid and time.time() - t < 60:
        shown = p.cozy("run", "show", rid, "--json", "--full").json() or {}; v = shown.get("run", shown)
        if v.get("status") in ("completed", "failed", "canceled"): break
        time.sleep(0.2)
    else: v = {}
    kept = ((v.get("result") or {}).get("text") or ""); got = r.text; end = v.get("status")
    say(tag, "=>", end, v.get("reason") or v.get("error") or "", "kept", len(kept), "got", len(got), "of", len(full), "| told:", str(r.ended)[:400], "| shrank", r.shrank[:4])
    squash = lambda s: " ".join(s.split())
    check(f"{tag}: what the reader got has no hole, and each piece once", squash(full).startswith(squash(got)), got[-120:])
    if end == "completed": check(f"{tag}: completed, so the run keeps all of it", kept == full, (len(kept), kept[-60:]))
    else: check(f"{tag}: {end}, so the run keeps what was read but for the last 256 bytes or an eighth", most(kept, got), (len(kept), len(got)))
    if end == "completed": check(f"{tag}: completed, so the reader has all of it or is told it hasn't", squash(got) == squash(full) or r.whole == full or not any(ok in str(r.ended) for ok in ("exit 0", "completed", "just ended")), (len(got), r.ended))
    if kind is Chat: check(f"{tag}: the screen ends with what was read", not r.shrank or most(r.final, r.text), (r.shrank[:4], r.ended))
    if kind is Chat and at != "never":
        text, writing, note = reopened(p); say(f"{tag}: opened again, the page shows {len(text)} characters, writing {writing}, note {note!r}")
        check(f"{tag}: opened again, the page shows what was read", most(text, got) if end != "completed" else squash(text) == squash(full), (len(text), len(got))); check(f"{tag}: and says how it ended", not writing and (end == "completed" or note), note)
    if r.shrank or not over or not r.text: say(json.dumps(r.log[-12:]))

ONLY = os.environ.get("ONLY")
for plain in (True, False):
    p = Project(h, "plain" if plain else "encrypted", plain); p.id = p.info.get("id") or p.info["project"]["id"]; say(p.info)
    if plain: installed(p)
    chatted(p)
    for kind in (Run, Endpoint, Chat):
        if ONLY == "chat" and (kind is not Chat or plain): continue
        trial(p, kind, "nothing", "never")
        if FAILS and plain and at_first(kind): continue
        for how in ("restart", "kill"):
            for at in ("50%",) if ONLY else ("5%", "50%", "95%", "the last word"): trial(p, kind, how, at)
finish()
