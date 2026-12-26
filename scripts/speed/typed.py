# Do words just typed ever go from the field? A sentence, word by word by keyboard, into an open prompt after the event stream broke off once.
# PAGE: which page. HOW=busy: six other programs want the processor; late: each frame comes 250 ms late; other: another card changes all the
# time, and the news of it comes 250 ms late. After the browser test of #5973.
from lib import *
import threading
h = Home(); tag, how, runs = os.environ["PAGE"], os.environ["HOW"], int(os.environ.get("RUNS", "12")); proj = W/"projects"/f"typed-{tag}"
if not proj.exists(): h.project(proj.name, plain=True)
url = json.loads(h.cozy("open", "--json", cwd=proj).stdout.strip().splitlines()[-1])["url"].split("?")[0].rstrip("/")
STREAM = """(() => { const own = window.fetch, s = { down: false, cut: [], late: %d }; window.s = s
  window.fetch = async (what, more) => {
    if (!String(what.url ?? what).endsWith('/v1/events')) return own(what, more)
    if (s.down) throw new TypeError('Failed to fetch')
    const cut = new AbortController(); s.cut.push(() => cut.abort())
    const answer = await own(what, { ...more, signal: AbortSignal.any([cut.signal, ...(more?.signal ? [more.signal] : [])]) })
    if (!s.late || !answer.body) return answer
    const from = answer.body.getReader(), then = (f) => setTimeout(() => { try { f() } catch {} }, s.late)
    return new Response(new ReadableStream({ async start(to) { try { for (;;) { const { done, value } = await from.read(); if (done) break; then(() => to.enqueue(value)) } then(() => to.close()) } catch (error) { to.error(error) } }, cancel: (why) => from.cancel(why) }), { status: answer.status, headers: answer.headers })
  } })()""" % (250 if how == "other" else 0)
FRAMES = "(() => { const own = window.requestAnimationFrame.bind(window); window.requestAnimationFrame = (then) => window.setTimeout(() => own(then), 250) })()"
WATCH = """(f) => { const at = window.at = [f.textContent], look = () => { if (at.at(-1) !== f.textContent) at.push(f.textContent) }, frame = () => { look(); requestAnimationFrame(frame) }; frame(); new MutationObserver(look).observe(f, { subtree: true, childList: true, characterData: true }) }"""
words = " and then it sits down and looks at the sea for a while until the rain comes in from the west"
box = lambda name, words: f'{name}:\n  kind: image\n  qwen-image-2/image:\n    prompt: "{words}"\n'
fell = wrong = 0; busy = [subprocess.Popen(["sh", "-c", "while :; do :; done"]) for _ in range(6)] if how == "busy" else []; on = threading.Event(); edits = [0]
def others():
    while on.is_set(): edits[0] += 1; h.cozy("apply", "-f", "-", cwd=proj, stdin=box("hat", f"a hat, {edits[0]}")); time.sleep(.05)
try:
    with sync_playwright() as pw:
        g = Page(pw, h); g.p.add_init_script(STREAM)
        if how == "late": g.p.add_init_script(FRAMES)
        for n in range(runs):
            name = f"shot_{how}_{n}"; h.cozy("apply", "-f", "-", cwd=proj, stdin=box("hat", "a hat") + box(name, "a red fox on a pier"))
            g.p.goto(f"{url}/nodes/{name}"); field = g.p.locator(f'[data-focused-asset="{name}"] .focus-body .mention-text').first
            def before_the_pier(): field.click(timeout=30000); g.p.keyboard.press("End"); [g.p.keyboard.press("ArrowLeft") for _ in " on a pier"]
            before_the_pier(); g.p.keyboard.type(", quick")
            g.js("() => { s.down = true; for (const cut of s.cut.splice(0)) cut() }"); g.wait(400); g.js("() => { s.down = false }")
            field.wait_for(timeout=30000); g.wait(300); before_the_pier(); field.evaluate(WATCH)
            if how == "other": on.set(); t = threading.Thread(target=others); t.start()
            for word in words.split(): g.p.keyboard.type(" " + word, delay=5); g.p.wait_for_timeout(260)
            on.clear(); t.join() if how == "other" else None; g.wait(2500)
            seen = g.js("() => window.at"); back = [f"{a[-30:]} -> {b[-30:]}" for a, b in zip(seen, seen[1:]) if len(b) < len(a)]
            want = f"a red fox, quick{words} on a pier"; says = field.text_content(); saved = json.loads(h.cozy("get", name, "--json", cwd=proj).stdout)["nodes"][name]["qwen-image-2/image"]["prompt"]
            fell += bool(back); bad = says != want or saved != want; wrong += bad
            print("TYPED", tag, how, n, "WRONG" if bad else "ok", len(seen), "states", json.dumps(back[:4]) if back else "", json.dumps([says, saved]) if bad else "", flush=True)
            if n in (0, runs - 1): g.shot(f"{tag}-{how}-{n}")
        print(f"SUMMARY {tag} {how}: fell back in {fell} of {runs}, wrong at the end in {wrong}; the other card changed {edits[0]} times; 5xx", [r["u"][-60:] for r in g.reqs if r.get("status", 0) >= 500], flush=True); g.close()
finally: [p.kill() for p in busy]
