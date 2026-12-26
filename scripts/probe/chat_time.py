"""cl-1743: how long the box takes from an answer's last word until Send is back, and where that goes: on the machine, in Calcifer, until the
version is told, and in the page. On a runner with the small model (fit_patch.py), on a card with CHAT_TOOL=qwen4/write. Real page, real keys."""
import datetime, os, re, sys
CARD = os.environ.get("CHAT_TOOL")
if CARD:
    from lib import *
    from playwright.sync_api import sync_playwright
    CHROME = dict(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], **({"channel": "chrome"} if not os.environ.get("CHROMIUM") else {}))
    SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True); TOOL = CARD; h = Home("home", os.environ["COZY_MINE"]); own = h.env
    if os.environ.get("CHAT_OWN_HOME"): h.env = lambda: {k: v for k, v in own().items() if not k.startswith("XDG_")}
    say(h.cozy("--version").out.strip()); h.start()
    LOG = ("Fair wind from the north west since noon, all plain sail set and the sea moderate. At two bells we raised a brig to leeward, standing south, who showed no colours. "
           "The carpenter reports nine inches in the well and has sounded it twice. Served out water, three pints to a man. Bread good, cheese poor. Latitude by observation forty-one degrees and ten minutes. ")
    def installed(p): pass
else:
    from fit_lib import *
END = float(os.environ.get("CHAT_END", "inf")); SHORT = int(os.environ.get("CHAT_SHORT", "5")); LONG = [int(n) for n in os.environ.get("CHAT_LONG", "1500 2500 3300").split()]
ROWS = []
WATCH = r"""(() => { const at = () => performance.timeOrigin + performance.now(), t = window.__t = { heard: [], seen: [] }, own = window.fetch
  window.fetch = async (...asked) => { const answer = await own(...asked), url = String(asked[0]?.url ?? asked[0]).split('?')[0]
    if (!answer.body || !(answer.headers.get('content-type') ?? '').includes('event-stream')) return answer
    const [mine, theirs] = answer.body.tee()
    void (async () => { const reader = mine.pipeThrough(new TextDecoderStream()).getReader(); let rest = ''
      try { for (;;) { const { value, done } = await reader.read(); if (done) return; rest += value.replaceAll('\r', ''); for (let i; (i = rest.indexOf('\n\n')) >= 0; rest = rest.slice(i + 2)) { const data = rest.slice(0, i).split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5)).join(''); if (data) t.heard.push([at(), url.slice(-60), data]) } } } catch {} })()
    return new Response(theirs, { status: answer.status, statusText: answer.statusText, headers: answer.headers }) }
  let was = ''; const look = () => { const turn = [...document.querySelectorAll('section.focus-viewport .chat-turn')].at(-1), now = [document.querySelector('.chat-send')?.getAttribute('aria-label') ?? '', turn?.querySelector('.chat-answer')?.innerText.length ?? 0, Boolean(turn?.hasAttribute('data-writing')), document.querySelectorAll('.chat-turn').length]
    if (String(now) !== was) { was = String(now); t.seen.push([at(), ...now]) } }
  addEventListener('DOMContentLoaded', () => new MutationObserver(look).observe(document.documentElement, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['aria-label', 'data-writing', 'data-version'] })) })()"""
def when(stamp): return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000
def logged(run):
    """What Calcifer's log says of the run's end: when it heard of it, when the machine said it, when it was kept."""
    out = {}
    for f in (h.dir/".cozy").rglob("*.log*"):
        try: lines = f.read_text(errors="replace").splitlines()
        except Exception: continue
        for l in lines:
            if run and run in l and "outcome_" in l:
                stamp = re.search(r"\d{4}-\d\d-\d\dT[\d:.]+Z", l); at = re.search(r"machine_at_ms\W+(\d+)", l)
                if stamp and "outcome_received" in l: out["calcifer"] = when(stamp.group()); out["machine"] = float(at.group(1)) if at else None
                if stamp and "outcome_recorded" in l: out["kept"] = when(stamp.group())
    return out
MARKS = Path("/tmp/chat-time.log")
def marks(frm, to):
    if not MARKS.exists(): return []
    out = []
    for line in MARKS.read_text().splitlines():
        at, _, what = line.partition(" ")
        if frm <= float(at) <= to: out.append((float(at), what))
    return out
class Chat:
    def __init__(s, pw, p):
        s.p = p; s.b = pw.chromium.launch(**CHROME); s.page = s.b.new_page(viewport=dict(width=1400, height=1000)); s.bad = []; s.page.on("console", lambda m: m.type == "error" and s.bad.append(m.text[:300])); s.page.add_init_script(WATCH)
        s.page.goto(p.cozy("open", "--json").json()["url"]); s.page.locator(".canvas-root").wait_for(timeout=30000); s.page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); s.page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
        at = s.page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.pointFor('chat', 'body')"); s.page.mouse.dblclick(at["x"], at["y"]); s.box = s.page.locator("section.focus-viewport .chat").get_by_role("textbox", name="Message"); s.box.wait_for()
    def ask(s, kind, words, wait=300):
        s.page.evaluate("() => { window.__t.heard.length = 0; window.__t.seen.length = 0 }"); s.box.click(); (s.page.keyboard.type(words, delay=5) if len(words) < 300 else s.page.keyboard.insert_text(words)); s.page.wait_for_timeout(200); n = s.page.locator(".chat-turn").count(); sent = time.time() * 1000; s.page.keyboard.press("Enter")
        s.page.wait_for_function("(n) => document.querySelectorAll('.chat-turn').length > n", arg=n, timeout=20000); s.page.wait_for_function("() => document.querySelector('.chat-send')?.getAttribute('aria-label') === 'Stop'", timeout=20000)
        try: s.page.wait_for_function("() => document.querySelector('.chat-send')?.getAttribute('aria-label') === 'Send' && !document.querySelector('.chat-turn[data-writing]')", timeout=wait * 1000)
        except Exception as e: s.page.screenshot(path=str(SHOTS/f"{s.p.dir.name}-stuck.png")); check(f"{s.p.dir.name} {kind}: it's answered", False, (str(e)[:200], s.page.locator(".chat-turn").last.inner_text()[:400])); return None
        s.page.wait_for_timeout(1200); t = s.page.evaluate("() => window.__t"); (SHOTS/f"{s.p.dir.name}-{kind}-{len(ROWS)}.json".replace(" ", "_")).write_text(json.dumps(t)); return s.read(kind, sent, t)
    def read(s, kind, sent, t):
        heard = []
        for at, url, data in t["heard"]:
            try: heard.append((at, url, json.loads(data), data))
            except Exception: pass
        if not ROWS: say("what the page hears:", sorted({(url[-24:], d.get("type")) for _, url, d, _ in heard}, key=str))
        words = [(at, d) for at, _, d, _ in heard if "delta" in str(d.get("type")) or d.get("type") == "run.words"]; ends = [at for at, _, d, _ in heard if d.get("type") in ("run.completed", "run.failed")]
        runs = [r for r in s.p.cozy("run", "ls", "--json").json() or [] if isinstance(r, dict)] if False else None
        number = next((d.get("run") or d.get("number") for _, _, d, raw in reversed(heard) if d.get("type") in ("run.completed",)), None); row = {}
        shown = s.p.cozy("get", "chat", "--json").json() or {}
        send = [at for at, label, *_ in t["seen"] if label == "Send"]; stop = next((at for at, label, *_ in t["seen"] if label == "Stop"), sent); back = next((at for at in send if at > stop), None); grew = [at for i, (at, _, n, writing, _) in enumerate(t["seen"]) if writing and at > stop and (i == 0 or t["seen"][i-1][2] != n)]
        version = next((at for at, _, d, raw in heard if at > stop and d.get("type") == "project.changed" and '"cut_short"' not in raw and '"asked"' in raw and '"prefixes"' in raw and not re.search(r'"takes":\[\{', raw)), None)
        full = json.dumps(number)[:1500] if number else ""; id_ = re.search(r'"id":\s*"([0-9a-f-]{16,}|run-[0-9a-f]+)"', full); num = re.search(r'"number":\s*(\d+)', full); log = logged(id_.group(1)) if id_ else {}
        if num: row = s.p.cozy("run", "show", num.group(1), "--json", "--full").json() or {}
        last = max([at for at, _ in words] or [0]) or None; since = lambda at: None if at is None or last is None else round(at - last)
        out = dict(kind=kind, project=s.p.dir.name, first=since(None) if not words else round(words[0][0] - sent), words=len(words), last_seen=since(grew[-1] if grew else None), machine=since(log.get("machine")), calcifer=since(log.get("calcifer")), kept=since(log.get("kept")), told_end=since(ends[-1] if ends else None), version=since(version), button=since(back), tokens=(row.get("result") or {}).get("context"), timing=(row.get("result") or {}).get("timing"), execution_ms=row.get("execution_ms"))
        if len(ROWS) < 1: say("the run's record", json.dumps(row)[:2500]); say("the end as told", full[:1200])
        steps = [(what, since(at)) for at, what in marks(sent, (back or time.time() * 1000) + 500)]; out["steps"] = steps; (SHOTS/f"{s.p.dir.name}-{kind}-{len(ROWS)}-run.json".replace(" ", "_")).write_text(json.dumps(row)); out["settled"] = since(row.get("settled_at_ms")); out["started"] = since(row.get("started_at_ms"))
        ROWS.append(out); say("ROW", json.dumps({k: v for k, v in out.items() if k != "steps"})); print("     steps:", steps, flush=True); return out
def made(p):
    fields = "\n    thinking: true" if os.environ.get("CHAT_THINKING", "1") == "1" else ""
    o = subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'chat:\n  kind: text\n  {TOOL}:\n    prompt: ""{fields}\n', text=True, capture_output=True); check(f"{p.dir.name}: its chat box", o.returncode == 0, o)
ASKS = ["In two sentences: why is the sky blue?", "Name three rivers in France, one line each.", "What is seven times eight? One word.", "Write a haiku about rain.", "Explain a tide in two sentences.", "Which is heavier, a litre of oil or a litre of water?", "Give me a title for a film about lighthouses.", "What does a keel do? Two sentences.", "Say hello in Spanish and in Greek.", "How many days has a leap year?"]
def project(plain):
    p = Project(h, "plain" if plain else "encrypted", plain)
    if plain and p.new.code == 0: installed(p)
    if p.new.code == 0: made(p)
    return p
def plain_(p): return p.dir.name == "plain"
def go(pw, p):
    if p.new.code != 0: return say(p.dir.name, "couldn't be made here")
    g = Chat(pw, p)
    try:
        g.ask("first" if not ROWS else "first here", "Hello, who are you? One sentence.", 900)
        for i in range(SHORT if plain_(p) else max(3, SHORT // 3)):
            if time.time() > END - 60: return say("out of time")
            g.ask("short", ASKS[i % len(ASKS)])
        for n in LONG if plain_(p) else LONG[:1]:
            if time.time() > END - 120: return say("out of time")
            g.page.get_by_role("button", name="New conversation").click(); g.page.wait_for_timeout(400)
            g.ask(f"long {n} read", f"Here is a ship's log. {(LOG * (n // 60 + 1))[:n * 6]} What is this? One sentence.", 600); g.ask(f"long {n}", "And how was the bread? One sentence.", 300)
        g.page.screenshot(path=str(SHOTS/f"{p.dir.name}-end.png")); check(f"{p.dir.name}: no console error", not g.bad, g.bad[:4])
    except Exception as e: g.page.screenshot(path=str(SHOTS/f"{p.dir.name}-broke.png")); check(f"{p.dir.name}: got to the end", False, f"{type(e).__name__}: {e} {g.page.inner_text('body')[:600]}")
    finally: g.b.close(); say("deleted", h.cozy("project", "delete", p.dir, "--yes", "--json").code) if CARD else None
def told():
    (SHOTS/"rows.json").write_text(json.dumps(ROWS, indent=1)); parts = ("last_seen", "settled", "told_end", "version", "button")
    print("ms since the last word came to the page\n" + " ".join(f"{k:>10}" for k in ("project", "first", *parts)), " kind")
    for r in ROWS: print(" ".join(f"{str(r[k] if r[k] is not None else '-'):>10}" for k in ("project", "first", *parts)), "", r["kind"])
    say("done", len(FAILS), FAILS)
if __name__ == "__main__":
    ALL = [project(plain) for plain in (True, False)]
    with sync_playwright() as pw:
        for p in ALL: go(pw, p)
    told(); sys.exit(bool(FAILS))
