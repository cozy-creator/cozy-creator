# Calcifer stopped, a render agreed to in a chat (or asked on a card), taken back, Calcifer started: nothing runs, nothing is rented. The real
# program, stopped and started. No model runs here, so a chat's answer that calls `render` is put in the project's record while Calcifer is down,
# as a project from before answers were kept in its document has it; what it asks its person then is Calcifer's own. For the rental the browser is told
# of a sign-in, a card and its price; the yes itself goes to Calcifer.
from lib import *
import hashlib, sqlite3, re
h = Home(); tag = os.environ.get("PAGE", "x") + ("rent" if os.environ.get("RENT") else ""); proj = h.project(f"away-{tag}", plain=True); FAILS = [];
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", tag, what, *[str(m)[:1500] for m in more], flush=True)
    if not ok: FAILS.append(what)
def up(): o = h.cozy("open", "--port", "18818", "--json"); return o.returncode
def down():
    alive = lambda: subprocess.run(["pgrep", "-f", COZY], capture_output=True, text=True).stdout.split()
    subprocess.run(["pkill", "-TERM", "-f", COZY]); end = time.time() + 30
    while alive() and time.time() < end: time.sleep(.3)
    if alive(): raise SystemExit("Calcifer wasn't stopped")
    say("Calcifer stopped")
up(); chats = [f"ask{i}{tag}" for i in range(1, 6)]; lamps = {c: f"lamp{c[3:]}" for c in chats}; card_ = f"kite{tag}"
picture_ = lambda said: {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": said}}
o = h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({**{l: picture_("a lamp") for l in lamps.values()}, card_: picture_("a kite"), **{c: {"kind": "text", "qwen3.5/write": {"prompt": "", "tools": {"functions": ["render"]}}} for c in chats}})); say("made", o.returncode, o.stdout[-300:])
down(); db = sqlite3.connect(proj/"project.db"); ids = dict(db.execute("SELECT name, id FROM boxes")); meta = dict(db.execute("SELECT key, value FROM meta WHERE key IN ('id', 'code')")); me = next(p for p in (h.dir/".cozy").rglob("id") if "calcifer" in str(p)).read_text().strip()
answers = {c: f"{i:02x}" * 16 for i, c in enumerate(chats, 161)}
(proj/"files").mkdir(exist_ok=True)
for c in chats:
    words = f"I'll render {lamps[c]} for you.".encode(); sha = hashlib.sha256(words).hexdigest(); (proj/"files"/f"{sha}.txt").write_bytes(words); db.execute("INSERT OR REPLACE INTO lock_files (sha256, record) VALUES (?, ?)", (f"sha256:{sha}", json.dumps(dict(ext=".txt"))))
    db.execute("INSERT OR REPLACE INTO lock_assets (key, record) VALUES (?, ?)", (c, json.dumps(dict(id=ids[c], name=c, kind="text", numbered=1))))
    db.execute("INSERT OR REPLACE INTO versions (key, number, discarded, record) VALUES (?, 1, 0, ?)", (c, json.dumps(dict(id=answers[c], number=1, inputs="", files=dict(text=f"sha256:{sha}"), tool="qwen3.5/write", fields=dict(prompt=f"Render {lamps[c]}, please."), turn=dict(prompt=dict(text=f"Render {lamps[c]}, please."), functions=["render"], calls=[dict(id="c1", name="render", arguments=json.dumps(dict(names=[lamps[c]])), own=True)])))))
walk = db.execute("SELECT record FROM walk").fetchone(); walk = json.loads(walk[0]) if walk else {}; walk["bound"] = dict(project=meta["id"], calcifer=me); walk.setdefault("walk", {})["works"] = {answers[c]: dict(name=c, target=dict(on=[], hub="", any=True)) for c in chats}
db.execute("INSERT OR REPLACE INTO walk (id, record) VALUES (1, ?)", (json.dumps(walk),)); db.commit(); db.close(); up()
def record(): 
    c = sqlite3.connect(f"file:{proj/'project.db'}?mode=ro", uri=True); walk = c.execute("SELECT record FROM walk").fetchone(); walk = json.loads(walk[0]) if walk else {}
    turns = {k: json.loads(r).get("turn", {}) for k, r in c.execute("SELECT key, record FROM versions")}; tables = {t for t, in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}; runs = c.execute("SELECT count(*) FROM runs").fetchone()[0] if "runs" in tables else "no table"; c.close()
    return dict(works=sorted(w["name"] for w in walk.get("walk", {}).get("works", {}).values()), asks=[t["asset"] for a in walk.get("walk", {}).get("asks", []) for t in a["takes"]], pending=len(walk.get("pending", {})), runs=runs, ended={k: t.get("ended", "") for k, t in turns.items()}, did={k: {i: d.get("said") for i, d in t.get("did", {}).items()} for k, t in turns.items()})
PRETEND = r"""() => { const send = window.fetch; window.fetch = async (what, how = {}) => { const url = String(what.url ?? what).split('?')[0], reply = (body) => new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } })
  if (!window.__rent) return send(what, how)
  if (url.endsWith('/v1/rental-skus')) return reply({ rental_skus: [{ name: 'rtx-4090', accelerator_model: 'RTX 4090', base_worker_profile: 'cuda', compute_capability: '8.9', vram_gb: 24, widths: [{ accelerator_count: 1, price_usd_micros_per_hour: 400000, container_disk_gb: 100, expected_price: { hours: 1, download_gb: 1, gpu_usd_micros: 400000, disk_usd_micros: 0, download_usd_micros: 0, total_usd_micros: 400000 } }] }] })
  if (url.endsWith('/render-quotes')) return reply({ sku: 'rtx-4090', gpus: 1, quote: { usd_micros_per_hour: 400000, disk_gb: 100, expected_hours: 1, expected_download_gb: 1, expected_total_usd_micros: 400000, agreed: { usd_micros_per_hour: 400000 } } })
  const answer = await send(what, how); if (!answer.ok || !(/\/v1\/(status|machines)$/.test(url) || /\/v1\/projects\/[^/]+(\/read)?$/.test(url))) return answer
  const said = await answer.clone().json(); if (url.endsWith('/status')) Object.assign(said, { signed_in: true, local_usable: false }); else if (url.endsWith('/v1/machines')) said.signed_out = []; else if ('machines' in said) said.machines = []
  return new Response(JSON.stringify(said), { status: answer.status, headers: answer.headers }) } }"""
with sync_playwright() as pw:
    g = Page(pw, h, profile=W/f"profile-away-{tag}"); g.p.on("dialog", lambda x: (print("DIALOG", x.type, flush=True), x.accept())); g.p.add_init_script(f"({PRETEND})(); window.__rent = {json.dumps(bool(os.environ.get('RENT')))}")
    def text(sel=".focus-viewport"): return g.js("(s) => (document.querySelector(s)?.innerText ?? '').replace(/cozy1-[0-9a-f-]+/g, 'cozy1-…')", sel).replace("\n", " | ")
    def soon(f, ms=20000):
        end = time.time() + ms / 1000
        while time.time() < end:
            if f(): return True
            g.wait(250)
        return bool(f())
    def writes(n): return [(r["u"].split("?")[0].split("/", 3)[-1][-44:], r["body"][:150], r.get("status") or r.get("cut") or "no answer") for r in g.reqs[n:] if r["m"] not in ("GET", "HEAD") and r["u"].split("?")[0].endswith(("/work", "/cancel", "/runs"))]
    def esc():
        for _ in range(6):
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
            g.p.keyboard.press("Escape"); g.wait(900)
    def start(): g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500)
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2500)
    def press(name, ms=6000): 
        b = g.p.locator(".focus-viewport").get_by_role("button", name=name).first
        try: b.click(timeout=ms); return True
        except Exception as e: print("couldn't press", name, str(e)[:200].replace("\n", " ")); return False
    def went(n, path): return [w for w in writes(n) if ("/" + w[0]).endswith("/" + path.strip("/")) and isinstance(w[2], int)]
    def back(n, what):
        up(); check(f"{what}: once Calcifer is back, the cancel reaches it", soon(lambda: any(w[2] == 200 for w in went(n, "cancel")), 90000), writes(n)); g.wait(9000)
    start(); r = record(); say("what Calcifer made of the answers", r); check("each chat asks to render", soon(lambda: sorted(record()["works"]) == sorted(chats), 5000), r); g.shot(f"{tag}-0-canvas"); dbl(chats[0]); print("a chat", json.dumps(next((a for a in g.js("async () => (await fetch(`/v1/projects/${location.pathname.split('/')[2]}`)).json()")["assets"] if a["name"] == chats[0]), None))[:1500])
    if not soon(lambda: "wants to" in text(), 8000): g.shot(f"{tag}-0-asks-nothing"); raise SystemExit(f"the chat asks nothing: {text()[-300:]}")
    esc()
    def pick():
        if os.environ.get("RENT"): g.p.locator(".chat-asks select[aria-label='New rental']").select_option(index=1); g.wait(1500)
    # 1: with a rental, or on this computer. 2: the same with words in the message field.
    for chat, words in ((chats[0], ""), (chats[1], "and a hat")):
        rent = bool(os.environ.get("RENT")); label = f"{'with a rental' if rent else 'here'}{', with words in the message field' if words else ''}"; dbl(chat); say("the chat", text()[-400:]); n = len(g.reqs)
        if words: g.p.keyboard.type(words); g.wait(700)
        pick()
        g.shot(f"{tag}-{chat}-asks"); down(); g.wait(2000); ok = press(re.compile("^Render( on a new.*)?$")); g.wait(2500); g.shot(f"{tag}-{chat}-pressed"); check(f"{label}: Render is pressed while Calcifer is away, and the page says it waits", ok and "Waiting" in text(), text()[-300:], writes(n))
        check(f"{label}: Stop is there", press("Stop")); g.wait(1500); g.shot(f"{tag}-{chat}-stopped"); check(f"{label}: it waits no more", "Waiting" not in text(), text()[-300:]); back(n, label); g.shot(f"{tag}-{chat}-back"); r = record()
        check(f"{label}: the yes never reaches it", not went(n, "/work"), writes(n)); check(f"{label}: nothing is rendered or rented", not r["asks"] and not r["pending"] and not r["runs"], r); check(f"{label}: the chat says that it was stopped", "You stopped it" in text(), text()[-300:], r["ended"].get(chat)); say("machines", h.cozy("machine", "ls", "--json").stdout.strip()[-300:]); esc()
    # 3: a render asked on its card. With no machine up it asks for one instead.
    if not os.environ.get("RENT"): dbl(card_); n = len(g.reqs); down(); g.wait(2000); g.p.locator("button[aria-label=Render]").first.click(); g.wait(2000); g.shot(f"{tag}-card-pressed"); say("tried", writes(n)); ok = press(re.compile("^(Cancel|Stop)"), 4000); g.wait(1500); g.shot(f"{tag}-card-canceled"); check("a card: Cancel is there", ok, text()[:400]); back(n, "a card"); r = record(); check("a card: its render never reaches it", not went(n, "/runs"), writes(n)); check("a card: nothing is rendered", not r["asks"] and not r["pending"] and not r["runs"], r); g.shot(f"{tag}-card-back"); esc()
    # 4, 5: the tab reloaded while Calcifer is away: the chat still asks, whether or not Stop was pressed.
    for chat, stop in ((chats[2], False), (chats[3], True)):
        label = "reloaded after Stop" if stop else "reloaded"; dbl(chat); pick(); n = len(g.reqs); down(); g.wait(2000); press(re.compile("^Render")); g.wait(2000)
        if stop: press("Stop"); g.wait(1200)
        try: g.p.goto(g.url, timeout=8000)
        except Exception as e: say("reloaded:", str(e)[:90].replace("\n", " "))
        g.wait(1500); up(); start(); g.wait(9000); r = record(); check(f"{label}: nothing is sent, rendered or rented", not went(n, "/work") and not r["asks"] and not r["pending"] and not r["runs"], writes(n), r); dbl(chat); g.shot(f"{tag}-{chat}-reloaded"); check(f"{label}: the chat still asks", chat in r["works"] and "render" in text(), text()[-300:]); esc()
    # 6: agreed to while Calcifer is away and left so: it goes, once, when it's back.
    if not os.environ.get("RENT"):
        chat = chats[4]; dbl(chat); n = len(g.reqs); down(); g.wait(2000); press(re.compile("^Render")); g.wait(2000); up(); check("not taken back: it goes once Calcifer is back", soon(lambda: went(n, "/work"), 90000), writes(n)); g.wait(6000); r = record(); check("not taken back: it's rendered, once", len(went(n, "/work")) == 1 and r["asks"] == [lamps[chat]] or r["runs"] == 1, r, writes(n)); g.shot(f"{tag}-{chat}-goes"); esc()
    print("5xx", [(r["u"][:90], r["status"]) for r in g.reqs if r.get("status", 0) >= 500]); print("4xx", [(r["m"], r["u"][:90], r["status"]) for r in g.reqs if 400 <= r.get("status", 0) < 500][:12]); print("console", g.bad[:12]); print("FAILS", tag, len(FAILS), FAILS, flush=True); g.close()
sys.exit(bool(FAILS))
