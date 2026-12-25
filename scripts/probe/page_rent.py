"""cl-1548 in the page, as a person uses it: a render with no machine up, a card chosen from the list, its count and price, and backing out; the run form's and a chat's rental alike.
The Hub is a stand-in on loopback that signs a made-up account in, passes the public reads on to the real one (its cards and prices are today's), prices a quote from that list, and rents nothing."""
import base64, os, re, threading, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from lib import *

REAL, ASKED, UNKNOWN = "https://tensorhub.com", [], []
SKUS = json.load(urllib.request.urlopen(urllib.request.Request(REAL + "/v1/rental-skus", headers={"User-Agent": "cozy"}), timeout=60))
say("cards for rent today:", len(SKUS), [(s["name"], [w["accelerator_count"] for w in s["widths"]]) for s in SKUS])
b32 = lambda n: base64.urlsafe_b64encode(bytes([n]) * 32).decode().rstrip("=")
TOKEN = {"token_set": {"token_type": "Bearer", "access_token": "stand-in", "expires_in": 86400}, "device_key": {"id": "dk_stand_in"}}
OWN = {
    ("POST", "/v1/auth/v1/device-keys/enroll/begin"): {"enrollment_id": "enr_1", "challenge": b32(17)}, ("POST", "/v1/auth/v1/device-keys/enroll/finish"): TOKEN,
    ("POST", "/v1/auth/v1/device-keys/login/begin"): {"challenge_id": "chl_1", "challenge": b32(34)}, ("POST", "/v1/auth/v1/device-keys/login/finish"): TOKEN,
    ("GET", "/v1/accounts/current"): {"name": "scratch", "user_id": "00000000-0000-0000-0000-000000000001", "orgs": [], "admin": False},
    ("GET", "/v1/credit"): {"credit": {"available_usd_micros": 50_000_000}}, ("GET", "/v1/rentals"): {"rentals": []}, ("POST", "/v1/run-reports"): {},
}

class Hub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *_): pass
    def answer(s, status, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        s.send_response(status); s.send_header("Content-Type", kind); s.send_header("Content-Length", str(len(body))); s.end_headers(); s.wfile.write(body)
    def go(s):
        path = s.path.split("?")[0]; raw = s.rfile.read(int(s.headers.get("Content-Length") or 0)); own = OWN.get((s.command, path))
        try: ask = json.loads(raw or b"null")
        except ValueError: ask = None
        ASKED.append((s.command, path, ask if "rental" in path else None))
        if own is not None: return s.answer(200, own)
        if (s.command, path) == ("POST", "/v1/rental-quotes"):
            sku = next((x for x in SKUS if x["name"] == ask["sku"]), None); width = sku and next((w for w in sku["widths"] if w["accelerator_count"] == (ask.get("accelerator_count") or 1)), None)
            if not width: return s.answer(409, {"error": {"code": "rental.sku_unavailable", "message": f"no {ask['sku']} x{ask.get('accelerator_count')} is on sale now", "remedy": "pick another"}})
            return s.answer(200, {**{k: v for k, v in sku.items() if k != "widths"}, **width})
        if s.command != "GET": return s.answer(403, {"error": {"code": "stand_in", "message": "the stand-in Hub does nothing", "remedy": ""}})
        try:
            with urllib.request.urlopen(urllib.request.Request(REAL + s.path, headers={"User-Agent": "cozy", "Accept": s.headers.get("Accept") or "*/*"}), timeout=60) as r: s.answer(r.status, r.read(), r.headers.get("Content-Type") or "application/json")
        # What the real Hub keeps from a stranger, it says isn't there to an account that has nothing.
        except urllib.error.HTTPError as e:
            if e.code == 401: UNKNOWN.append(s.path); return s.answer(404, {"error": {"code": "not_found", "message": "there is no such package", "remedy": ""}})
            s.answer(e.code, e.read(), e.headers.get("Content-Type") or "application/json")
        except OSError as e: s.answer(504, {"error": {"code": "stand_in", "message": str(e), "remedy": ""}})
    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = go

hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=hub.serve_forever, daemon=True).start()
HUB = f"http://127.0.0.1:{hub.server_port}"
# The list as it was at the start: a card that sells out meanwhile leaves the real one.
OWN[("GET", "/v1/rental-skus")] = SKUS
OWN[("GET", "/v1/execution-environment")] = {"environment": {"TENSORHUB_ORIGIN": HUB, "TENSORHUB_PUBLIC_ORIGIN": HUB}}
quotes = lambda: [(a["sku"], a.get("accelerator_count")) for m, p, a in ASKED if (m, p) == ("POST", "/v1/rental-quotes")]
ordered = lambda: [(m, p, a) for m, p, a in ASKED if p == "/v1/rental-placements" or p.startswith("/v1/rentals") and m != "GET"]

h = Home("home", os.environ["COZY_MINE"]); (h.dir / ".cozy").mkdir(exist_ok=True); (h.dir / ".cozy/config.toml").write_text(f'hub_url = "{HUB}"\n')
say(h.cozy("--version").out.strip()); h.start(); package(h)
import wasmtime
d = T / "asks"; d.mkdir(exist_ok=True)
SAYS = json.dumps({"text": "I'll render it.", "finish_reason": "tool_calls", "items": [{"calls": [{"id": "call_0", "name": "render", "arguments": json.dumps({"names": ["shot_1"]})}], "thinking": ""}]})
wat = (HERE / "echo.wat").read_text(); data = "".join(f"\\{c:02x}" for c in SAYS.encode()); assert len(SAYS) < 500
wat = wat.replace('(import "host" "log" (func $log (param i32 i32 i32)))', f'(import "host" "log" (func $log (param i32 i32 i32)))\n    (data (i32.const 512) "{data}")').replace("(i32.store (i32.const 4) (local.get $request))", "(i32.store (i32.const 4) (i32.const 512))").replace("(i32.store (i32.const 8) (local.get $request_len))", f"(i32.store (i32.const 8) (i32.const {len(SAYS)}))")
(d / "module.wasm").write_bytes(bytes(wasmtime.wat2wasm(wat)))
(d / "cozy.toml").write_text('''[package]
name = "journeys/asks"
version = "0.1.0"
summary = "Always wants to render shot_1"

[[functions]]
name = "chat"
accelerator = false
tool = { label = "Asks" }
[functions.request]
fields = [
  { name = "prompt", type = { prompt = ["image"] }, wire = "required" },
  { name = "messages", type = { list = { name = "Message", fields = [{ name = "role", type = "str" }, { name = "text", type = "str" }] } }, default = [], wire = "optional" },
  { name = "tools", type = { map = { key = "str", value = "any" } }, default = {}, wire = "optional", extra = { hidden = true } },
]
[functions.result]
fields = [{ name = "text", type = "str" }, { name = "finish_reason", type = "str" }, { name = "items", type = { list = "json" } }]
''')
o = h.cozy("package", "build", d, "--json"); check("the asking package builds", o.code == 0, o); shutil.copy(d / "manifest.json", d / "interface.json")

from playwright.sync_api import sync_playwright, expect
SHOTS = T / "damaged"; SHOTS.mkdir(exist_ok=True)

# The page is told what Calcifer says on a Mac or in Windows, that this computer renders nothing itself, once `renders-nothing` is set. All else is this Calcifer's own.
ELSEWHERE = """(() => { const real = window.fetch; window.fetch = async (...asked) => {
  const answer = await real(...asked), url = new URL(asked[0] instanceof Request ? asked[0].url : String(asked[0]), location.href)
  if (url.pathname !== '/v1/status' || !answer.ok || !sessionStorage.getItem('renders-nothing')) return answer
  return new Response(JSON.stringify({ ...(await answer.json()), local_usable: false }), { status: answer.status, headers: { 'Content-Type': 'application/json' } })
} })()"""

# Who takes the caret, and when: every focus() with where it was called from, every focus that lands, every key.
FOCUSES = """(() => { const log = window.focuses = [], at = () => Math.round(performance.now()), called = (e) => e?.getAttribute ? `${e.tagName}.${e.className} ${e.getAttribute('aria-label') ?? ''}` : String(e)
  const real = HTMLElement.prototype.focus; HTMLElement.prototype.focus = function (...a) { log.push([at(), 'focus()', called(this), new Error().stack.split('\\n').slice(2, 7).map((l) => l.trim()).join(' < ')]); return real.apply(this, a) }
  for (const kind of ['focusin', 'keydown', 'mousedown']) window.addEventListener(kind, (e) => log.push([at(), kind, called(e.target), e.key ?? '']), true)
})()"""

class Page:
    """The real page, with a real mouse and keyboard: every step is a screenshot, and everything it says is wrong is kept."""
    def __init__(s, pw, home, tag):
        s.home, s.tag, s.bad, s.shots = home, tag, [], 0
        s.b = pw.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]); s.page = page = s.b.new_page(viewport=dict(width=1440, height=1000)); page.set_default_timeout(20000)
        page.add_init_script(ELSEWHERE); page.add_init_script(FOCUSES); page.on("console", lambda m: m.type == "error" and s.bad.append(f"console: {m.text[:300]} {(m.location or {}).get('url', '')}"))
        page.on("pageerror", lambda e: s.bad.append(f"page: {e}"[:400])); page.on("response", lambda r: r.status >= 400 and s.bad.append(f"{r.status} {r.request.method} {r.url} {(r.request.post_data or '')[:200]}"))
    def renders_here(s, here): s.page.evaluate("(here) => here ? sessionStorage.removeItem('renders-nothing') : sessionStorage.setItem('renders-nothing', '1')", here); s.page.goto(s.url); s.page.reload(); s.page.locator(".canvas-root").wait_for(timeout=30000); s.ready()
    def open(s, p, at=""):
        url = p.cozy("open", "--json").json()["url"]; s.page.goto(url); s.page.locator(".canvas-root").wait_for(timeout=30000); s.ready(); s.url = s.page.url.split("?")[0].rstrip("/")
    def ready(s):
        s.page.wait_for_function("() => document.querySelector('.canvas-root')?.canvasInspection?.resources().graphics?.state === 'ready'", timeout=30000); s.page.evaluate("() => document.querySelector('.canvas-root').canvasInspection.idle()")
    def shot(s, name): s.page.wait_for_timeout(350); s.shots += 1; s.page.screenshot(path=str(SHOTS / f"{s.tag}-{s.shots:02}-{name}.png"))
    def click(s, what):
        what.scroll_into_view_if_needed(); at = what.bounding_box(); s.page.mouse.click(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    def back(s): s.click(s.page.locator("a.iconb[aria-label=Close]")); s.page.locator("a.iconb[aria-label=Close]").wait_for(state="detached"); s.ready()
    def focus(s, box):
        at = s.page.evaluate("(box) => document.querySelector('.canvas-root').canvasInspection.pointFor(box, 'body')", box); s.page.mouse.dblclick(at["x"], at["y"]); s.page.locator("section.focus-viewport").wait_for()
    def choose(s, select, label):
        """By the keyboard, as a person types a list's entry: the list opened, its words typed, Enter. Only what has a key: a × would be put in at the text cursor, wherever that is."""
        s.click(select); s.page.keyboard.type(label.split("×")[0], delay=15); s.page.keyboard.press("Enter"); s.page.wait_for_timeout(200)
        now = select.evaluate("(e) => e.selectedOptions[0]?.textContent ?? ''")
        if not now.startswith(label):
            say(f"  typed {label!r}, and it holds {now!r}: by the arrows"); want = select.evaluate("(e, label) => [...e.options].findIndex((o) => o.textContent.startsWith(label))", label); select.focus(); s.page.keyboard.press("Home")
            for _ in range(80):
                at = select.evaluate("(e) => e.selectedIndex")
                if at == want: break
                s.page.keyboard.press("ArrowDown" if at < want else "ArrowUp")
        now = select.evaluate("(e) => e.selectedOptions[0]?.textContent ?? ''"); check(f"{s.tag}: {label!r} is chosen by the keyboard", now.startswith(label), now)
    def clean(s, what, but=()):
        bad = [b for b in s.bad if not any(x in b for x in but)]; check(f"{s.tag}: {what}: no error in the console, no broken page, no 4xx or 5xx answer", not bad, "\n".join(bad)); s.bad.clear()

money = lambda name, count: f"${next(w for w in next(x for x in SKUS if x['name'] == name)['widths'] if w['accelerator_count'] == count)['price_usd_micros_per_hour'] / 1e6:.2f}/h"
listed = lambda select: select.evaluate("(e) => [...e.options].map((o) => o.textContent.trim())")
HUBS = re.compile(r"hub picks|the hub's pick|cozy picks a card", re.I)
CARD, MORE = "rtx-5090", 2

def whole(g, where, button):
    """The button that states the price is in sight, to its last letter."""
    cut = button.evaluate("""(e) => { const at = e.getBoundingClientRect(), seen = (x) => { const top = document.elementFromPoint(x, at.top + at.height / 2); return top && (e === top || e.contains(top)) }; return !(seen(at.left + 3) && seen(at.right - 3) && e.scrollWidth <= e.clientWidth + 1) }"""); check(f"{where}: the button with the price is not cut off", not cut, button.inner_text())

def rents(g, where, group, name):
    """A new rental in `group`: nothing chosen for the person, a card by the keyboard, its price, two of them, another card."""
    pick = group.get_by_label("New rental"); pick.wait_for(); g.page.wait_for_function("(n) => document.querySelector('select[aria-label=\"New rental\"]').options.length > n", arg=len(SKUS) - 1)
    options = listed(pick); check(f"{where}: the list is the cards for rent and no pick of the Hub's", len(options) == len(SKUS) + 1 and options[0] == "Choose a card to rent" and all(o.startswith("A new ") and "/h" in o for o in options[1:]), options)
    check(f"{where}: no card is chosen for the person, and there is nothing to press yet", pick.evaluate("(e) => e.value") == "" and group.locator("button.primary").count() == 0); g.shot(f"{name}-list")
    had = len(quotes()); g.choose(pick, f"A new {CARD} "); button = group.locator("button.primary"); expect(button).to_have_text(f"Render on a new 1× {CARD.upper()} at {money(CARD, 1)}"); expect(button).to_be_enabled(); g.shot(f"{name}-one"); whole(g, where, button)
    check(f"{where}: the Hub was asked the price of that card alone", set(quotes()[had:]) == {(CARD, 1)} or set(quotes()[had:]) == {(CARD, None)}, quotes()[had:])
    count = group.get_by_label(f"GPUs for {CARD}"); had = len(quotes()); g.choose(count, f"{MORE}×"); expect(button).to_have_text(f"Render on a new {MORE}× {CARD.upper()} at {money(CARD, MORE)}"); g.shot(f"{name}-two")
    check(f"{where}: and the price of {MORE} of them", quotes()[had:][-1:] == [(CARD, MORE)], quotes()[had:])

def focused(g, p):
    where = "a box waiting for a machine"; g.renders_here(False); g.focus("shot_1"); f = g.page.locator("section.focus-viewport"); g.shot("the-box"); g.click(f.get_by_role("button", name="Render", exact=True).first)
    g.page.locator("li.sku").first.wait_for(); g.shot("asks-for-a-machine"); check(f"{where}: Render shows the machines and every card for rent with its price", g.page.locator("li.sku").count() == len(SKUS), g.page.locator("li.sku").count()); g.back(); g.focus("shot_1")
    f.get_by_text("Waits for a machine").wait_for(); g.shot("waits"); opener = f.get_by_role("button", name="Render on a new rental"); g.click(opener); notice = f.get_by_role("group", name="Render on a new rental"); notice.wait_for()
    rents(g, where, notice, "waits"); said = g.page.locator("body").inner_text(); check(f"{where}: the page names no pick of the Hub's", not HUBS.search(said), said[-1500:])
    g.page.keyboard.press("Escape"); expect(notice).to_have_count(0); g.shot("backed-out"); check(f"{where}: backed out with Escape, nothing is ordered", not ordered(), ordered())
    g.click(opener); notice.wait_for(); check(f"{where}: opened again, no card is chosen", notice.get_by_label("New rental").evaluate("(e) => e.value") == ""); g.click(notice.get_by_role("button", name="Close")); expect(notice).to_have_count(0)
    g.click(opener); notice.wait_for(); pick = notice.get_by_label("New rental"); g.choose(pick, "A new 8× rtx-4070 "); expect(notice.locator("button.primary")).to_have_text(f"Render on a new 8× RTX-4070 at {money('rtx-4070', 8)}"); g.shot("sold-by-eight"); check(f"{where}: a card sold only by eight is priced as eight", quotes()[-1] == ("rtx-4070", 8), quotes()[-1])
    g.page.keyboard.press("Escape"); expect(notice).to_have_count(0); check(f"{where}: nothing is ordered", not ordered(), ordered()); g.clean(where)

def formed(g, p):
    where = "the run form"; g.renders_here(True); g.page.goto(f"{g.url}/new"); field = g.page.get_by_label("Package or function"); field.click(); g.page.keyboard.type("qwen-image-2/image"); g.page.keyboard.press("Enter")
    pick = g.page.get_by_label("Machine", exact=True); pick.wait_for(); g.page.wait_for_function("() => document.querySelector('select[aria-label=\"Machine\"]').options.length > 5"); options = listed(pick)
    news = [o for o in options if o.startswith("A new ")]; check(f"{where}: its machines are Cozy's pick of those held, this computer, and the cards for rent", options[0] == "Cozy picks" and len(news) == len(SKUS) and not any(HUBS.search(o) for o in options), options); g.shot("form")
    had = len(quotes()); g.choose(pick, f"A new {CARD} "); price = g.page.get_by_role("button", name="Get the price"); g.shot("form-card"); check(f"{where}: a card chosen asks for its price first", price.count() == 1 and len(quotes()) == had, quotes()[had:])
    g.click(price); run = g.page.locator(".onmachine button.primary"); expect(run).to_have_text(f"Run on a new 1× {CARD.upper()} at {money(CARD, 1)}"); g.shot("form-price"); whole(g, where, run)
    g.choose(g.page.get_by_label(f"GPUs for {CARD}"), f"{MORE}×"); expect(price).to_be_visible(); check(f"{where}: another count takes the price away", run.count() == 0); g.click(price); expect(run).to_have_text(f"Run on a new {MORE}× {CARD.upper()} at {money(CARD, MORE)}"); g.shot("form-two")
    g.choose(pick, "Cozy picks"); expect(run).to_have_text("Run"); g.shot("form-backed-out")
    g.click(g.page.get_by_text("Models and precision")); g.page.get_by_label("Precision").wait_for(); n = g.page.get_by_label("GPUs", exact=True).count(); g.choose(pick, f"A new {CARD} "); held = g.page.get_by_label(f"GPUs for {CARD}").evaluate("(e) => e.selectedOptions[0].textContent").rstrip("×"); g.click(price); run.wait_for(); g.shot("form-one-count"); check(f"{where}: the count beside the card is the only one, and it is what is priced", n == 0 and run.inner_text() == f"Run on a new {held}× {CARD.upper()} at {money(CARD, int(held))}", (n, held, run.inner_text())); g.choose(pick, "Cozy picks")
    check(f"{where}: backed out, nothing is ordered", not ordered(), ordered()); g.clean(where)

def listed_machines(g, p):
    where = "Machines, a new one"; g.page.goto(g.url); g.ready(); g.click(g.page.get_by_role("link", name="Rent machine")); g.page.locator("li.sku").first.wait_for(); n = g.page.locator("li.sku").count(); g.shot("machines-new"); check(f"{where}: every card for rent is there with its price, and none is chosen", n == len(SKUS) and g.page.locator("li.sku.chosen").count() == 0, n); g.clean(where)

def chatted(g, p):
    where = "a chat that asks to render"; g.page.goto(g.url); g.ready(); g.focus("chat"); chat = g.page.locator("section.focus-viewport .chat"); box = chat.get_by_role("textbox", name="Message"); g.click(box); g.page.keyboard.type("Render shot_1", delay=5); g.page.keyboard.press("Enter")
    asks = chat.get_by_role("group", name="It asks you"); asks.wait_for(timeout=90000); g.shot("chat-asks-here"); g.renders_here(False); g.focus("chat"); asks.wait_for(); g.shot("chat-asks"); check(f"{where}: it says no machine is up", "No machine is up. You can rent one for it." in asks.inner_text(), asks.inner_text())
    rents(g, where, asks, "chat"); check(f"{where}: nothing is ordered", not ordered(), ordered()); check(f"{where}: nothing of it went into the message", box.inner_text().strip() == "", box.inner_text())
    g.click(asks.get_by_role("button", name="Don't")); asks.wait_for(state="detached"); g.shot("chat-refused"); check(f"{where}: refused, nothing is ordered", not ordered(), ordered()); g.clean(where)

def installed(g):
    ask = {"package": "journeys/asks", "version": "0.1.0", "path": str(d / "module.wasm"), "interface_path": str(d / "interface.json")}
    o = g.page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check("the asking package installs", o[0] < 300, o)

def applied(p, text, home):
    o = subprocess.run([home.binary, "apply", "-f", "-"], cwd=p.dir, env=home.env(), input=text, text=True, capture_output=True); check(f"{p.dir.name}: its boxes", o.returncode == 0, o)
SHOT = 'shot_1:\n  kind: image\n  qwen-image-2/image:\n    prompt: "A paper boat on a rainy street"\n'

p = Project(h, "rents", plain=True)
def typed(home, *args, words):
    """The command in a terminal of its own, `words` typed once it asks."""
    import pty, select
    ours, theirs = pty.openpty(); run = subprocess.Popen([home.binary, *args], stdin=theirs, stdout=theirs, stderr=theirs, env=home.env(), close_fds=True, start_new_session=True); os.close(theirs); said, sent, until = b"", False, time.time() + 60
    while time.time() < until:
        if select.select([ours], [], [], 0.2)[0]:
            try: said += os.read(ours, 4096)
            except OSError: break
        elif run.poll() is not None: break
        if not sent and b"code" in said.lower() and not select.select([ours], [], [], 0.5)[0]: os.write(ours, words.encode() + b"\n"); sent = True
    run.kill() if run.poll() is None else None; return run.wait(), said.decode(errors="replace")
code, said = typed(h, "login", "scratch@example.test", words="123456"); check("the made-up account signs in to the stand-in Hub, in a terminal", code == 0, said)
with sync_playwright() as pw:
    g = Page(pw, h, "signed-in"); applied(p, SHOT, h); g.open(p); installed(g); g.bad.clear()
    applied(p, 'chat:\n  kind: text\n  journeys/asks/chat:\n    prompt: ""\n    tools: {functions: [render]}\n', h); g.page.reload(); g.ready()
    for step in (focused, formed, listed_machines, chatted):
        try: step(g, p)
        except Exception as e: g.shot("broke"); [say("   ", *f) for f in g.page.evaluate("() => window.focuses.slice(-60)")]; check(f"{step.__name__}: got to the end", False, f"{type(e).__name__}: {e}\n{g.page.url}\n{g.page.inner_text('body')[:2500]}\n{g.bad}"); g.bad.clear()
    g.b.close()
    out = Home("home-out", os.environ["COZY_MINE"]); (out.dir / ".cozy").mkdir(exist_ok=True); (out.dir / ".cozy/config.toml").write_text(f'hub_url = "{HUB}"\n'); out.start(); q = Project(out, "signed-out", plain=True); applied(q, SHOT, out); g = Page(pw, out, "signed-out")
    try:
        g.open(q); g.renders_here(False); g.focus("shot_1"); f = g.page.locator("section.focus-viewport"); g.click(f.get_by_role("button", name="Render", exact=True).first); g.page.get_by_text("Sign in to rent a GPU").wait_for(); g.shot("asks-for-a-machine"); g.back(); g.focus("shot_1"); f.get_by_text("Waits for a machine").wait_for(); g.click(f.get_by_role("button", name="Render on a new rental")); notice = f.get_by_role("group", name="Render on a new rental"); pick = notice.get_by_label("New rental"); pick.wait_for(); g.page.wait_for_timeout(1500)
        g.choose(pick, f"A new {CARD} "); notice.get_by_role("button", name="No price").wait_for(); g.shot("asks-to-sign-in"); say("  signed out, a card chosen says:", notice.inner_text().replace("\n", " | ")[-600:]); say("  the page's errors:", g.bad); check("signed out: a card has no price, its button can't be pressed, and it says to sign in", notice.locator("button.primary").is_disabled() and re.search("sign(ed)? in", notice.inner_text(), re.I), notice.inner_text())
    except Exception as e: g.shot("broke"); check("signed out: got to the end", False, f"{type(e).__name__}: {e}\n{g.page.inner_text('body')[:2000]}\n{g.bad}")
    try:
        g.renders_here(True); g.focus("shot_1"); f = g.page.locator("section.focus-viewport"); g.click(f.get_by_role("button", name="Render", exact=True).first); f.get_by_text("Waiting for a machine").wait_for(); g.shot("no-gpu-here"); say("  a computer without a GPU says:", f.inner_text().replace("\n", " | ")[:300])
    except Exception as e: g.shot("broke"); check("without a GPU here: got to the end", False, f"{type(e).__name__}: {e}\n{g.page.inner_text('body')[:2000]}")
    g.b.close()

for args in (("render", "shot_1", "--on", "new"), ("run", "qwen-image-2/image", "prompt=a cat", "--on", "new"), ("render", "shot_1", "--on", "new", "--json")):
    o = p.cozy(*args); words = o.out + o.err; say(o); check(f"cozy {' '.join(args)}: refused, naming the form and where the cards are", o.code != 0 and "--on new:<card>" in words and "cozy machine rent" in words, o)
say("the Hub was asked:", sorted({(m, path.rsplit("/", 1)[0] if path.count("/") > 3 else path) for m, path, _ in ASKED})); say("quotes:", quotes()); say("not there for this account:", sorted(set(UNKNOWN))); check("nothing was ordered, and nobody asked the Hub for a card", not ordered(), ordered())
had = len(ASKED)
for args in (("render", "shot_1", "--gpus", "2"), ("render", "shot_1", "--on", f"new:{CARD}", "--gpus", "2", "--json"), ("render", "shot_1", "--on", f"new:{CARD}", "--gpus", "2", "--json", "--yes"), ("run", "qwen-image-2/image", "prompt=a cat", "--on", f"new:{CARD}", "--gpus", "2", "--json", "--yes", "--detach")):
    say(p.cozy(*args))
until = time.time() + 30
while time.time() < until and len([a for a in ASKED[had:] if (a[0], a[1]) == ("POST", "/v1/rentals")]) < 2: time.sleep(1)
orders = [a for m, path, a in ASKED[had:] if (m, path) == ("POST", "/v1/rentals")]; say("orders the stand-in Hub refused:", orders)
check("a card named in the terminal is ordered as that card and count, with no other in reserve", orders and all((a["sku"], a.get("accelerator_count")) == (CARD, 2) and "fallbacks" not in a for a in orders), orders)
finish()
