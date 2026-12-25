"""cl-1601 in the page, as a person uses it, on the build with it and the one without: the run form's prompt and seed, run and run again, every package's form,
and a rental signed out. page_rent's Hub and hands."""
import pathlib
source = (pathlib.Path(__file__).parent / "page_rent.py").read_text(); exec(compile(source[:source.index("\nwith sync_playwright() as pw:")].replace('\np = Project(h, "rents", plain=True)', "\n").replace('\ncode, said = typed(', '\nlogin = lambda: typed(').replace('; check("the made-up account signs in to the stand-in Hub, in a terminal", code == 0, said)', ""), "page_rent.py", "exec"))
wat2 = wasmtime.wat2wasm((HERE / "echo.wat").read_text()); t = T / "takes"; t.mkdir(exist_ok=True); (t / "module.wasm").write_bytes(bytes(wat2))
fn = lambda name, prompt: f'''[[functions]]
name = "{name}"
accelerator = false
tool = {{ label = "{name}" }}
[functions.request]
fields = [
  {{ name = "prompt", type = {{ prompt = {prompt} }}, default = {{ text = "" }}, wire = "optional" }},
  {{ name = "seed", type = {{ input = "seed" }}, wire = "omissible" }},
  {{ name = "words", type = "str", default = "as it is", wire = "optional" }},
  {{ name = "more", type = {{ map = {{ key = "str", value = "any" }} }}, default = {{ depth = 2 }}, wire = "optional" }},
]
[functions.result]
fields = [{{ name = "words", type = "str" }}, {{ name = "prompt", type = "any" }}]

'''
(t / "cozy.toml").write_text('[package]\nname = "journeys/takes"\nversion = "0.1.0"\nsummary = "Answers its request"\n\n' + fn("takes", '["image"]') + fn("needs", '{ kinds = ["image"], min = 1 }'))
o = h.cozy("package", "build", t, "--json"); check("the taking package builds", o.code == 0, o); shutil.copy(t / "manifest.json", t / "interface.json"); say((t / "interface.json").read_text()[:2500])
OBJECT = "[object"

def install(g, at, name):
    ask = {"package": name, "version": "0.1.0", "path": str(at / "module.wasm"), "interface_path": str(at / "interface.json")}
    o = g.page.evaluate("async (ask) => { const r = await fetch('/v1/packages/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ask) }); return [r.status, await r.text()] }", ask); check(f"{g.tag}: {name} installs", o[0] < 300, o)

def form(g, p, new, told):
    row = lambda name: g.page.locator(".runform .formrow", has=g.page.locator(".fname", has_text=re.compile(rf"^{name}\*?$"))).locator("textarea, input, select").first
    hints = lambda: g.page.evaluate("() => [...document.querySelectorAll('.runform textarea, .runform input, .runform option')].map((e) => e.placeholder || e.textContent || '').filter(Boolean)")
    def asks(at): g.page.goto(f"{g.url}/new{at}"); g.page.locator(".runform .formrow").first.wait_for()
    def runs():
        g.click(g.page.locator(".onmachine button.primary")); g.page.wait_for_url(re.compile(r"/runs/\d+"), timeout=30000); n = re.search(r"/runs/(\d+)", g.page.url).group(1); g.page.wait_for_timeout(4000); return n
    asks("?target=journeys/takes/takes"); g.shot("form"); said = hints(); say("  hints:", said); told("a function's form names no default as [object Object]", not any(OBJECT in x for x in said), said)
    prompt, seed = row("prompt"), row("seed"); g.click(prompt); g.page.keyboard.type("A paper boat", delay=5); g.click(seed); g.page.keyboard.type("7"); g.shot("form-filled"); bad = g.page.locator(".runform .warn"); told("a prompt is written as words", bad.count() == 0, bad.all_inner_texts())
    if not new: g.click(prompt); g.page.keyboard.press("Control+A"); g.page.keyboard.type('"A paper boat"')
    try: n = runs()
    except Exception as e: g.shot("form-refused"); told("a prompt and a seed typed into the form run", False, g.page.locator(".onmachine").inner_text()); n = None
    if n:
        g.shot("ran"); o = p.cozy("run", "show", n, "--json"); say(o); told("a prompt and a seed typed into the form run", '"A paper boat"' in o.out.replace('\\"', '"') and re.search(r'"seed": ?7\b', o.out), o)
        asks(f"?again={n}"); g.shot("again"); told("Run again brings both back as they were typed", (row("prompt").input_value(), row("seed").input_value()) == ("A paper boat", "7"), (row("prompt").input_value(), row("seed").input_value()))
    # A prompt with a picture, written as text.
    asks("?target=journeys/takes/takes"); g.click(g.page.get_by_role("button", name="YAML")); picture = T / "boat.png"
    picture.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")); g.page.locator("input.picker").first.set_input_files(str(picture)); area = g.page.get_by_label("Input as YAML"); g.page.wait_for_function("() => document.querySelector('[aria-label=\"Input as YAML\"]').value.includes('(file 1)')", timeout=30000)
    g.click(area); g.page.keyboard.press("Control+A"); g.page.keyboard.type(json.dumps({"prompt": {"text": "Like this", "references": [{"key": "boat", "type": "image", "file": "(file 1)"}]}})); g.shot("yaml")
    try:
        n = runs(); say(p.cozy("run", "show", n, "--json").out[:1200]); asks(f"?again={n}"); g.shot("again-with-a-picture"); held = row("prompt").input_value(); told("Run again of a prompt with a picture keeps the picture in the form", "Like this" in held and "references" in held and "boat" in held, held)
    except Exception as e: g.shot("yaml-broke"); told("a prompt with a picture runs", False, f"{e}\n{g.page.locator('body').inner_text()[-1500:]}")
    asks("?target=journeys/takes/needs"); g.shot("needs-a-picture"); said = hints(); told("a prompt that needs a picture says its shape", any('{"text":""}, as JSON' in x for x in said), said)
    g.page.goto(f"{g.url}/new"); g.page.locator("ul.rows.choose .nm").first.wait_for(); names = g.page.locator("ul.rows.choose .nm").all_inner_texts(); seen, wrong, kinds = 0, [], {}
    for name in names:
        g.page.goto(f"{g.url}/new?target={name}"); at = g.page.locator(".runform, ul.rows.choose, .failure").first
        try: at.wait_for(timeout=20000)
        except Exception: say("  no form:", name); continue
        g.page.wait_for_timeout(300); fns = [""] if g.page.locator(".runform").count() else ["/" + x for x in g.page.locator("ul.rows.choose .nm").all_inner_texts()]
        for f in fns:
            if f:
                g.page.goto(f"{g.url}/new?target={name}{f}")
                try: g.page.locator(".runform .formrow").first.wait_for(timeout=15000)
                except Exception: say("  no form:", name + f, g.page.locator("body").inner_text()[-300:].replace("\n", " | ")); continue
            seen += 1; said = hints(); bad = [x for x in said if OBJECT in x]
            if bad: wrong.append((name + f, bad))
            if row("prompt").count(): k = row("prompt").get_attribute("placeholder"); kinds[k] = kinds.get(k, 0) + 1
    say(f"  {len(names)} packages, {seen} forms; what a field named prompt says in them: {kinds}"); told("no form of any package names a default as [object Object]", seen > 10 and not wrong, wrong[:12])
    if names: g.page.goto(f"{g.url}/new?target=qwen-image-2/image"); g.page.locator(".runform .formrow").first.wait_for(); g.shot("built-in")

def signed_out(g, p, home):
    where = "signed out"; g.renders_here(False); g.focus("shot_1"); f = g.page.locator("section.focus-viewport"); g.click(f.get_by_role("button", name="Render", exact=True).first); g.page.get_by_text("Sign in to rent a GPU").wait_for(); g.back(); g.focus("shot_1"); f.get_by_text("Waits for a machine").wait_for()
    opener = f.get_by_role("button", name="Render on a new rental"); notice = f.get_by_role("group", name="Render on a new rental"); g.click(opener); notice.wait_for(); g.page.wait_for_timeout(1000); g.shot("offers-to-sign-in"); link = notice.get_by_role("link", name="Sign in")
    check(f"{where}: a box's new rental offers to sign in, and no list of cards", link.count() == 1 and notice.get_by_label("New rental").count() == 0 and "Sign in to rent a GPU." in notice.inner_text(), notice.inner_text()); g.clean(where)
    g.click(link); g.page.wait_for_url(re.compile("/account")); g.page.wait_for_timeout(800); g.shot("account"); check(f"{where}: the button opens the account's page", "/account" in g.page.url, g.page.url); g.back()
    applied(p, 'chat:\n  kind: text\n  journeys/asks/chat:\n    prompt: ""\n    tools: {functions: [render]}\n', home); g.renders_here(True); g.focus("chat"); chat = f.locator(".chat"); g.click(chat.get_by_role("textbox", name="Message")); g.page.keyboard.type("Render shot_1", delay=5); g.page.keyboard.press("Enter")
    asks = chat.get_by_role("group", name="It asks you"); asks.wait_for(timeout=90000); g.renders_here(False); g.focus("chat"); asks.wait_for(); g.page.wait_for_timeout(800); g.shot("chat"); check(f"{where}: a chat that asks to render offers to sign in", asks.get_by_role("link", name="Sign in").count() == 1 and asks.get_by_label("New rental").count() == 0, asks.inner_text())
    g.click(asks.get_by_role("link", name="Sign in")); g.page.wait_for_url(re.compile("/account")); drawer = g.page.locator(".drawer-body").last; mail = drawer.locator("input").first; mail.wait_for(); g.click(mail); g.page.keyboard.type("scratch@example.test"); g.shot("account-email"); g.page.keyboard.press("Enter")
    word = drawer.locator("input[autocomplete=one-time-code]").first; word.wait_for(timeout=20000); word.focus(); g.page.keyboard.type("123456", delay=20); g.page.wait_for_timeout(1500); g.shot("account-code")
    if drawer.get_by_text("Credit").count() == 0: g.page.keyboard.press("Enter")
    drawer.get_by_text("Credit").first.wait_for(timeout=20000); g.shot("account-signed-in"); g.click(g.page.locator("a.iconb[aria-label=Close]").first); g.focus("chat")
    pick = asks.get_by_label("New rental"); pick.wait_for(timeout=30000); g.shot("chat-signed-in"); check("signed in on the account's page: the chat has the cards for rent, with no reload", asks.get_by_role("link", name="Sign in").count() == 0); rents(g, "signed in", asks, "chat"); check("nothing is ordered", not ordered(), ordered())
    g.back() if g.page.locator("a.iconb[aria-label=Close]").count() else g.page.goto(g.url); g.ready()

def held(g, step, *args):
    try: step(g, *args)
    except Exception as e: g.shot("broke"); check(f"{g.tag}: {step.__name__}: got to the end", False, f"{type(e).__name__}: {e}\n{g.page.url}\n{g.page.inner_text('body')[:2500]}\n{g.bad}")

with sync_playwright() as pw:
    for tag, binary in (("with", os.environ["COZY_MINE"]), ("without", os.environ["COZY_RC"])):
        new = tag == "with"; home = Home(f"home-{tag}", binary); (home.dir / ".cozy").mkdir(exist_ok=True); (home.dir / ".cozy/config.toml").write_text(f'hub_url = "{HUB}"\n'); say(tag, home.cozy("--version").out.strip()); home.start(); p = Project(home, tag, plain=True); applied(p, SHOT, home)
        g = Page(pw, home, tag); g.open(p); install(g, t, "journeys/takes"); install(g, d, "journeys/asks"); g.bad.clear()
        if new: held(g, signed_out, p, home)
        told = (lambda what, ok, detail="": check(f"{tag}: {what}", ok, detail)) if new else (lambda what, ok, detail="": say("  without it:", "yes" if ok else "NO ", what, "" if ok else str(detail)[:700]))
        held(g, form, p, new, told); bad = list(g.bad); say(f"  {tag}: the page's errors:", bad[:12])
        if new: check("the forms: no error in the console, no broken page, no 4xx or 5xx answer", not bad, "\n".join(bad[:12]))
        g.b.close()
finish()
