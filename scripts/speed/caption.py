# cl-1742: the palette and the models of a box, with a project that holds a caption box, against the real Calcifer. A tool of a person's own that
# makes text is put into the answer of /v1/tools: OWN=0, 1 or 2 of them. BASE=1: the page and Calcifer of before.
from lib import *
import hashlib, sqlite3
h = Home(); base = bool(os.environ.get("BASE")); FAILS = []; proj = h.project("captions", plain=True)
def check(what, ok, *more):
    print("CHECK", "ok  " if ok else "FAIL", what, *[str(m)[:1200] for m in more], flush=True)
    if not ok: FAILS.append(what)
d = W/"media"; d.mkdir(exist_ok=True); picture(d/"pic.png", 1024, 768, 7); SAID = "A lighthouse on a cliff at dusk, waves below it."
print("opened", h.cozy("open", "--port", "18818", "--json").returncode)
o = h.cozy("apply", "-f", "-", cwd=proj, stdin=json.dumps({"pic": {"kind": "image", "takes": [{"file": str(d/"pic.png")}]}, "seen": {"kind": "text", "qwen3/caption": {"prompt": "<pic>"}}, "fresh": {"kind": "text", "qwen3/caption": {"prompt": "<pic>"}},
    "uses": {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": "<seen> as an oil painting"}}, "talk": {"kind": "text", "qwen4/write": {"prompt": "hello"}}})); say("made", o.returncode, o.stdout[-300:])
# No model runs here, so its caption is put in the project's record while Calcifer is down.
alive = lambda: subprocess.run(["pgrep", "-f", COZY], capture_output=True, text=True).stdout.split(); subprocess.run(["pkill", "-TERM", "-f", COZY]); end = time.time() + 30
while alive() and time.time() < end: time.sleep(.3)
db = sqlite3.connect(proj/"project.db"); ids = dict(db.execute("SELECT name, id FROM boxes")); sha = hashlib.sha256(SAID.encode()).hexdigest(); (proj/"files").mkdir(exist_ok=True); (proj/"files"/f"{sha}.txt").write_text(SAID)
db.execute("INSERT OR REPLACE INTO lock_files (sha256, record) VALUES (?, ?)", (f"sha256:{sha}", json.dumps(dict(ext=".txt")))); db.execute("INSERT OR REPLACE INTO lock_assets (key, record) VALUES (?, ?)", ("seen", json.dumps(dict(id=ids["seen"], name="seen", kind="text", numbered=1))))
db.execute("INSERT OR REPLACE INTO versions (key, number, discarded, record) VALUES (?, 1, 0, ?)", ("seen", json.dumps(dict(id="project-" + "a1" * 16, number=1, inputs="", files=dict(text=f"sha256:{sha}"), tool="qwen3/caption", fields=dict(prompt="<pic>"))))); db.commit(); db.close(); print("opened again", h.cozy("open", "--port", "18818", "--json").returncode)
OWN = r"""() => { const send = window.fetch; window.fetch = async (what, how) => { const answer = await send(what, how); if (!window.__own || !answer.ok || !/\/v1\/tools(\?|$)/.test(String(what.url ?? what))) return answer
  const said = await answer.clone().json(), like = said.tools.find((tool) => tool.id === 'qwen3/caption')
  for (const name of ['Haiku', 'Rhyme'].slice(0, window.__own)) said.tools.push({ ...like, id: `mine/${name.toLowerCase()}`, package: 'mine', function: name.toLowerCase(), label: name, package_title: 'My VLM', local: true, category: window.__cat, hidden_in_palette: false })
  return new Response(JSON.stringify(said), { status: 200, headers: { 'content-type': 'application/json' } }) } }"""
with sync_playwright() as pw:
    g = Page(pw, h); g.p.add_init_script(f"({OWN})(); window.__own = Number(sessionStorage.own ?? 0); window.__cat = {json.dumps('llm' if base else 'text_tool')}")
    def esc():
        for _ in range(6):
            if not g.js("() => !!document.querySelector('.focus-viewport')"): break
            g.p.keyboard.press("Escape"); g.wait(900)
    def dbl(name): at = g.at(name); g.p.mouse.dblclick(at["x"], at["y"]); g.wait(2500)
    def palette():
        """Every row of the palette, each group opened with the mouse."""
        rows = {}
        for one in g.p.locator("[data-palette=tools] > ul > li").all():
            key = one.get_attribute("data-entry"); head = one.locator("button.tool-category"); name = one.inner_text().split("\n")[0]
            if head.count() and head.is_enabled(): head.click(); g.wait(500); rows[f"{key}: {name}"] = [r.inner_text() for r in one.locator("[data-implementation]").all()]
            else: rows[f"{key}: {name}"] = []
        return rows
    def models(name):
        dbl(name); chip = g.p.locator(".focus-viewport .tool-switcher-trigger").first
        if not chip.count():
            g.shot(f"no-list-{name}"); line = g.js("() => document.querySelector('.focus-viewport .tool-line, .focus-viewport .image-tool')?.innerText ?? document.querySelector('.focus-viewport')?.innerText ?? 'no Focus'"); print("no list of models on", name, "but", line.replace("\n", " | ")[:300]); return line, []
        said = chip.inner_text(); chip.click(); g.wait(600); all = [o.inner_text() for o in g.p.locator(".tool-switcher-option").all()]; g.shot(f"models-of-{name}"); g.p.keyboard.press("Escape"); g.wait(500); return said, all
    g.open(proj); g.wait(2500); g.p.keyboard.press("f"); g.wait(1500); g.shot("canvas")
    tools = g.js("async () => (await (await fetch('/v1/tools')).json()).tools.filter((t) => t.makes === 'text').map((t) => [t.id, t.category, !!t.hidden_in_palette])"); print("Calcifer's tools that make text", tools)
    check("Calcifer still has caption, and says that it isn't offered", base or ["qwen3/caption", "text_tool", True] in tools)
    rows = palette(); print("PALETTE", json.dumps(rows)); g.shot("palette"); words = json.dumps(rows).lower(); check("no LLM entry, no caption", "llm" not in words and "caption" not in words and "text tools" not in words)
    said, all = models("talk"); print("the chat's model", said, all); check("a chat box isn't offered caption, but the other chats", "caption" not in " ".join(all).lower() and len(all) > 1); esc()
    said, all = models("fresh"); print("the caption box's model", said, all); check("a caption box says what it is, and can change to a chat", "caption" in said.lower() and any("Qwen4" in one for one in all)); check("not back to a caption", base or "caption" not in " ".join(all).lower()); esc()
    dbl("seen")
    print("the caption box says:", g.js("() => document.querySelector('.focus-viewport').innerText").replace("\n", " | ")[:700]); check("and shows its words", "A lighthouse on a cliff at dusk" in g.js("() => document.querySelector('.focus-viewport').innerText")); esc()
    for name in ("seen", "fresh"):
        dbl(name); n = len(g.reqs); new = g.p.locator(".focus-viewport").get_by_role("button", name="New Take").first
        if name == "seen" and new.count(): new.click(); g.wait(1500); g.shot("new-take-of-seen")
        b = g.p.locator(".focus-viewport").get_by_role("button", name="Render").first; print(name, "Render there", b.count(), "enabled", b.count() and b.is_enabled())
        if b.count() and b.is_enabled(): b.click()
        g.wait(6000); asked = [(r["m"], r["u"].split("?")[0][-40:], r["body"][:200], r.get("status")) for r in g.reqs[n:] if r["m"] == "POST" and r["u"].split("?")[0].endswith("/runs")]; print("RENDER", name, asked); print("  page:", g.js("() => document.body.innerText").replace("\n", " | ")[-700:]); g.shot(f"render-{name}"); check(f"Render on {name} asks Calcifer for it", bool(asked) and name in asked[0][2]); esc()
    dbl("uses"); print("the box that reads it:", g.js("() => document.querySelector('.focus-viewport').innerText").replace("\n", " | ")[:500]); check("another box still names it", g.js("() => /seen/.test(document.querySelector('.focus-viewport').innerText)")); g.shot("uses"); esc()
    for own in (1, 2):
        g.js("(n) => { sessionStorage.own = String(n) }", own); g.p.reload(); g.ready(); g.wait(3000); rows = palette(); print("PALETTE with", own, "of one's own", json.dumps(rows)); g.shot(f"palette-own-{own}")
        if own == 1:
            check("one tool of one's own stands there by its name", any("My VLM · Haiku" in k for k in rows)); row = g.p.locator("[data-tool='mine/haiku']").first; before = set(g.js("() => window.__i().names()")); box = row.bounding_box(); at = g.spot(); g.p.mouse.move(box["x"] + 30, box["y"] + 8); g.p.mouse.down(); g.p.mouse.move(at["x"], at["y"], steps=12); g.p.mouse.up(); g.wait(2500); new = set(g.js("() => window.__i().names()")) - before; print("dragged out it makes", new); check("and makes a box", base or bool(new))
        else: check("two stand under Text Tools", any(k.endswith("Text Tools") and v == ["My VLM · Haiku", "My VLM · Rhyme"] for k, v in rows.items()), rows)
    g.close()
for name in ("seen", "fresh", "uses"): o = h.cozy("get", name, "--json", cwd=proj); print(name, o.returncode, o.stdout[:500].replace("\n", " "))
o = h.cozy("run", "qwen3/caption", "--describe"); print("the CLI:", o.returncode, o.stdout[:300].replace("\n", " ")); check("the CLI still has caption", o.returncode == 0)
print("FAILS", len(FAILS), FAILS); sys.exit(0)
