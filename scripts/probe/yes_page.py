"""cl-1896: a yes to a download is one to what was shown, a video's chat asks in the page, and nothing is offered that the disk has no room for."""
from floor_page import *
import traceback
def hook(kind, why, at):
    traceback.print_exception(kind, why, at)
    try: s.shot("broken"); say("shown", p.inner_text("body")[:600].replace("\n", " "))
    except Exception as e: say("no picture", str(e)[:100])
sys.excepthook = hook
s = Page(300, boat=FLUX, film={"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}); p, h = s.page, s.h
def gone(): return sum(f.stat().st_blocks for f in (s.vol.at / "store").rglob("*") if f.is_file()) * 512 / 1e9
budget = lambda: h.cozy("config", "get", "machine.models_budget").out.strip()
note = lambda: p.get_by_role("group", name="Before it downloads")
def asks(name, secs=180):
    try: note().first.wait_for(timeout=secs * 1000)
    except Exception: s.shot(f"no-question-{name}"); check(f"{name}: the question comes", False, p.inner_text("body")[:900].replace("\n", " ")); return ""
    words = " | ".join(w for w in note().first.inner_text().split("\n") if w.strip()); say(name, "::", words); s.shot(name); return words
def until(what, is_so, secs=240):
    t = time.time()
    while time.time() - t < secs:
        if is_so(): return True
        time.sleep(1)
    check(what, False, f"not within {secs} s"); return False
sent = []
def older(route):
    """The person's press as it would be if the question had grown since they read it: their yes is to 6 GB."""
    body = json.loads(route.request.post_data); sent.append(dict(body)); route.continue_(post_data=json.dumps({**body, "bytes": 6_000_000_000}))
def old_yes(name, button):
    """A yes to an older figure is refused, and the question stays."""
    was, had = gone(), budget(); p.route("**/downloads", older); button.click(); p.wait_for_timeout(2500); words = p.inner_text("body"); s.shot(f"{name}-old-figure"); p.unroute("**/downloads", older)
    check(f"{name}: a yes to another figure is refused and says so", "not what you agreed to" in words, words[-500:].replace("\n", " ")); check(f"{name}: the page sends what it showed", bool(sent) and sent[-1]["bytes"] > 7e9 and bool(sent[-1]["models"]), sent[-1:])
    check(f"{name}: nothing is set or fetched, and it still asks", budget() == had and gone() < was + 0.3 and note().count() == 1, (budget(), gone()))
# The chat of a video, with no Qwen4 here and no budget.
link(40) # as a fast line at home: at a runner's full speed its one disk saves nothing meanwhile
p.goto(f"{s.base}/nodes/film", timeout=120000); p.get_by_role("button", name="Timeline", exact=True).first.click(timeout=60000); p.locator("#tab-chat").click(timeout=60000); type_in = p.locator(".director-composer [contenteditable]").first; type_in.click(); type_in.type("Make it rain in the second half."); s.shot("chat-0-typed")
p.locator(".director-send").first.click(); p.locator("#tab-video").click()
until("the Video tab says that a question waits", lambda: p.locator("#tab-chat .tab-badge-asks").count() == 1, 120); s.shot("chat-1-badge"); p.locator("#tab-chat").click(); words = asks("chat-1-asks"); check("the message stands there once", p.get_by_text("Make it rain in the second half.").count() == 1, p.inner_text(".director-log")[:400])
check("the chat asks with its figure", "Qwen4" in words and "always stays free" in words and "OK, go on" in words, words); check("no rental is offered for a message", "rental" not in words, words); check("nothing came before the word", gone() < 0.3, f"{gone():.2f} GB")
p.get_by_label("GB for Cozy's models").first.fill("60"); old_yes("chat-2", p.get_by_role("button", name="OK, go on"))
p.get_by_label("GB for Cozy's models").first.fill("60"); p.get_by_role("button", name="OK, go on").click()
if until("it goes on by itself after the yes", lambda: gone() > 0.8): check("Qwen4 comes, with nothing typed again", any("wen" in str(c[0]) for c in s.coming()), s.coming())
check("the budget is kept", "60000000000" in budget(), budget()); check("it asks no more", note().count() == 0); s.shot("chat-3-goes-on"); say("coming", s.coming())
p.locator(".director-send").first.click(); until("Stop ends it", lambda: "Stop" not in p.locator(".director-send").first.inner_text(), 60); s.shot("chat-4-stopped"); until("the download ends with it", lambda: not s.coming(), 90)
# Asked again, and stopped while it asks.
type_in = p.locator(".director-composer [contenteditable]").first; type_in.click(); type_in.type("And make it dusk."); p.locator(".director-send").first.click(); words = asks("chat-5-small-budget")
check("below 100 GB it asks for this download", "Download " in words and " and go on" in words, words); p.locator(".director-send").first.click(); until("Stop ends the question", lambda: note().count() == 0, 30); s.shot("chat-6-stopped-while-asking")
# A box, the same way.
s.box("boat"); s.render(); words = asks("box-1-asks"); check("a box asks as before", "Download " in words and " and render" in words, words); old_yes("box-2", p.get_by_role("button", name=re.compile("^Download .* and render")))
was = gone(); p.get_by_role("button", name=re.compile("^Download .* and render")).first.click(); until("the box goes on after the right yes", lambda: gone() > was + 0.5); s.shot("box-3-goes"); s.p.cozy("cancel", "--all"); 
for r in s.p.runs() or []: r["status"] in ("queued", "in_progress") and s.p.cozy("run", "cancel", r["name"], "-y")
until("its download ends", lambda: not s.coming(), 120)
# Too little disk: no budget is offered that couldn't be enough.
s.vol.leave(55); time.sleep(6); o = s.p.cozy("run", "qwen-image-2/image", "prompt=a wooden boat", "--no-enhance"); words = said(o); say("cozy run ::", words)
check("cozy run says what's missing, and offers no budget", o.code != 0 and "room for" in words and "free" in words.lower() and "models_budget" not in words, words)
s.end()
