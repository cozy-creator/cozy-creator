"""cl-1896: with too little disk nothing is offered to agree to, in the chat and in a terminal, and the chat goes on once there is room."""
from floor_page import *
import traceback
def hook(kind, why, at):
    traceback.print_exception(kind, why, at)
    try: s.shot("broken"); say("shown", p.inner_text("body")[:600].replace("\n", " "))
    except Exception as e: say("no picture", str(e)[:100])
sys.excepthook = hook
s = Page(60, boat=FLUX, film={"kind": "video", "rewriter": "off", "minimax-h3/generate": PROMPT}); p, h = s.page, s.h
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
    check(f"{name}: a yes to another figure is refused and says so", "changed since you agreed" in words, words[-500:].replace("\n", " ")); check(f"{name}: the page sends what it showed", bool(sent) and sent[-1]["bytes"] > 7e9 and bool(sent[-1]["models"]), sent[-1:])
    check(f"{name}: nothing is set or fetched, and it still asks", budget() == had and gone() < was + 0.3 and note().count() == 1, (budget(), gone()))
time.sleep(4); p.goto(f"{s.base}/nodes/film", timeout=120000); p.get_by_role("button", name="Timeline", exact=True).first.click(timeout=60000); p.locator("#tab-chat").click(timeout=60000)
type_in = p.locator(".director-composer [contenteditable]").first; type_in.click(); type_in.type("Make it rain in the second half."); p.locator(".director-send").first.click(); until("the chat says what's lacking", lambda: "room for 10 GB" in p.inner_text(".director-log"), 60); s.shot("disk-1-chat"); say("chat ::", p.inner_text(".director-log").replace("\n", " "))
check("the message can be sent again, and nothing is asked", p.locator(".director-send").first.inner_text().strip() == "Send" and note().count() == 0); check("nothing came", gone() < 0.3, f"{gone():.2f} GB")
o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", "--rewriter", "qwen4"); words = said(o); say("cozy run ::", words)
check("cozy run says it too, and names no budget", o.code != 0 and "room for" in words and "models_budget" not in words, words); check("nothing came for it", gone() < 0.3, f"{gone():.2f} GB")
o = s.p.cozy("render", "boat"); say("cozy render ::", said(o))
s.box("boat"); s.render(); until("a box waits for disk space", lambda: p.get_by_role("group", name="Waiting for disk space").count() == 1, 180); words = p.get_by_role("group", name="Waiting for disk space").first.inner_text().replace("\n", " | "); say("box ::", words); s.shot("disk-2-box")
check("it says what's lacking", "room for 10 GB" in words and "more and it renders here" in words, words); check("it offers a rental and nothing to agree to", "rental" in words and "OK, render" not in words and note().count() == 0, words); check("nothing came for it", gone() < 0.3, f"{gone():.2f} GB")
s.vol.leave(300); until("with room it asks what can be agreed to, by itself", lambda: note().get_by_role("button", name="OK, render").count() == 1, 120); words = asks("disk-3-box-with-room", 10); check("and offers 100 GB", p.get_by_label("GB for Cozy's models").first.input_value() == "100", words); s.end()
