"""cl-1762: Cozy's models keep to a budget on a person's own computer: told once, then within it, asked below 100 GB, raised where it isn't enough."""
import signal
from floor_page import *
s = Page(300, boat=FLUX, pier=QWEN); p, h = s.page, s.h
def gone(): return sum(f.stat().st_blocks for f in (s.vol.at / "store").rglob("*") if f.is_file()) * 512 / 1e9
def notice(name, label, secs=180):
    try: p.get_by_role("group", name=label).first.wait_for(timeout=secs * 1000)
    except Exception: s.shot(f"no-notice-{name}"); check(f"{name}: the notice comes", False, p.inner_text("body")[:900].replace("\n", " ")); return ""
    words = " | ".join(w for w in p.get_by_role("group", name=label).first.inner_text().split("\n") if w.strip()); say(name, "::", words); s.shot(name); return words
def until(what, is_so, secs=600):
    t = time.time()
    while time.time() - t < secs:
        if is_so(): return True
        time.sleep(1)
    check(what, False, f"not within {secs} s"); return False
budget = lambda: h.cozy("config", "get", "machine.models_budget").out.strip()
# A terminal with nobody to ask.
o = s.p.cozy("run", "flux.3-klein/image", "prompt=a wooden boat", "--no-enhance"); words = said(o); say("cozy run ::", words)
check("cozy run stops and names the command", o.code != 0 and "cozy config set machine.models_budget 100GB" in words, words); check("nothing came for it", gone() < 0.2, f"{gone():.2f} GB")
s.box("boat"); s.render(); words = notice("budget-1-told", "Before it downloads")
check("the figure is 100 and what's free is said", "always stays free" in words and p.get_by_label("GB for Cozy's models").first.input_value() == "100", words); check("nothing came before the word", gone() < 0.2, f"{gone():.2f} GB")
field = p.get_by_label("GB for Cozy's models").first; field.fill("60"); notice("budget-2-less", "Before it downloads", 10); field.fill("9999"); notice("budget-3-more-than-the-disk", "Before it downloads", 10)
check("more than the disk has can't be agreed to", p.get_by_role("button", name="OK, render").is_disabled()); field.fill("60")
p.get_by_role("button", name="OK, render").click(); until("it downloads once agreed", lambda: gone() > 0.5); s.shot("budget-4-goes"); say("budget now", budget()); check("the budget is kept", "60000000000" in budget(), budget())
def over(name, n, secs=900):
    """The n-th run of `name` is over: its models are here, and it ends for want of a card."""
    return until(f"{name}'s models are here", lambda: len(ran(s.runs())) >= n, secs)
over("boat", 1); had = held(h); say("here", {k: round(v["total_bytes"] / 1e9, 1) for k, v in had.items()}, f"{gone():.1f} GB")
say(said(h.cozy("config", "set", "machine.models_budget", "40GB"))); time.sleep(5)
def disk(why):
    st = (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}); say(why, {k: round(v / 1e9, 1) for k, v in st.items() if k.startswith("disk_") and isinstance(v, (int, float)) and v})
def leases(): return [(json.loads(f.read_text()).get("worker_id"), len(json.loads(f.read_text()).get("digests", []))) for f in (s.vol.at / "store").rglob("leases/*") if f.is_file() and f.suffix in ("", ".json")]
def lines(*of):
    for f in (h.dir / ".cozy").rglob("*.log*"):
        for line in f.read_text(errors="replace").splitlines():
            if any(w in line for w in of): print("   LOG", line[:330])
def anew():
    """No worker holds a model any more: a render that failed for want of a card left its one held (on a computer with a card it's let go of)."""
    h.kill(signal.SIGTERM); h.start(); s.p.cozy("machine", "use", "local"); p.goto(s.p.cozy("open", "--json").json()["url"]); p.locator(".canvas-root").wait_for(timeout=60000); s.base = p.url.split("?")[0].rstrip("/"); time.sleep(8)
anew(); disk("before pier"); say("leases", leases()); s.box("pier"); s.render(); words = notice("budget-5-small-asks", "Before it downloads"); check("below 100 GB it asks for each", "Download " in words and " and render" in words and "of the 40 GB" in words, words)
asked = float(re.search(r"Download ([\d.]+) GB and render", words).group(1)) if "Download" in words else 0; full = 0; t0 = time.time()
while time.time() - t0 < 90:
    b = p.get_by_role("button", name=re.compile("^Download .* and render"))
    if b.count():
        try: b.first.click(timeout=3000); say(f"agreed after {time.time() - t0:.0f} s"); break
        except Exception as e: say("not yet:", str(e)[:80])
    elif s.says() and not full: full = time.time(); say("no room:", s.says()); disk("then"); say("leases", leases()); s.shot("budget-5-no-room")
    time.sleep(1)
check("it can be agreed to, with no word of missing room", not full, s.says()); disk("after"); lines("a download may take", "room check", "list item", "so Cozy removed")
over("pier", 2); now = held(h); say("here", {k: round(v["total_bytes"] / 1e9, 1) for k, v in now.items()}, f"{gone():.1f} GB, asked for {asked}")
check("what was unused longest went by itself", bool(set(had) - set(now)), sorted(now)); check("the models are within the budget", gone() < 40.5, f"{gone():.1f} GB"); s.shot("budget-6-room-made")
try: p.mouse.click(27, 870); p.wait_for_timeout(700); s.shot("budget-6-bell")
except Exception as e: say("bell:", str(e)[:150])
rows = [(a.get("kind"), a.get("display_label") or a.get("subject"), a.get("detail") or a.get("message")) for a in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("finished") or []]; say("finished rows", rows[:8]); p.keyboard.press("Escape")
p.keyboard.press("Escape"); anew(); say(said(h.cozy("config", "set", "machine.models_budget", "10GB"))); time.sleep(5); disk("before boat")
s.box("boat"); s.render(); words = notice("budget-7-not-enough", "Waiting for disk space"); check("it says how much more it needs", "more than the 10 GB that Cozy's models may use here" in words and "OK, render" in words, words)
p.goto(f"{s.base}"); p.wait_for_timeout(2000)
try: p.locator(".main-menu-trigger").first.click(timeout=5000); p.get_by_role("menuitem", name="Settings", exact=True).first.click(timeout=5000); p.get_by_text("Models on this computer").first.scroll_into_view_if_needed(timeout=8000); p.mouse.move(1150, 700); p.mouse.wheel(0, 2000); s.shot("budget-8-settings")
except Exception as e: say("settings:", str(e)[:200]); s.shot("no-settings")
say("machine show ::", said(h.cozy("machine", "show", "local"))[-600:])
p.goto(f"{s.base}/nodes/boat"); notice("budget-9-again", "Waiting for disk space", 60); p.get_by_label("GB for Cozy's models").first.fill("200"); p.get_by_role("button", name="OK, render").first.click()
over("boat", 3); check("with more it goes", len(ran(s.runs())) >= 3, s.runs()); say("budget", budget(), f"{gone():.1f} GB"); s.shot("budget-10-raised")
# At 100 GB or more nothing asks: the same box again.
s.p.cozy("render", "pier"); s.box("pier"); check("no question any more", not p.get_by_role("group", name="Before it downloads").count()); s.shot("budget-11-no-question")
s.end()
