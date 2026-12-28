"""cl-1762: Cozy's models keep to a budget on a person's own computer: told once, then within it, asked below 100 GB, raised where it isn't enough."""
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
check("cozy run stops and names the command", o.returncode != 0 and "cozy config set machine.models_budget 100GB" in words, words); check("nothing came for it", gone() < 0.2, f"{gone():.2f} GB")
s.box("boat"); s.render(); words = notice("budget-1-told", "Before it downloads")
check("the figure is 100 and what's free is said", "always stays free" in words and p.get_by_label("GB for Cozy's models").first.input_value() == "100", words); check("nothing came before the word", gone() < 0.2, f"{gone():.2f} GB")
field = p.get_by_label("GB for Cozy's models").first; field.fill("60"); notice("budget-2-less", "Before it downloads", 10); field.fill("9999"); notice("budget-3-more-than-the-disk", "Before it downloads", 10)
check("more than the disk has can't be agreed to", p.get_by_role("button", name="OK, render").is_disabled()); field.fill("60")
p.get_by_role("button", name="OK, render").click(); until("it downloads once agreed", lambda: gone() > 0.5); s.shot("budget-4-goes"); say("budget now", budget()); check("the budget is kept", "60000000000" in budget(), budget())
s.box("pier"); s.render(); words = notice("budget-5-small-asks", "Before it downloads"); check("below 100 GB it asks for each", "Download " in words and " and render" in words and "of the 60 GB" in words, words)
say(h.cozy("config", "set", "machine.models_budget", "10GB")); time.sleep(5); words = notice("budget-6-not-enough", "Waiting for disk space"); check("it says how much more it needs", "more than the 10 GB that Cozy's models may use here" in words and "OK, render" in words, words)
s.p.cozy("open"); p.goto(f"{s.base}"); p.wait_for_timeout(2000)
try: p.get_by_role("button", name=re.compile("menu", re.I)).first.click(timeout=5000); p.wait_for_timeout(500); s.shot("menu"); p.get_by_text("Settings", exact=True).first.click(timeout=5000); p.get_by_text("Models on this computer").first.scroll_into_view_if_needed(timeout=8000); s.shot("budget-7-settings")
except Exception as e: say("settings:", str(e)[:200]); s.shot("no-settings")
say("machine show ::", said(h.cozy("machine", "show", "local"))[:900])
s.box("pier"); notice("budget-8-again", "Waiting for disk space", 60); p.get_by_label("GB for Cozy's models").first.fill("200"); p.get_by_role("button", name="OK, render").first.click()
before = gone(); until("with more it goes", lambda: gone() > before + 0.5 or "200000000000" in budget() and s.coming()); say("coming", s.coming(), budget()); s.shot("budget-9-raised")
s.end()
