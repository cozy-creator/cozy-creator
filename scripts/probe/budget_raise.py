"""cl-1762: a render that has no room within a small budget, and the budget is raised from its notice: does it go, and what do Calcifer and the machine say meanwhile?"""
from floor_page import *
s = Page(300, boat=FLUX, pier=QWEN); p, h = s.page, s.h
def now(): return (h.cozy("config", "get", "machine.models_budget").out.strip()[-32:], s.says()[:110], s.disk()[0], s.runs()[:1], s.coming())
def watch(secs):
    t, last = time.time(), None
    while time.time() - t < secs:
        at = now()
        if at != last: say(f"  {time.time() - t:4.0f} s:", at); last = at
        if s.runs(): return True
        time.sleep(1)
    return False
say(said(h.cozy("config", "set", "machine.models_budget", "10GB"))); s.box("boat"); s.render()
p.get_by_role("group", name="Waiting for disk space").first.wait_for(timeout=60000); say(s.says()); time.sleep(12); say("at 10 GB:", now()); s.shot("raise-1")
p.get_by_label("GB for Cozy's models").first.fill("200"); p.get_by_role("button", name="OK, render").first.click(); say("raised to 200 in the page")
ok = watch(60); s.shot("raise-2"); check("raised in the page, it goes", ok)
if not ok:
    say(said(h.cozy("config", "set", "machine.models_budget", "210GB"))); ok = watch(40); check("raised by the command, it goes", ok)
if not ok: s.box("pier"); s.render(); say("pier's render"); watch(40)
for f in list((h.dir / ".cozy").rglob("*.log*")) + [f for f in s.p.dir.rglob("*") if "diagnostics" in str(f) and f.is_file()]:
    print("=====", f); print("\n".join(line[:700] for line in f.read_text(errors="replace").splitlines()[-160:]))
s.end()
