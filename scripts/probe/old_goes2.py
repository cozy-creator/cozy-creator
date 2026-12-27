"""cl-1762, task 4: old models make room by themselves. What goes, what stays, and what does a person see of it?"""
from floor_page import *
s = Page(300, boat=QWEN, gull=FLUX); store = s.vol.at / "store"
for m, more in (("black-forest-labs/flux-3-klein", ["--lane", "nvfp4"]), ("cyberdelia/cyberrealistic-xl", []), ("madebyollin/texture-fix-vae", [])): o = s.h.cozy("model", "install", m, "--on", "local", "--json", *more); check(f"{m} is here", o.code == 0, o)
def age(days):
    at = time.time() - days * 86400
    for f in (store / "uses").iterdir(): f.is_file() and not f.name.startswith(".") and os.utime(f, (at, at))
age(20); say("held:", {k: round(v["total_bytes"] / 1e9, 1) for k, v in held(s.h).items()}); names = lambda: sorted(held(s.h))
s.vol.leave(62.5); s.box("boat"); s.render(); t = time.time(); seen = set()
while time.time() - t < 420 and not ran(s.runs()):
    now = s.says(); now and now not in seen and (seen.add(now), say(f"{time.time() - t:.0f} s:", now), s.shot(f"old-notice-{len(seen)}"))
    for n in s.page.locator(".note-stack").all_inner_texts():
        if "removed" in n and n not in seen: seen.add(n); say(f"{time.time() - t:.0f} s, the bell:", n.replace("\n", " | ")); s.shot("old-bell")
    s.page.wait_for_timeout(300)
say("after:", names(), s.runs(), f"{s.vol.free():.1f} GB free"); check("it ran, and old models went for it", bool(ran(s.runs())) and "cyberdelia/cyberrealistic-xl" not in names(), names()); check("the one it reads itself stayed", any("texture-fix-vae" in n for n in names()), names()); check("the bell says it", sum(x.count(" removed, ") for x in seen) == 2, seen); check("50 GB stay free", s.vol.free() >= 50, s.vol.free())
p = s.page
p.locator(".notes-bell").click(); p.wait_for_timeout(700); s.shot("old-history"); say("the bell's list:", [x.replace("\n", " | ") for x in p.locator(".note-history, .notes-history, [role=dialog]").all_inner_texts()][:3]); p.keyboard.press("Escape"); p.wait_for_timeout(400)
p.locator(".tab, [data-machine]", has_text="local").first.click(); p.wait_for_timeout(600); p.get_by_role("link", name="Details").or_(p.get_by_role("button", name="Details")).first.click(); p.wait_for_timeout(1500)
rows = p.locator('ul[aria-label="Done"] li'); say("rows:", [x.replace("\n", " | ") for x in rows.all_inner_texts()]); check("both that went have a row in the queue", rows.count() == 2, rows.count())
rows.first.scroll_into_view_if_needed(); p.wait_for_timeout(300); s.shot("old-row"); s.vol.leave(120); p.wait_for_timeout(2500)
again = rows.filter(has_text="FLUX.3 Klein").get_by_role("button", name="Download again"); again.click(); t = time.time(); going = None
while time.time() - t < 60 and not going: going = next((o for o in ((s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status") or {}).get("activity") or [] if "klein" in o["subject"]), None); time.sleep(.5)
check("Download again brings back what went, and no more", bool(going) and abs((going["bytes_total"] + going.get("bytes_here", 0)) / 1e9 - 7.6) < .3, going); p.wait_for_timeout(1500); s.shot("old-again"); coming = [x.replace("\n", " | ") for x in p.locator("li", has_text="FLUX.3 Klein").all_inner_texts()]; say("its rows while it comes:", coming); check("it has one row while it comes, with its own name", len(coming) == 1 and "black-forest-labs" not in coming[0], coming); check("its row is gone while it comes", rows.count() == 1, rows.all_inner_texts())
st = (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}); say("finished:", st.get("finished")); say("the render says:", [r.get("warnings") for r in s.p.runs() or []]); s.end()
