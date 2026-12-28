"""cl-1762 in the page, on a person's own computer (a real disk of 500 GB, 300 free): a box is open, its prompt is typed, and for two minutes nothing large may download. Render is pressed: now its models come. MINE is the change; ahead_page_rc does the same with the RC, where they come before."""
import sys
from floor_page import *
def go(name, ahead):
    s = Page(300, boat=FLUX, pier=QWEN); had = s.vol.free(); s.box("boat"); most, words, t, typed = [], set(), time.time(), False
    while time.time() - t < (120 if not ahead else 90):
        now = s.coming(); most += [one for one in now if one[2] > 0.1]; text = s.page.inner_text("body"); words |= {line.strip() for line in text.split("\n") if any(w in line for w in ("Preload", "Download", "download", "fetching", "planning", "its render"))}
        if time.time() - t > 30 and not typed: field = s.page.get_by_role("textbox").first; field.click(); s.page.keyboard.press("End"); s.page.keyboard.type(", gulls above", delay=60); typed = True; say("typed")
        if time.time() - t > 70 and "/pier" not in s.page.url and not ahead: s.shot(f"{name}-boat-open"); s.box("pier")
        s.page.wait_for_timeout(700)
    say("seen coming:", sorted({one[0] for one in most}), "| words:", sorted(words)[:12], f"| {had - s.vol.free():.2f} GB written"); s.shot(f"{name}-after")
    listed = [(r.get("id", "")[:28], r.get("state"), r.get("waiting"), (r.get("readiness") or {}).get("stage"), (r.get("reason") or {}).get("code")) for r in (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("ahead") or []]; say("ahead:", listed)
    if ahead: check("on the RC they come before Render (else this shows nothing)", bool(most) or had - s.vol.free() > 0.5, most); return s.end()
    check("its guesses were made, and wait for their render (else this shows nothing)", bool(listed) and all(one[1:3] == ("evicted", "its render") for one in listed), listed); check("nothing large came", not most, most); check("less than 0.3 GB was written", had - s.vol.free() < 0.3, had - s.vol.free()); check("no box and no machine speaks of a download", not words, words)
    s.box("boat"); s.render(); t = time.time(); came = []
    while time.time() - t < 120 and not came: came = s.coming(); s.page.wait_for_timeout(500)
    say(f"{time.time() - t:.0f} s after Render:", came, s.runs()); s.shot(f"{name}-render"); check("Render brings them", bool(came), came)
    # The render ends for want of a card, its models here. Typed again, the box is made ready with them, and still nothing comes.
    while time.time() - t < 700 and (s.coming() or not ran(s.runs())): time.sleep(5)
    say(f"{time.time() - t:.0f} s after Render:", s.runs(), f"{had - s.vol.free():.1f} GB written"); there = s.vol.free(); s.box("boat"); field = s.page.get_by_role("textbox").first; field.click(); s.page.keyboard.type("Early morning. ", delay=60); t = time.time(); ready = []
    while time.time() - t < 90 and not ready: ready = [one for one in (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("ahead") or [] if one.get("state") == "succeeded"]; time.sleep(2)
    say(f"{time.time() - t:.0f} s after typing:", ready, f"{there - s.vol.free():.2f} GB more"); s.shot(f"{name}-again"); check("with its models here the box is made ready ahead", bool(ready), (s.h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("ahead")); check("and nothing more came", there - s.vol.free() < 0.3, there - s.vol.free()); check("no console or server error", not s.bad and not s.errors, (s.bad, s.errors[:3])); s.end()
if __name__ == "__main__": go("mine", False)
