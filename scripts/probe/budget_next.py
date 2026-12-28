"""cl-1762: from one box to the next, with no restart between: the first one's model has to make way within the budget. Who holds it, and for how long?"""
import signal
from floor_page import *
s = Page(300, boat=FLUX, pier=QWEN); p, h = s.page, s.h
def room(): return round((h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("disk_room_bytes", 0) / 1e9, 1)
say("Calcifer's pid", h.pid(), said(h.cozy("config", "set", "machine.models_budget", "60GB")))
s.box("boat"); s.render(); p.get_by_role("button", name=re.compile("^Download .* and render")).first.click(timeout=60000); t = time.time()
while not ran(s.runs()) and time.time() - t < 400: time.sleep(2)
say("boat is over", s.runs()[:1], held(h).keys(), "room", room()); say(said(h.cozy("config", "set", "machine.models_budget", "40GB"))); time.sleep(4); say("room with 40 GB, still at boat:", room())
s.box("pier"); s.render(); t, last = time.time(), None
while time.time() - t < 240:
    now = (room(), s.says()[:120], p.get_by_role("group", name="Before it downloads").count())
    if now != last: say(f"{time.time() - t:5.0f} s after pier's Render:", now); last = now
    b = p.get_by_role("button", name=re.compile("^Download .* and render"))
    if b.count():
        try: b.first.click(timeout=2000); say("agreed"); break
        except Exception as e: say("not clickable", str(e)[:60])
    time.sleep(2)
t = time.time()
while len(ran(s.runs())) < 2 and time.time() - t < 420: time.sleep(3)
say("at the end", list(held(h)), "room", room(), s.runs()[:2]); check("the first box's model went for the second's", len(ran(s.runs())) >= 2)
for f in (h.dir / ".cozy").rglob("*.log*"):
    was = None
    for line in f.read_text(errors="replace").splitlines():
        if "HOLDERS" in line or "list item" in line or "a download may take" in line or "removed" in line:
            if line[28:] != was: print("   LOG", line[:420]); was = line[28:]
s.end()
