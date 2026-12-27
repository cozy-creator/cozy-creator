"""cl-1762: two renders with different models at once: each fits, both don't. 80 GB free, 26 GB and 15 GB of models."""
from floor_page import *
s = Page(80, boat=QWEN, gull=FLUX); s.box("gull"); q = s.h.popen("render", "gull", "boat", cwd=s.p.dir); t = time.time(); said, least, line = [], s.vol.free(), ""
def look(until, most):
    global least
    t = time.time()
    while time.time() - t < most and not until():
        now = s.says(); least = min(least, s.vol.free())
        if now and now not in said: said.append(now); say(f"{time.time() - t:.0f} s:", now); s.shot(f"both-{len(said)}")
        s.page.wait_for_timeout(300)
look(lambda: ran(s.runs()), 300); one = s.runs(); say("one ran:", one, s.coming(), f"{s.vol.free():.1f} GB free, at least {least:.1f}"); s.box("boat" if "flux" in str(ran(one)) else "gull"); look(lambda: False, 45); s.shot("both-one-done"); now = s.runs(); say("then:", now)
failed = [r for r in now if r[1] == "failed" and not ran([r])]
check("one ran", len(ran(now)) == 1, now); check("the other waits and didn't fail", not failed, failed); check("it says why", any("50 GB" in w for w in said), said); check("50 GB stayed free", least >= 50, least)
s.vol.leave(110); look(lambda: len(ran(s.runs())) == 2, 300); say("after room was made:", s.runs()); check("it goes on by itself once there's room", len(ran(s.runs())) == 2, s.runs()); s.shot("both-after"); q.poll() is None and q.kill(); s.end()
