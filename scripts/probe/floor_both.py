"""cl-1762: two renders with different models at once: each fits, both don't. 80 GB free, 26 GB and 15 GB of models."""
from floor_page import *
link(1500); s = Page(80, boat=QWEN, gull=FLUX); s.box("gull"); q = s.h.popen("render", "gull", "boat", cwd=s.p.dir); began = time.time(); said, least = [], s.vol.free()
def look(until, most):
    global least
    t = time.time()
    while time.time() - t < most and not until():
        now = s.says(); least = min(least, s.vol.free())
        if now and now not in said: said.append(now); say(f"{time.time() - began:.0f} s:", now); s.shot(f"both-{len(said)}")
        s.page.wait_for_timeout(300)
look(lambda: ran(s.runs()), 700); one = s.runs(); say("one ran:", one, s.coming(), f"{s.vol.free():.1f} GB free, at least {least:.1f}")
other = "boat" if "flux" in str(ran(one)) else "gull"; s.box(other); look(lambda: False, 60); s.shot("both-one-done"); say("then:", s.runs(), {n: s.latest(n) for n in ("boat", "gull")})
say("the disk refused it in the middle of its download" if any("has room for" in r[2] and "26 GB" not in r[2] and "14 GB" not in r[2] for r in s.runs()) else "refused before its download")
check("one ran", len(ran(s.runs())) == 1, s.runs()); check("the other waits", s.latest(other) in ("queued", "running"), s.latest(other)); check("its box says why", any("50 GB" in w for w in said), said); check("50 GB stayed free", least >= 50, least)
s.vol.leave(110); look(lambda: len(ran(s.runs())) == 2, 700); say("after room was made:", s.runs(), {n: s.latest(n) for n in ("boat", "gull")}); check("it goes on by itself once there's room", len(ran(s.runs())) == 2, s.runs()); s.shot("both-after"); q.poll() is None and q.kill(); s.end()
