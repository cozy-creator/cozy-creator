"""cl-1762: a render that would fit but for another one's download. What does its box say meanwhile, and once that is done?"""
from floor_page import *
link(70); s = Page(80, gull=FLUX, boat=QWEN); s.box("pier" if False else "gull"); q = s.h.popen("render", "gull", cwd=s.p.dir); t = time.time()
while not s.coming() and time.time() - t < 90: time.sleep(1)
time.sleep(5); say("gull's:", s.coming(), f"{s.vol.free():.1f} GB free"); s.box("boat"); r = s.h.popen("render", "boat", cwd=s.p.dir); t = time.time(); said = []
while time.time() - t < 420 and not (ran(s.runs()) and len(said) > 1):
    now = s.says()
    if now and now not in said: said.append(now); say(f"{time.time() - t:.0f} s, with {s.coming()} coming:", now); s.shot(f"other-{len(said)}")
    s.page.wait_for_timeout(300)
say("then:", s.runs(), {n: s.latest(n) for n in ("boat", "gull")}); s.shot("other-end"); check("it says that another download takes the space", any("taking the space" in w for w in said), said); [x.poll() is None and x.kill() for x in (q, r)]; s.end()
