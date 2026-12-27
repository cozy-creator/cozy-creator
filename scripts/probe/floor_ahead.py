"""cl-1762: Render is pressed while the box's own models are downloaded ahead. 80 GB free, 26 GB of models."""
from floor_page import *
link(70); s = Page(80, boat=QWEN); s.box("boat"); t = time.time()
while not (ahead := s.coming()) and time.time() - t < 60: time.sleep(1)
say("ahead:", ahead); time.sleep(90); say("ahead:", s.coming(), f"{s.vol.free():.1f} GB free"); s.render(); said, sent, least, t = [], None, s.vol.free(), time.time()
while time.time() - t < 150 or not ran(s.runs()) and time.time() - t < 700:
    for _ in range(5):
        now = s.says(); least = min(least, s.vol.free())
        if now and now not in said: said.append(now); say(f"{time.time() - t:.0f} s after Render, with {s.coming()} coming:", now, s.disk()); len(said) == 1 and s.shot("ahead-notice")
        s.page.wait_for_timeout(300)
    if not sent and s.runs(): sent = time.time() - t; left = s.coming(); say(f"sent {sent:.0f} s after Render:", s.runs(), left); s.shot("ahead-sent")
s.shot("ahead-end"); say("disk:", *s.disk()); say(f"{time.time() - t:.0f} s after Render:", s.runs(), f"{s.vol.free():.1f} GB free, at least {least:.1f}")
check("never told that there's no room", not said, said); check("it's sent while its models still come", sent is not None and sum(b - a for _, a, b in left) > 1, (sent, left if sent else None)); check("it ran (as far as it can without a card)", bool(ran(s.runs())), s.runs()); check("50 GB stayed free", least >= 50, least); s.end()
