"""cl-1762: Render is pressed while the box's own models are downloaded ahead. 80 GB free, 26 GB of models."""
from floor_page import *
s = Page(80, boat=QWEN); s.box("boat"); t = time.time()
while not (ahead := s.coming()) and time.time() - t < 60: time.sleep(1)
say("ahead:", ahead); time.sleep(35); say("ahead:", s.coming(), f"{s.vol.free():.1f} GB free"); s.render(); said = set(); least = s.vol.free(); t = time.time()
while time.time() - t < 300 and not ran(s.runs()):
    for _ in range(5): s.says() and said.add(s.says()); least = min(least, s.vol.free()); s.page.wait_for_timeout(300)
    if said and not s.told: s.told.append(1); say(f"{time.time() - t:.0f} s after Render:", said); s.shot("ahead-notice")
s.shot("ahead-2"); say(f"{time.time() - t:.0f} s after Render:", s.runs(), f"{s.vol.free():.1f} GB free, at least {least:.1f}")
check("never told that there's no room", not said, said); check("it ran (as far as it can without a card)", bool(ran(s.runs())), s.runs()); check("50 GB stayed free", least >= 50, least); s.end()
