"""cl-1743: who waits for the disk between an answer's last word and its version (a build with waits_patch.py): a slowed disk, so that each wait shows."""
from chat_disk_base import *
ALL = [project(True), project(False)]
with sync_playwright() as pw:
    for p in ALL:
        g = Chat(pw, p); g.ask("warm", "Hello."); g.ask("warm again", "Hello again."); disk(40)
        for i in range(2):
            g.ask(f"waits {i}", ASKS[i], 180); time.sleep(1.5); heard = g.page.evaluate("() => window.__t"); d = [at for at, _, d in heard["heard"] if '_text.delta"' in d and '"delta":""' not in d]; last, first = max(d), min(d)
            print(f"== {p.dir.name} {i}: ms after the last word (words for {last - first:.0f} ms)", flush=True)
            for at, what in sorted(marks(first - 2500, last + 6000)): print(f"  {at - last:7.0f} {what}", flush=True)
        disk(0); g.b.close()
sys.exit(0)
