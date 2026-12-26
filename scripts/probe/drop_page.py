"""Throwaway (cl-1745): what the browser says of a word dragged within a chat's composer, on both builds. The page allows no inline styles, and a browser drags words with theirs."""
import os, sys
if len(sys.argv) < 2:
    import subprocess
    for side in ("COZY_RC", "COZY_MINE"): subprocess.run([sys.executable, __file__, side], env=os.environ | {"COZY_MINE": os.environ[side]})
    sys.exit()
from fit_page import *
p = Project(h, "plain", True); installed(p); chatted(p)
with sync_playwright() as pw:
    s = Page(pw, p); s.box.click(); s.page.keyboard.type("one two three", delay=5); s.page.wait_for_timeout(200); before = len(s.bad)
    left, y, right = s.page.evaluate("""() => { const node = document.createTreeWalker(document.querySelector('.chat-composer [contenteditable]'), NodeFilter.SHOW_TEXT).nextNode(); const word = document.createRange(); word.setStart(node, 4); word.setEnd(node, 7); const at = word.getBoundingClientRect(); return [at.left, at.top + at.height / 2, at.right] }""")
    mouse = s.page.mouse; mouse.dblclick((left + right) / 2, y); mouse.move((left + right) / 2, y); mouse.down(); mouse.move((left + right) / 2 + 12, y, steps=4); mouse.move(right + 400, y, steps=8); s.page.wait_for_timeout(100); mouse.up(); s.page.wait_for_timeout(400)
    say(sys.argv[1], h.cozy("--version").out.strip(), repr(s.box.inner_text()), "before the drag:", before, "after it:", s.bad[before:]); s.b.close()
