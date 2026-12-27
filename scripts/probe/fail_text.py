"""cl-1799: a render whose prompt couldn't be rewritten, after its last try: what does the page say? In this build every rewrite comes back."""
from floor_page import *
def box(prompt): return {"kind": "image", "rewriter": "qwen4", "flux.3-klein/image": {"prompt": prompt}}
s = Page(150, boat=box("a wooden sailing boat leaves the harbour at dawn"), pond=box("a pond in the woods")); p = s.page
text = lambda: p.inner_text("body", timeout=60000)
WHY = {"boat": "This computer has no GPU, and nothing measured says this runs without one: run it on a new rental.",
       "pond": "Free 27 GB more and it runs there, or run it on a new rental."}
for name, why in WHY.items():
    s.box(name); s.render(); t = time.time()
    while "couldn't be rewritten" not in text() and time.time() - t < 90: p.wait_for_timeout(300)
    p.wait_for_timeout(1500); words = p.locator(".focus-viewport").first.inner_text().replace("\n", " | "); say(name, f"{time.time() - t:.0f} s:", words[:700]); s.shot(f"fail-{name}-1-box")
    check(f"{name}: the headline", "The prompt couldn't be rewritten." in text(), words[:300]); check(f"{name}: the reason, whole", why in text(), words[:500])
    check(f"{name}: nothing else is blamed", "failed while generating" not in text()); say(name, "runs:", s.runs())
    tile = p.locator(".takes-rail, .takes").first
    say(name, "takes:", tile.inner_text()[:200].replace("\n", " | ") if tile.count() else "none")
    bell = p.get_by_role("button", name=re.compile("notification|notes|bell", re.I)).first
    if bell.count(): bell.click(); p.wait_for_timeout(700); s.shot(f"fail-{name}-2-bell"); say(name, "bell:", [n.replace("\n", " | ")[:300] for n in p.locator(".note-list, .notes").all_inner_texts()][:2]); p.keyboard.press("Escape")
say("in the project:", said(s.p.cozy("get", "boat", "--json"))[:700]); say("in words:", said(s.p.cozy("get", "boat"))[:500])
s.end()
