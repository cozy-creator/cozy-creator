"""cl-1799: a render whose prompt couldn't be rewritten, after its last try: what does the page say? In this build every rewrite comes back."""
from floor_page import *
def box(prompt): return {"kind": "image", "rewriter": "qwen4", "flux.3-klein/image": {"prompt": prompt}}
s = Page(150, boat=box("a wooden sailing boat leaves the harbour at dawn"), pond=box("a pond in the woods")); p = s.page
text = lambda: p.inner_text("body", timeout=60000)
WHY = {"boat": "This computer has no GPU, and nothing measured says this runs without one: run it on a new rental.",
       "pond": "Free 27 GB more and it runs there, or run it on a new rental."}
for name, why in WHY.items():
    s.box(name); s.render(); t = time.time(); note = p.locator(".note-stack")
    while "couldn't be rewritten" not in text() and time.time() - t < 90: p.wait_for_timeout(200)
    say(name, f"{time.time() - t:.0f} s, in the corner:", note.first.inner_text().replace("\n", " | ")[:300]); s.shot(f"fail-{name}-1-corner")
    check(f"{name}: the headline", f"{name} didn't render: The prompt couldn't be rewritten." in text(), note.first.inner_text()[:300])
    more = note.first.get_by_role("button", name=re.compile("Open|More|Show", re.I)).first; say(name, "its buttons:", [b.get_attribute("aria-label") or b.inner_text() for b in note.first.get_by_role("button").all()])
    more.click() if more.count() else note.first.get_by_text("didn't render").first.click()
    opened = p.locator(".note-open"); opened.wait_for(timeout=10000); p.wait_for_timeout(500); words = opened.inner_text().replace("\n", " | "); say(name, "opened:", words[:500]); s.shot(f"fail-{name}-2-opened")
    check(f"{name}: the reason, whole", why in words, words[:500]); check(f"{name}: nothing else is blamed", "failed while generating" not in text())
    seen = opened.locator(".note-open-remedy").evaluate("e => [e.scrollWidth <= e.clientWidth, e.scrollHeight <= e.clientHeight, e.getBoundingClientRect().bottom <= innerHeight]"); check(f"{name}: nothing of it is cut off", all(seen), seen)
    opened.get_by_role("button", name="Close").click(); p.wait_for_timeout(400); say(name, "runs:", s.runs())
s.end()
