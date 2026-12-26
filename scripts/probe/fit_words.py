"""How often the line of a summary under way shows how far it is, and if it doesn't, why: what the page was told on its stream (taken as it arrives, before the page has it) beside what it drew, each with the page's own clock."""
import statistics
from fit_page import *
p = Project(h, "plain", True); installed(p); chatted(p); missed, never, first = [], [], []
with sync_playwright() as pw:
    launched = pw.chromium.launch; keep = {}
    class Spied(Page):
        pass
    g = Spied(pw, p)
    try:
        for n in range(int(os.environ.get("ROUNDS", "24"))):
            if n: g.click("New conversation"); g.page.wait_for_timeout(200)
            start = g.page.evaluate("() => performance.now()"); tight(g, f"This is trip {n}. " + FIRST); t = time.time()
            while time.time() - t < 15 and g.says(): g.page.wait_for_timeout(50)
            g.page.wait_for_timeout(300); drawn = g.page.evaluate("(start) => window.drawn.filter((one) => one[0] >= start)", start); told = g.page.evaluate("(start) => window.told.filter((one) => one[0] >= start)", start)
            line = next((one[0] for one in drawn if one[1].startswith("Summing up")), None); gone = next((one[0] for one in drawn if line and one[0] > line and not one[1]), None); count = next((one[0] for one in drawn if "so far" in one[1]), None)
            number = next((json.loads(one[4])[0].get("run") for one in reversed(told) if one[1] == "row" and json.loads(one[4]) and json.loads(one[4])[0].get("run")), None); words = [one for one in told if one[1] == "run" and one[2] == number and one[4]]
            ms = lambda at: None if at is None or line is None else round(at - line)
            say(n, f"summary run {number}: line for {ms(gone)} ms; its words told {len(words)} times, first after {ms(words[0][0]) if words else None} ms; first count drawn after {ms(count)} ms")
            if count is None:
                (missed if words and gone and words[0][0] < gone else never).append(n); g.shot(f"nothing-{n}"); say("   drawn", [(ms(one[0]), one[1][:70]) for one in drawn][-8:])
                for one in [one for one in told if line and line - 1500 < one[0] < (gone or line + 8000) + 500][:70]: say("   told", ms(one[0]), *one[1:])
            else: first.append(ms(count))
    except Exception as e: check("got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
say("first count drawn after, ms: middle", statistics.median(first) if first else None, "longest", max(first, default=None)); check("no count was told and not drawn", not missed, missed); check("none was never told", not never, never); finish()
