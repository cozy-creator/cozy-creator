"""How often the line of a summary under way shows how far it is: many first summaries, each watched every 20 ms, beside what Calcifer tells of them on its stream."""
import http.client, threading
from fit_page import *
p = Project(h, "plain", True); installed(p); chatted(p); told = []
def listens():
    at = json.loads((h.dir / ".cozy/run/calcifer.lock.holder").read_text()); host, port = at["address"].rsplit(":", 1); c = http.client.HTTPConnection(host, int(port)); c.request("GET", "/v1/events", headers={"Authorization": f"Bearer {at['token']}", "Accept": "text/event-stream"}); r = c.getresponse()
    for line in r:
        if not line.startswith(b"data:"): continue
        try: event = json.loads(line[5:])
        except ValueError: continue
        now = time.time()
        if event.get("type") == "project.changed":
            for row in event.get("rows") or []:
                if row["name"] == "chat": told.append((now, "row", event.get("seq"), (event.get("cursor") or {}).get("sequence"), row.get("sums"), [(one.get("run"), one.get("summing")) for one in row.get("takes") or []]))
        elif "output_text" in json.dumps(event)[:400]: told.append((now, "words", json.dumps(event)[:160]))
threading.Thread(target=listens, daemon=True).start(); time.sleep(1); shown = []
with sync_playwright() as pw:
    g = Page(pw, p)
    try:
        for n in range(18):
            if n: g.click("New conversation"); g.page.wait_for_timeout(200)
            tight(g, FIRST); began, seen = time.time(), []
            while time.time() - began < 12:
                said = g.says()
                if not seen or seen[-1][1] != said: seen.append((round(time.time() - began, 2), said))
                if not said and len(seen) > 1 or (not said and time.time() - began > 6): break
                g.page.wait_for_timeout(20)
            counted = [one for one in seen if "so far" in one[1]]; shown.append(bool(counted)); say(n, "first count after", counted[0][0] if counted else None, "gone after", seen[-1][0], "changes", len(seen))
            if not counted:
                g.shot(f"nothing-{n}"); say("   the page:", seen[:6])
                for one in [one for one in told if began - 3 < one[0] < began + 7][:40]: say("   told", round(one[0] - began, 2), *one[1:])
    except Exception as e: check("got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
check(f"each of {len(shown)} summaries said how far it was", all(shown), shown.count(False)); finish()
