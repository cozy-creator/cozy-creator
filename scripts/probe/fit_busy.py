"""What the page says when a lock isn't done: another program has a file of the project open, the machine's program is held still during a run, and an upload that never ends. Pressed in the menu, as a person does."""
import http.client, hashlib
from fit_page import *
def page_says(g): return g.page.evaluate("() => document.body.innerText").replace("\n", " | ")
def shot(g, name): g.page.screenshot(path=str(SHOTS / f"{g.p.dir.name}-{name}.png")) # the page has no canvas while it's covered
def pressed(g, p, when, most):
    """Lock project, from the menu: what the page says until the project is locked, or for `most` seconds; each new text with its time."""
    g.page.get_by_role("button", name="Menu", exact=True).click(); g.page.get_by_role("menuitem", name="Lock project").click(); t = time.time(); seen, state = [], None
    while time.time() - t < most:
        said = page_says(g); state = (p.vault() or {}); now = (state.get("state"), state.get("holding"), said[-700:])
        if not seen or seen[-1][1:] != now: seen.append((round(time.time() - t, 1), *now)); shot(g, f"{when}-{len(seen)}")
        if now[0] == "locked": break
        g.page.wait_for_timeout(250)
    for one in seen: say(when, *one)
    return state.get("state"), " ".join(one[3] for one in seen)
of = {case: Project(h, f"busy-{case}") for case in ("file", "still", "upload")}; installed(of["file"]); [chatted(p) for p in of.values()]
with sync_playwright() as pw:
    p = of["file"]; g = Page(pw, p)
    try:
        view = Path(p.vault()["view"]) if p.vault().get("view") else p.view(); held = open(view / "project.db", "rb"); other = subprocess.Popen(["sleep", "600"], stdin=held); held.close()
        state, said = pressed(g, p, "file", 25); check("another program's file: it isn't locked, and the page says who has it", state != "locked" and "sleep" in said, (state, said[-400:]))
        other.kill(); other.wait(); state, _ = pressed(g, p, "file-closed", 30) if state != "locked" else (state, ""); check("once that's closed it locks", state == "locked", state)
    except Exception as e: shot(g, "broke"); check("file: got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
    p = of["still"]; g = Page(pw, p); stopped = []
    try:
        tight(g, "SLOWLY. " + FIRST); g.till("how far it is", lambda: "so far" in g.says(), 20)
        for pid, cmd in processes():
            if "__cozy_runtime" in cmd or "cozy_runtime" in cmd or "__engine" in cmd: os.kill(pid, signal.SIGSTOP); stopped.append((pid, cmd[:120]))
        say("held still", stopped); state, said = pressed(g, p, "still", 100); check("a machine that stands still during a run: it locks", stopped and state == "locked", (state, said[-400:]))
    except Exception as e: shot(g, "broke"); check("still: got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: [os.kill(pid, signal.SIGCONT) for pid, _ in stopped]; g.b.close()
    p = of["upload"]; g = Page(pw, p)
    try:
        at = json.loads((h.dir / ".cozy/run/calcifer.lock.holder").read_text()); host, port = at["address"].rsplit(":", 1); body = os.urandom(1 << 20); name = "sha256:" + hashlib.sha256(body).hexdigest()
        c = http.client.HTTPConnection(host, int(port)); c.putrequest("PUT", f"/v1/project-files/{name}?project={p.info.get('id') or p.dir}"); [c.putheader(*one) for one in (("Authorization", f"Bearer {at['token']}"), ("Content-Length", str(len(body))))]; c.endheaders(); c.send(body[:1000]); time.sleep(1)
        state, said = pressed(g, p, "upload", 100); check("an upload that never ends: it locks in the end, or the page says that it isn't", state == "locked" or "isn't locked yet" in said or "still" in said, (state, said[-400:])); c.close()
    except Exception as e: shot(g, "broke"); check("upload: got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
finish()
