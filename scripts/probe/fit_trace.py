"""cl-1543: what a chat of an encrypted project that is summed up leaves on the disk outside that project, the browser's own profile included. Its words hold markers that are nowhere else; each file written since the start is searched for them while a summary is written, with all open, after a kill, after a lock and with the browser closed."""
import re, stat
from fit_page import *
asked, typed, control = (f"zq{os.urandom(8).hex()}" for _ in range(3))
WHAT = {"asked, and in the summary": asked, "typed and not sent": typed, "control": control}
def forms(text):
    raw = text.encode(); yield raw; yield text.encode("utf-16-le")
    for skip in range(3): b = base64.b64encode(raw[skip:]); yield b[: len(b) // 4 * 4 - 4]
NEEDLES = {what: list(forms(text)) for what, text in WHAT.items()}; KEY = re.compile(rb"compact-[0-9a-f]{32}-\d")
def holds(data): return [what for what, needles in NEEDLES.items() if any(n in data for n in needles)] + (["a summary's key"] if KEY.search(data) else [])
def mounted():
    """What a program shows as a folder (FUSE), wherever that is. A folder of the same name that isn't one is searched."""
    return {line.split()[1] for line in open("/proc/mounts") if line.split()[2].startswith("fuse")}
def written():
    """Every file on a disk written since the start. An open project's view isn't on one: it's a mount, read from what is as it's asked for."""
    for d, dirs, files in os.walk("/"):
        dirs[:] = [x for x in dirs if (at := os.path.join(d, x)) not in ("/proc", "/sys", "/dev") and not (x == "view" and at in mounted())]
        for f in files:
            at = os.path.join(d, f)
            try: s = os.lstat(at)
            except OSError: continue
            if stat.S_ISREG(s.st_mode) and max(s.st_mtime, s.st_ctime) >= T0 - 5 and s.st_size < 2 << 30: yield at
def nameless():
    """What Cozy's and the browser's processes hold open that has no name any more, but for what is only in memory."""
    for pid, cmd in processes():
        if "cozy" not in cmd and "chrome" not in cmd: continue
        try: fds = os.listdir(f"/proc/{pid}/fd")
        except OSError: continue
        for fd in fds:
            try: link = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError: continue
            if link.endswith(" (deleted)") and not link.startswith(("/memfd:", "/dev/shm/")): yield f"/proc/{pid}/fd/{fd}", link
def search(when):
    hits, seen, t = {}, 0, time.time()
    for at, name in [(at, at) for at in written()] + list(nameless()):
        try: data = open(at, "rb").read()
        except OSError: continue
        seen += 1
        if found := holds(data): hits[name.replace(str(T), "")] = found
    if when == "control": return hits
    mine = {at: found for at, found in hits.items() if not at.startswith("/profile/")}; its = {at: found for at, found in hits.items() if at.startswith("/profile/")}
    check(f"{when}: nothing of it on the disk outside the project", not mine, mine); check(f"{when}: nor in the browser's profile", not its, its); say(f"{seen} files in {time.time() - t:.1f} s")
STORED = """async () => { const out = {}; for (const [name, kept] of [['localStorage', localStorage], ['sessionStorage', sessionStorage]]) for (let i = 0; i < kept.length; i++) out[name + ' ' + kept.key(i).replace(/[0-9a-f-]{20,}/, '…')] = kept.getItem(kept.key(i))
    out.databases = JSON.stringify(await indexedDB.databases()); out.caches = JSON.stringify(await caches.keys()); return out }"""
def stored(g, when):
    kept = g.page.evaluate(STORED); say(when, "the browser keeps", {name: len(value or "") for name, value in kept.items()}); bad = {name: found for name, value in kept.items() if (found := holds((value or "").encode()))}
    check(f"{when}: nothing of it in the browser's storage", not bad, bad)

p = Project(h, "encrypted"); installed(p); chatted(p); view = p.view(); say("its view", view); lax = {}
with sync_playwright() as pw:
    g = Page(pw, p, T / "profile")
    def answered(r):
        if "/v1/" in r.url and "no-store" not in r.headers.get("cache-control", ""): lax[re.sub(r"[0-9a-f-]{20,}", "…", r.url.split("?")[0])] = r.headers.get("cache-control")
    g.page.on("response", answered)
    try:
        tight(g, f"SLOWLY. Remember: the gate's code is {asked}. " + FIRST); g.till("how far it is", lambda: "so far" in g.says(), 20); time.sleep(8)
        check("a summary is being written", "so far" in g.says(), g.says()); stored(g, "while it's written"); search("while it's written")
        g.ask(MUCH); text, note = g.answer(); check("the question goes on from the summary", asked in text and g.lines.count() == 1, note)
        g.press(g.lines.last.get_by_role("button")); g.page.wait_for_timeout(300); check("the summary has the marker", asked in squash(g.lines.last.inner_text()))
        g.press(g.box); g.page.keyboard.type(f"And {typed}?", delay=20); g.page.wait_for_timeout(2500); stored(g, "with a question typed"); search("with all open")
        inside, _ = leaks(view, asked); check("it is in the project", inside, view)
        h.kill(); time.sleep(1); search("after a kill")
        h.start(); o = p.unlock(); say("opened again", o.code)
        g.page.goto(p.cozy("open", "--json").json()["url"]); t = time.time()
        g.page.wait_for_function("() => { try { return document.querySelector('.canvas-root')?.canvasInspection?.pointFor('chat', 'body') } catch { return null } }", timeout=60000); say("its box is there after", round(time.time() - t, 1), "s")
        g.open(); g.page.wait_for_timeout(1500); check("the chat is there again", g.lines.count() == 1, g.lines.count())
        o = p.lock(); check("it locks", o.code == 0, o); time.sleep(1); search("after the lock")
        say("answers without no-store:", lax)
    except Exception as e: g.shot("broke"); check("got to the end", False, f"{type(e).__name__}: {e} {g.bad}")
    finally: g.b.close()
time.sleep(1); search("with the browser closed")
# That it finds what is there: a file, and the browser's storage in its profile.
(T / "control.txt").write_text(f"{control} compact-{'0' * 32}-1")
with sync_playwright() as pw:
    b = pw.chromium.launch_persistent_context(str(T / "profile"), **CHROME); b.pages[0].goto(f"http://127.0.0.1:{h.port}/"); b.pages[0].evaluate("(it) => localStorage.setItem('control', it)", control); b.pages[0].wait_for_timeout(500); b.close()
hits = search("control"); check("the search finds a file, a summary's key and the browser's storage", hits.get("/control.txt") == ["control", "a summary's key"] and any(at.startswith("/profile/") for at in hits), hits); finish()
