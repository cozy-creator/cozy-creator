"""Item 5: re-encryption, decryption, clone, move, copy, trash, each right after a run. SIDE=rc runs the RC's build, to compare."""
import os
from lib import *
side = os.environ.get("SIDE", "mine")
h = Home("home", os.environ["COZY_MINE" if side == "mine" else "COZY_RC"])
say(side, h.cozy("--version").out.strip()); h.start()
package(h)
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"

def ran(p, tag):
    w = word(tag.split()[1]); o = p.echo(w)
    if o.code or w not in o.out: check(f"{tag}: a run first", False, o)
    return w
def whole(p, before, tag):
    now = p.snapshot(); d = differ(before, {k: v for k, v in now.items() if k in before}); check(f"{tag}: every run reads the same", before and not d, d[:8])
    w = word("again"); o = p.echo(w); check(f"{tag}: it runs again", o.code == 0 and w in o.out, o)
def snapped(p, tag):
    """The run that a storage change follows at once is its last; its record is read before one more."""
    ran(p, tag); s = p.snapshot(); ran(p, tag); return s

from playwright.sync_api import sync_playwright
TRASHED = []
chrome = sync_playwright().start().chromium.launch(channel="chrome")

def settings(p, act, gone):
    """The project's settings, as a person opens and uses them; what the page says went wrong, or None once the folder `gone` has left."""
    url = p.cozy("open", "--json").json()["url"].rstrip("/"); page = chrome.new_page(); said = []; TRASHED.clear()
    page.on("response", lambda r: r.request.method == "DELETE" and TRASHED.append(r))
    page.on("response", lambda r: r.request.method in ("PUT", "DELETE") and said.append((r.request.method, r.status)))
    try:
        page.goto(url + "/project-settings"); act(page); t = time.time()
        while gone.exists() and time.time() - t < 60:
            if page.get_by_role("alert").count(): return page.get_by_role("alert").first.inner_text()
            page.wait_for_timeout(50)
        page.wait_for_timeout(1000); TRASHED[:] = [r.text() for r in TRASHED]; say(TRASHED, "the page's calls", said); return f"still there: {said}" if gone.exists() else None
    except Exception as e: page.screenshot(path=str(T / "page.png")); return f"{e}\n{page.inner_text('body')[:1500]}"
    finally: page.close()
def rename(name): 
    def act(page): page.get_by_label("Project name", exact=True).fill(name); page.get_by_role("button", name="Rename", exact=True).click()
    return act
def delete(page): page.get_by_role("button", name="Delete project", exact=True).click(); page.locator(".confirm-wrap").get_by_role("button", name="Delete project", exact=True).click()

# Renamed from the page, unlocked, right after a run; then moved by hand, locked; then moved by hand while unlocked.
for plain in (False, True):
    kind = "plain" if plain else "encrypted"
    p = Project(h, f"move-{kind}", plain); s = snapped(p, "5 rename")
    why = settings(p, rename(f"renamed-{kind}"), p.dir); p.dir = p.dir.with_name(f"renamed-{kind}")
    if not check(f"5 rename ({kind}): right after a run", why is None and p.dir.exists(), why): break
    if not plain: u = p.unlock(); check("5 rename: it unlocks", u.code == 0, u)
    s = json.loads(json.dumps(s).replace(f"move-{kind}", f"renamed-{kind}"))  # a run says its project's name
    whole(p, s, f"5 rename ({kind})"); s = snapped(p, "5 move")
    if not plain: check("5 move: it locks", p.lock().code == 0)
    elsewhere = T / "elsewhere"; elsewhere.mkdir(exist_ok=True); shutil.move(str(p.dir), elsewhere / p.dir.name); p.dir = elsewhere / p.dir.name
    if not plain: u = p.unlock(); check("5 move: it unlocks where it is now", u.code == 0, u)
    if plain:
        say("a plain project moved by hand:", p.cozy("run", "ls", "--json").out[:300]); h.kill(signal.SIGTERM); h.start(); say("after Calcifer starts again:", p.cozy("run", "ls", "--json").out[:300])
        back = T / "projects" / p.dir.name; shutil.move(str(p.dir), back); p.dir = back; whole(p, s, "5 moved by hand and back (plain)")
    else: whole(p, s, f"5 move by hand ({kind})")
    s = snapped(p, "5 copy")
    # Copied by hand. An encrypted copy is refused while the first is where it was ("move it away before restoring a copy"); a plain one opens as its own project.
    if not plain: p.lock()
    first, copy = p.dir, Path(str(p.dir) + "-copy"); subprocess.run(["cp", "-a", str(first), str(copy)], check=True)
    if plain:
        c = Project.__new__(Project); c.h, c.passfile, c.dir = h, p.passfile, copy
        w = word("copy"); o = c.echo(w); check(f"5 copy ({kind}): the copy runs", o.code == 0 and w in o.out, o); say("the copy's runs", len(c.runs()), "of", len(s) + 1)
        whole(p, s, f"5 copy ({kind}), the first")
    else:
        (T / "away").mkdir(exist_ok=True); shutil.move(str(first), T / "away" / first.name); p.dir = copy
        u = p.unlock(); check("5 copy: the copy unlocks once the first is away", u.code == 0, u); s = json.loads(json.dumps(s).replace(first.name, copy.name)); whole(p, s, f"5 copy ({kind})")
    # Trashed right after a run, then put back.
    s = snapped(p, "5 trash"); why = settings(p, delete, p.dir); check(f"5 trash ({kind}): right after a run", why is None, why)
    gone = next((Path(d) for d, _, _ in os.walk("/home/runner") if d.endswith(f"/files/{p.dir.name}")), None); check(f"5 trash ({kind}): it's in the trash", gone, TRASHED)
    if gone and gone.exists():
        say("in the trash", os.listdir(gone)); shutil.move(str(gone), p.dir)
        if not plain: u = p.unlock(); check("5 trash: put back, it unlocks", u.code == 0, u)
        now = p.snapshot(); say("put back: runs", len(now), "of", len(s) + 1)
        w = word("back"); o = p.echo(w); check(f"5 trash ({kind}): put back, it runs", o.code == 0 and w in o.out, o)

# Cloned from a peer.
peer = Home("home-peer", h.binary); peer.start()
o = peer.cozy("machine", "share", "--tier", "vault", "--ttl", "300", "--json"); tok = T / "tok"; tok.write_text((o.json() or {}).get("token", ""))
j = h.cozy("machine", "join", "--token-file", tok, "--name", "peer-b", "--json"); check("5 clone: joined", j.code == 0, j)
p = Project(h, "cloned"); s = snapped(p, "5 clone"); y = p.cozy("vault", "sync", "peer-b", "--json", timeout=300); check("5 clone: synced right after a run", y.code == 0, y); say(y.out[-400:])
whole(p, s, "5 sync"); vid = (y.json() or {}).get("vault_id")
c = Project.__new__(Project); c.h, c.passfile, c.dir = h, p.passfile, T / "elsewhere" / "clone"
p.lock(); o = h.cozy("vault", "clone", "peer-b", vid, c.dir, "--passphrase-file", p.passfile, "--json", timeout=300); check("5 clone: cloned", o.code == 0, o); say(o.out[-400:])
w = word("clone"); o = c.echo(w); check("5 clone: the clone runs", o.code == 0 and w in o.out, o); say("the clone's runs", len(c.runs()))
finish()
