"""Item 5: re-encryption, decryption, clone, move, copy, trash, each right after a run. SIDE=rc runs the RC's build, to compare."""
import http.client, os
from lib import *
side = os.environ.get("SIDE", "mine"); h = Home("home", os.environ["COZY_MINE" if side == "mine" else "COZY_RC"])
say(side, h.cozy("--version").out.strip()); h.start()
pkg = package(); h.cozy("package", "build", pkg, "--json")
word = lambda tag: f"CANARY-{tag}-{os.urandom(12).hex()}"

def web(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", h.port, timeout=180)
    c.request(method, path, json.dumps(body) if body is not None else None, {"content-type": "application/json", "idempotency-key": os.urandom(16).hex()})
    r = c.getresponse(); return r.status, r.read().decode()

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

# Re-encryption, three times over, then decrypted and encrypted again.
p = Project(h, "rotate")
for i in range(3):
    s = snapped(p, "5 rotate"); old = set(os.listdir(p.dir))
    p.passfile.write_text(f"probe-{os.urandom(8).hex()}")
    o = p.cozy("vault", "rotate", "--passphrase-file", p.passfile, "--recovery-out", T / f"rotate{i}.recovery", "--json"); say(f"rotate {o.ms:.0f} ms", o.out[-300:])
    check(f"5 rotate {i}: re-encrypted right after a run", o.code == 0, o); whole(p, s, f"5 rotate {i}")
    l = p.lock(); u = p.unlock(); check(f"5 rotate {i}: locks and unlocks", l.code == 0 and u.code == 0, f"{l}\n{u}"); whole(p, s, f"5 rotate {i} reopened")
s = snapped(p, "5 decrypt"); o = p.cozy("vault", "decrypt", "--json"); check("5 decrypt: right after a run", o.code == 0, o); whole(p, s, "5 decrypt")
s = snapped(p, "5 encrypt"); o = p.cozy("vault", "encrypt", "--passphrase-file", p.passfile, "--recovery-out", T / "encrypt.recovery", "--json"); check("5 encrypt: right after a run", o.code == 0, o); whole(p, s, "5 encrypt")
w = ran(p, "5 leak"); p.lock(); hit, seen = leaks(p.dir, w); check(f"5 encrypt: no plaintext after it locks ({seen} files)", not hit, hit)

# Renamed from the page, unlocked, right after a run; then moved by hand, locked; then moved by hand while unlocked.
for plain in (False, True):
    kind = "plain" if plain else "encrypted"
    p = Project(h, f"move-{kind}", plain); s = snapped(p, "5 rename"); id = (p.info or {}).get("id") or (p.info or {}).get("project_id")
    ids = h.cozy("project", "ls", "--json").json()
    if not id: id = next((x.get("id") for x in (ids.get("projects", ids) if isinstance(ids, dict) else ids or []) if str(x.get("path", x.get("root", ""))) == str(p.dir)), None)
    code, body = web("PUT", f"/v1/projects/{id}/name", {"name": f"renamed-{kind}"}); say("rename", code, body[:300])
    check(f"5 rename ({kind}): right after a run", code == 200, body); p.dir = p.dir.with_name(f"renamed-{kind}")
    if not plain: u = p.unlock(); check("5 rename: it unlocks", u.code == 0, u)
    whole(p, s, f"5 rename ({kind})"); s = snapped(p, "5 move")
    if not plain: check("5 move: it locks", p.lock().code == 0)
    elsewhere = T / "elsewhere"; elsewhere.mkdir(exist_ok=True); shutil.move(str(p.dir), elsewhere / p.dir.name); p.dir = elsewhere / p.dir.name
    if not plain: u = p.unlock(); check("5 move: it unlocks where it is now", u.code == 0, u)
    whole(p, s, f"5 move by hand ({kind})"); s = snapped(p, "5 copy")
    # Copied by hand: an encrypted one locked, a plain one as it is.
    if not plain: p.lock()
    subprocess.run(["cp", "-a", str(p.dir), str(p.dir) + "-copy"], check=True)
    c = Project.__new__(Project); c.h, c.passfile, c.dir = h, p.passfile, Path(str(p.dir) + "-copy")
    if not plain: u = c.unlock(); check("5 copy: the copy unlocks", u.code == 0, u)
    w = word("copy"); o = c.echo(w); check(f"5 copy ({kind}): the copy runs", o.code == 0 and w in o.out, o); say("the copy's runs", len(c.runs()), "of", len(s) + 1)
    if not plain: say("copy locks", c.lock().code); u = p.unlock(); say("the first unlocks", u.code, u.out[-300:], u.err[-300:])
    whole(p, s, f"5 copy ({kind}), the first")
    # Trashed right after a run, then put back.
    s = snapped(p, "5 trash"); ids = h.cozy("project", "ls", "--json").json(); say("projects", json.dumps(ids)[:600])
    code, body = web("DELETE", f"/v1/projects/{id}"); say("trash", code, body[:300]); check(f"5 trash ({kind}): right after a run", code == 200, body)
    try: gone = Path(json.loads(body)["trashed"])
    except Exception: gone = None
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
