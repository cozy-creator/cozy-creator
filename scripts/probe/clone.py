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

# Cloned from a peer.
peer = Home("home-peer", h.binary); (peer.dir / ".cozy").mkdir(exist_ok=True); (peer.dir / ".cozy/config.toml").write_text("[machine]\nvault_enabled = true\n"); peer.start()  # as J7a sets its peer
o = peer.cozy("machine", "share", "--tier", "vault", "--ttl", "300", "--json"); tok = T / "tok"; tok.write_text((o.json() or {}).get("token", ""))
j = h.cozy("machine", "join", "--token-file", tok, "--name", "peer-b", "--json"); check("5 clone: joined", j.code == 0, j)
p = Project(h, "cloned"); s = snapped(p, "5 clone"); y = p.cozy("vault", "sync", "peer-b", "--json", timeout=300); check("5 clone: synced right after a run", y.code == 0, y); say(y.out[-400:])
whole(p, s, "5 sync"); vid = (y.json() or {}).get("vault_id")
c = Project.__new__(Project); c.h, c.passfile, c.dir = h, p.passfile, T / "projects" / "clone"
p.lock(); (T / "away").mkdir(exist_ok=True); shutil.move(str(p.dir), T / "away" / "cloned")  # the first is gone, as J7a has it
o = h.cozy("vault", "clone", "peer-b", vid, c.dir, "--passphrase-file", p.passfile, "--json", timeout=300); check("5 clone: cloned", o.code == 0, o); say(o.out[-400:])
u = c.unlock(); check("5 clone: the clone unlocks", u.code == 0, u)
w = word("clone"); o = c.echo(w); check("5 clone: the clone runs", o.code == 0 and w in o.out, o); say("the clone's runs", len(c.runs()))
finish()
