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

finish()
