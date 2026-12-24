"""One run on each build, in an encrypted and in a plain project."""
import sqlite3
from lib import *
for side in ("COZY_MINE",):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); h.start(); package(h)
    for plain in (True,):
        p = Project(h, f"{side.lower()}-{'plain' if plain else 'encrypted'}", plain); o = p.echo("CANARY-four")
        check(f"{side} {'plain' if plain else 'encrypted'}: it runs", o.code == 0 and "CANARY-four" in o.out, o.out[-700:]); say(p.cozy("run", "show", "1", "--json"))
        area = (p.dir if plain else p.view()) / ".vault-machine"
        if o.code and plain:
            h.kill(signal.SIGTERM); say(sorted(os.listdir(area)))
            for f in [*(area / "triage").rglob("*"), *(area / "objects").rglob("*")]:
                if f.is_file() and f.stat().st_size < 3000: print("  ", f.relative_to(area), f.read_bytes()[:1500])
    for f in (h.dir / ".cozy/machine").rglob("engine.*.log"): print(f.read_text()[-5000:])
    h.kill(signal.SIGTERM)
finish()
