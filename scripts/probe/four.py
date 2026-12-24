"""One run on each build, in an encrypted and in a plain project."""
import sqlite3
from lib import *
for side in ("COZY_MINE", "COZY_RC"):
    h = Home("home-" + side.lower().split("_")[1], os.environ[side]); h.start(); package(h)
    for plain in (False, True):
        p = Project(h, f"{side.lower()}-{'plain' if plain else 'encrypted'}", plain); o = p.echo("CANARY-four")
        check(f"{side} {'plain' if plain else 'encrypted'}: it runs", o.code == 0 and "CANARY-four" in o.out, o.out[-700:]); say(p.cozy("run", "show", "1", "--json"))
        area = (p.dir if plain else p.view()) / ".vault-machine"
        if o.code and plain:
            h.kill(signal.SIGTERM); say(sorted(os.listdir(area)))
            for f in (area / "journal").glob("*") if (area / "journal").exists() else []: b = json.loads(f.read_text()); print("  ", b["context"], base64.b64decode(b["payload"])[:700])
            for row in sqlite3.connect(area / "objects.sqlite3").execute("select context,substr(body,1,700) from payloads") if side == "COZY_MINE" else []: print("  ", *row)
    for f in (h.dir / ".cozy/machine").rglob("engine.*.log"): print(f.read_text()[-5000:])
    h.kill(signal.SIGTERM)
finish()
