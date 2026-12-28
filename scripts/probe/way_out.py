"""cl-1833: why a render left its walk, as its box says it. The copy is a real one; the others are written into the project as Cozy keeps them."""
import sqlite3, shutil
from floor_page import *
boxes = {name: {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": f"a {name} at dawn"}} for name in ["boat", "pond", "tower", "bridge"]}
SAID = {
    "boat": ("unavailable", "not_sent", "None of this project's machines takes work now.", "Press Render again once one is back, or on a new rental."),
    "pond": ("unavailable", "not_sent", "Cozy stopped sending to its machine, because its last runs there failed the same way.", "Press Render to try again."),
    "tower": ("unavailable", "render_lost", "Cozy lost track of how this render was asked for, so it wasn't made.", "Press Render again."),
}
s = Page(150, **boxes); p = s.page
s.box("bridge"); s.render(); t = time.time()
while "GPU" not in p.inner_text("body") and time.time() - t < 90: p.wait_for_timeout(300)
say("bridge waits:", s.runs()); s.shot("way-0-bridge-waits")
s.h.kill(); time.sleep(2)
copy = s.p.dir.parent / "harbour copy"; shutil.copytree(s.p.dir, copy, symlinks=True)
db = sqlite3.connect(s.p.dir / "project.db")
say("rows:", db.execute("SELECT key, substr(record, 1, 200) FROM lock_assets").fetchall())
for name, (kind, code, message, remedy) in SAID.items():
    row = db.execute("SELECT record FROM lock_assets WHERE key = ?", (name,)).fetchone()
    record = json.loads(row[0]) if row else {"name": name, "kind": "image", "versions": []}
    record["failed"] = {"error": {"kind": kind, "code": code, "message": message, "remedy": remedy}}
    db.execute("INSERT OR REPLACE INTO lock_assets (key, record) VALUES (?, ?)", (name, json.dumps(record)))
db.commit(); db.close()
s.h.start(); s.p.cozy("status")
def shown(base, name, words, shot):
    s.base = base; s.box(name); t = time.time()
    while words not in p.inner_text("body") and time.time() - t < 20: p.wait_for_timeout(300)
    body = p.inner_text("body"); i = body.find(words); say(shot, body[max(0, i - 120):i + 260].replace("\n", " | ") if i >= 0 else body[:900].replace("\n", " | "))
    check(f"{shot}: said on its box", words in body); check(f"{shot}: can be rendered again", p.get_by_role("button", name=re.compile("^(Render|Retry)", re.I)).count() > 0); s.shot(shot)
p.goto(s.p.cozy("open", "--json").json()["url"]); p.locator(".canvas-root").wait_for(timeout=30000); s.base = p.url.split("?")[0].rstrip("/"); s.shot("way-1-canvas")
for n, (name, (_, _, message, _)) in enumerate(SAID.items()): shown(s.base, name, message[:40], f"way-{n + 2}-{name}")
o = subprocess.run([s.h.binary, "open", "--json"], cwd=copy, env=s.h.env(), text=True, capture_output=True); say(o.stdout[:300], o.stderr[:300])
p.goto(json.loads(o.stdout)["url"]); p.locator(".canvas-root").wait_for(timeout=30000)
shown(p.url.split("?")[0].rstrip("/"), "bridge", "another copy of this project", "way-5-bridge-in-the-copy")
s.end()
