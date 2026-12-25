"""How large a project's log gets while edits come in bursts, or one after the other, and how much of it is in the database."""
import os, struct
os.environ.update(KINDS="none", SIDES="rc", KIND="encrypted")
from pathlib import Path
if os.environ.get("RELEASED"): # as "rc" the released one, and as "mine" today's RC
    import subprocess, tempfile
    to = Path(tempfile.mkdtemp()); url = "https://github.com/cozy-creator/cozy-creator/releases/download/v0.29.0/cozy-x86_64-unknown-linux-gnu.tar.gz"
    subprocess.run(f"curl -sSfL --max-time 300 {url} | tar -xz -C {to}", shell=True, check=True); own = next(f for f in to.rglob("cozy") if f.is_file()); os.environ.update(COZY_MINE=os.environ["COZY_RC"], COZY_RC=str(own))
    print("released:", subprocess.run([own, "--version"], text=True, capture_output=True).stdout.strip(), "as rc; the RC as mine:", subprocess.run([os.environ["COZY_MINE"], "--version"], text=True, capture_output=True).stdout.strip(), flush=True)
import signal
from lib import *
HOMES = {side: Home("home-" + side, os.environ[f"COZY_{side.upper()}"]) for side in ("rc", "mine")}; (T / "projects").mkdir(exist_ok=True)
class Own:
    """A plain project as 0.29.0 makes one too: it knows no `--no-open`."""
    def __init__(s, h, name): s.h = h; s.dir = T / "projects" / name; o = h.cozy("new", s.dir, "--unencrypted", "--json"); check(f"{name}: created", o.code == 0, o)
class Sealed(Project):
    """An encrypted one: its log is looked at in the open view."""
    def __init__(s, h, name): super().__init__(h, name); s.real = s.dir; s.seen = s.view(); check(f"{name}: it's open", s.seen is not None); s.page = CHROME.new_page(); s.page.goto(s.cozy("open", "--json").json()["url"]); s.page.wait_for_timeout(3000)
def note(p, name, size):
    o = subprocess.run([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), input=f'{name}:\n  kind: text\n  text: "{name} {"x" * size}"\n', text=True, capture_output=True, timeout=90); return o.returncode, (o.stdout + o.stderr)[-400:]
def index(p):
    """The log's pages that count, and how many of them the database has, by SQLite's index beside it."""
    try: b = open(getattr(p, "seen", p.dir) / "project.db-shm", "rb").read(136)
    except OSError: return None
    return struct.unpack_from("<I", b, 16)[0], struct.unpack_from("<I", b, 96)[0]
def log(p): f = getattr(p, "seen", p.dir) / "project.db-wal"; return f.stat().st_size / 1e6 if f.exists() else 0
most = {}
from playwright.sync_api import sync_playwright
CHROME = sync_playwright().start().chromium.launch(channel="chrome")
for h in HOMES.values(): h.start()
for how, burst, pause in ((f"{how} ({pause} s)" if pause else how, burst, pause) for how, burst, pause in (("one after the other", 10, 0), ("bursts of three", 3, .3), ("bursts of three", 3, 1))):
    PS = {side: Sealed(h, f"{side}-{how}".replace(" ", "-").replace("(", "").replace(")", "").replace(".", "")) for side, h in HOMES.items()}; began = time.time(); sizes = {side: [] for side in PS}; took = {side: [] for side in PS}; begun = {side: [] for side in PS}; n = 0
    while time.time() - began < 180:
        n += 1
        for side, p in list(PS.items())[::1 if n % 2 else -1]:
            for i in range(burst):
                was = index(p); t = time.time(); code, why = note(p, f"note{n}x{i}", 300); took[side].append((time.time() - t) * 1e3); assert code == 0, why
                now = index(p); anew = was and now and now[0] < was[0]; begun[side].append(took[side][-1]) if anew else None
                if took[side][-1] > 100: say(f"  {how}, {side}, {time.time() - began:.1f} s in, edit {n}x{i}: {took[side][-1]:.0f} ms, the log's pages and copied {was} to {now}")
            time.sleep(pause)
        for side, p in PS.items(): sizes[side].append(log(p))
        if n % 25 == 0: say(f"{how}, {n * burst} edits:", *[f"{side} log {log(p):.1f} MB, pages and copied {index(p)}, database {(getattr(p, 'seen', p.dir) / 'project.db').stat().st_size / 1e6:.1f} MB;" for side, p in PS.items()])
    for p in PS.values(): p.page.close()
    for side in PS: most[how, side] = max(sizes[side]); t = sorted(took[side]); say(f"{how}, {side}: an edit takes {t[len(t) // 2]:.1f} ms at the median, {t[len(t) * 9 // 10]:.1f} at the 90th percentile, {t[len(t) * 99 // 100]:.1f} at the 99th, the longest {', '.join(f'{x:.0f}' for x in t[-6:])}")
    for side in PS: b = sorted(begun[side]); say(f"  {side}: the log began anew in {len(b)} edits, which took {b[len(b) // 2] if b else 0:.0f} ms at the median, the longest {', '.join(f'{x:.0f}' for x in b[-5:])}")
    say(f"{how}: {n * burst} edits each; the log at most:", {side: f"{max(s):.1f} MB" for side, s in sizes.items()})
say("at most, MB:", {f"{how}, {side}": round(size, 1) for (how, side), size in most.items()})
for h in HOMES.values(): h.kill(signal.SIGTERM)
finish()
