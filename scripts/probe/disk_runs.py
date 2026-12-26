"""cl-1659: a disk refuses writes to a part of the engine's list of runs for a moment (device-mapper's `error` target), then all is well again, and the computer goes off. Is the list as it was? What it said was on the disk must be there. And does a stop reach its run while the disk refuses?"""
import re, sqlite3, threading
from lib import *
SIDES = os.environ.get("SIDES", "rc mine").split()
def sudo(*a, **k): return subprocess.run(["sudo", *map(str, a)], capture_output=True, text=True, **k)
def must(o): o.returncode and check("the disk is made", False, f"{o.args} {o.stderr}"); return o.stdout.strip()
class Disk:
    def __init__(s, name, at):
        s.name, s.at, image = name, at, T / f"{name}.ext4"; subprocess.run(["truncate", "-s", "6G", str(image)], check=True); s.loop = must(sudo("losetup", "-f", "--show", image)); s.size = (6 << 30) // 512; at.mkdir(exist_ok=True)
        must(sudo("dmsetup", "create", name, "--table", s.table([]))); must(sudo("mkfs.ext4", "-q", "-m", "0", f"/dev/mapper/{name}")); s.mount(); must(sudo("chown", os.getuid(), at))
    def table(s, bad):
        at, rows = 0, []
        for begin, end in sorted(bad): rows += [f"{at} {begin - at} linear {s.loop} {at}"] * (begin > at) + [f"{begin} {end - begin} error"]; at = end
        return "\n".join(rows + [f"{at} {s.size - at} linear {s.loop} {at}"])
    def set(s, bad): # nothing is written out for it, and the filesystem isn't told
        must(sudo("dmsetup", "load", s.name, "--table", s.table(bad))); must(sudo("dmsetup", "suspend", "--noflush", "--nolockfs", s.name)); must(sudo("dmsetup", "resume", s.name))
    def mount(s): must(sudo("mount", f"/dev/mapper/{s.name}", s.at))
    def off(s): # the computer goes off, but the disk gets all that Linux still has to write: only what it refused is missing
        for _ in range(20):
            o = sudo("umount", s.at)
            if o.returncode == 0: return
            sudo("fuser", "-km", s.at); time.sleep(0.3)
        check("the disk is let go", False, o.stderr)
def places(f, begin, end):
    """Where the bytes from `begin` to `end` of a file are on its disk, in sectors, by whole 4 KiB pages."""
    found = []
    for l in must(sudo("filefrag", "-e", "-b512", f)).splitlines():
        m = re.match(r"\s*\d+:\s*(\d+)\.\.\s*(\d+):\s*(\d+)\.\.\s*(\d+):", l)
        if m:
            a, b, c, _ = map(int, m.groups()); lo, hi = max(a, begin // 512), min(b + 1, end // 512)
            if hi > lo: found.append((c + lo - a, c + hi - a))
    return found
def ending(log):
    """Where a log's last whole save ends, by its salts, and how long the file is."""
    b = log.read_bytes(); page = int.from_bytes(b[8:12], "big"); at = end = 32
    while len(b) > 32 and at + 24 + page <= len(b) and b[at + 8:at + 16] == b[16:24] and b[at:at + 4] != b"\0" * 4: at += 24 + page; end = at if b[at - 24 - page + 4:at - 20 - page] != b"\0" * 4 else end
    return end, len(b)
def lost(): return [l for l in must(sudo("dmesg")).splitlines() if re.search(r"I/O error|lost async|lost page", l)]
def listed(db, to):
    """What the list of runs says, read from a copy: every table's rows. And whether it's sound."""
    shutil.rmtree(to, ignore_errors=True); to.mkdir()
    for end in ("", "-wal"):
        f = db.with_name(db.name + end); f.exists() and shutil.copy(f, to / f.name)
    try:
        c = sqlite3.connect(to / db.name, timeout=20); sound = [r[0] for r in c.execute("PRAGMA integrity_check").fetchall()[:3]]
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        rows = {t: sorted(map(repr, c.execute(f'SELECT * FROM "{t}"'))) for t in tables}; c.close(); return sound == ["ok"], rows, sound
    except Exception as e: return False, {}, repr(e)

(T / "projects").mkdir(exist_ok=True)
for side in SIDES:
    for turn in range(int(os.environ.get("TURNS", 8))):
        tag = f"{side} {turn}"; disk = Disk(f"d{side}{turn}", T / f"home-{side}-{turn}"); h = Home(f"home-{side}-{turn}", os.environ[f"COZY_{side.upper()}"]); package(h); h.start(); p = Project(h, f"{side}-{turn}", True)
        check(f"{tag}: a run answers", (o := p.echo("first")).code == 0, o); db = max(h.dir.rglob("executions.sqlite3"), key=lambda f: f.stat().st_mtime); log = db.with_name(db.name + "-wal"); n = 1
        while n < 400: # until it began anew in a file that has room on the disk
            end, size = ending(log)
            if size > 2_000_000 and end < 1_000_000: break
            p.echo(f"r{n} " + "x" * 6000); n += 1
        say(f"{tag}: {n} runs, the list's log ends at {end} of {size}")
        went = p.cozy("run", f"{T}/pkg/module.wasm/spin", "input=spin", "--detach", "--json"); number = (went.json() or {}).get("number") or (went.json() or {}).get("run", {}).get("number"); time.sleep(1)
        subprocess.run(["sync"]); end, size = ending(log); bad = places(log, end // 4096 * 4096 + 4096 * (turn % 2), min(size, end + 900_000)); before = lost()
        got = []; stop = threading.Event()
        def runs(k):
            i = 0
            while not stop.is_set(): o = p.echo(f"w{k}.{i}"); got.append((time.time(), o.code, o.ms, o)); i += 1
        disk.set(bad); began = time.time(); threads = [threading.Thread(target=runs, args=(k,), daemon=True) for k in range(2)]; [t.start() for t in threads]
        refuses = (0.4, 3, 0.1, 6)[turn % 4]
        if refuses >= 3:
            time.sleep(1); c = p.cozy("run", "cancel", number or "1", "--json", timeout=60); say(f"{tag}: stopped while the disk refuses: exit {c.code} in {c.ms:.0f} ms {(c.err or c.out)[-200:].strip()!r}")
            until = time.time() + 1.5; ended = None
            while time.time() < until and not ended: s = [r for r in p.runs() if str(r.get("number")) == str(number)]; ended = s and s[0].get("status") in ("canceled",) and time.time() - began
            _, rows, _ = listed(db, T / "then"); say(f"{tag}: the stopped run is shown as canceled after {ended} s, the disk refuses for {refuses} s; the engine's rows say {[re.findall(r"'(queued|starting|running|completed|failed|canceled)'", x)[:1] for x in rows.get('executions', [])]}; {sum(float(open(f'/proc/{h.pid()}/stat').read().rsplit(')', 1)[1].split()[i]) for i in (11, 12))} ticks of Calcifer's so far")
            t0 = float(open(f'/proc/{h.pid()}/stat').read().rsplit(')', 1)[1].split()[11]); time.sleep(0.5); say(f"{tag}: in half a second Calcifer works {float(open(f'/proc/{h.pid()}/stat').read().rsplit(')', 1)[1].split()[11]) - t0} ticks of 50")
        time.sleep(max(0, began + refuses - time.time())); disk.set([]); hit = lost()[len(before):]; healed = time.time(); during = [g for g in got if g[0] < healed]
        refuses < 3 and p.cozy("run", "cancel", number or "1", "--json", timeout=60); stop.set(); time.sleep(1); [t.join(60) for t in threads]
        say(f"{tag}: refused for {refuses} s, {len(hit)} errors in the kernel's log; {len(during)} runs came back meanwhile, {len(got)} in all, not well: {[(c, re.findall(r'"reason":\{.{0,400}', o.out)[:1]) for _, c, _, o in got if c][:3]}")
        if not check(f"{tag}: the disk refused a write", bool(hit)): h.kill(); disk.off(); continue
        last = p.echo("last"); check(f"{tag}: a run answers afterwards", last.code == 0, last); time.sleep(0.5)
        while any(r.get("status") in ("queued", "in_progress") for r in p.runs()) and time.time() < healed + 90: time.sleep(0.2)
        say(f"{tag}: every run is over {time.time() - healed:.1f} s after the disk is all right again")
        done = {r.get("number"): r.get("status") for r in p.runs()}; h.kill(); was_sound, was, why = listed(db, T / "was"); disk.off(); disk.mount(); sound, now, why = listed(db, T / "now")
        gone = {t: (len(rows), len(now.get(t, [])), len(set(rows) ^ set(now.get(t, [])))) for t, rows in was.items() if rows != now.get(t, [])}
        say(f"{tag}: before the computer goes off the list is sound {was_sound}, {sum(map(len, was.values()))} rows; after it sound {sound} {why}, {sum(map(len, now.values()))} rows; tables that differ (rows before, after, how many aren't in both): {gone}; log {ending(log)}")
        check(f"{tag}: the list of runs is as it was before the computer went off", sound and not gone, f"{why} {gone}")
        o = h.start(); check(f"{tag}: Cozy starts again", o.code == 0, o); r = p.echo("again"); check(f"{tag}: a run answers after the restart", r.code == 0, r)
        after = {r.get("number"): r.get("status") for r in p.runs()}; other = {n: (s, after.get(n)) for n, s in done.items() if after.get(n) != s}; check(f"{tag}: every run stands as it stood", not other, other)
        h.kill(signal.SIGTERM); disk.off(); sudo("dmsetup", "remove", "--force", disk.name); sudo("losetup", "-d", disk.loop); (T / f"{disk.name}.ext4").unlink(missing_ok=True)
finish()
