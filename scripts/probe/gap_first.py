"""cl-1623: what the new build ("mine") makes of a project that today's RC, or 0.29.0, left with a gap in its log on a disk that refused a save; of one whose database begins with a block that a power loss tore; and what those two make of a log that the new build wrote."""
import hashlib, tempfile
from pathlib import Path
exec((Path(__file__).with_name("disk_error.py")).read_text().split('\nfor side in SIDES:')[0])
SHOTS = T / "damaged"; SHOTS.mkdir(parents=True, exist_ok=True)
to = Path(tempfile.mkdtemp()); url = "https://github.com/cozy-creator/cozy-creator/releases/download/v0.29.0/cozy-x86_64-unknown-linux-gnu.tar.gz"
subprocess.run(f"curl -sSfL --max-time 300 {url} | tar -xz -C {to}", shell=True, check=True); OLD = next(f for f in to.rglob("cozy") if f.is_file())
BUILDS = {"mine": os.environ["COZY_MINE"]}
for b in BUILDS.values(): say(subprocess.run([b, "--version"], text=True, capture_output=True).stdout.strip())
def files(p): return {str(f.relative_to(p.dir)): hashlib.sha256(f.read_bytes()).hexdigest()[:12] + f" {f.stat().st_size}" for f in sorted(p.dir.rglob("*")) if f.is_file() and not f.is_symlink() and ".vault-runtime" not in f.parts and (f.name.startswith("project.db") or "project.vault.data" in f.parts)}
class Own(Project):
    """0.29.0 knows no `--no-open`."""
    def __init__(s, h, name, plain):
        s.h = h; s.dir = P / name; s.passfile = T / f"{name}.pass"; s.passfile.write_text(f"probe-{os.urandom(8).hex()}"); s.recovery = T / f"{name}.recovery"; s.plain = plain
        o = h.cozy("new", s.dir, "--unencrypted", "--json") if plain else h.cozy("new", s.dir, "--passphrase-file", s.passfile, "--recovery-out", s.recovery, "--json"); check(f"{name}: created", o.code == 0, o)
def root(p): return p.dir if p.plain else p.view()
def stored(p, name): # the file that has it on the disk
    if p.plain: return p.dir / name
    size = (p.view() / name).stat().st_size; want = 16 + size // 4096 * 4124 + (size % 4096 + 28 if size % 4096 else 0)
    same = [f for f in (p.dir / "project.vault.data").rglob("*") if f.is_file() and f.stat().st_size == want]; return same[0] if len(same) == 1 else None
def opened(h, p, tag, shot=None):
    h.start(); u = None if p.plain else p.unlock(); there, err = boxes(p); w = str((p.cozy("status", "--json").json() or {}).get("warnings"))[:700]
    say(f"{tag}: opens {there is not None}", "" if there is not None else (err, u and (u.err or u.out)[-9000:]), "warnings", w)
    if shot:
        page = CHROME.new_page(viewport={"width": 1440, "height": 900}); o = p.cozy("open", "--json", timeout=60); o.json() and page.goto(o.json().get("url") or f"http://127.0.0.1:{h.port}"); page.wait_for_timeout(6000)
        try: page.locator(".project-warnings-btn").first.click(timeout=3000); page.wait_for_timeout(500)
        except Exception: pass
        page.screenshot(path=str(SHOTS / f"{shot}.png")); say("  the page says:", re.sub(r"\s+", " ", page.evaluate("document.body.innerText"))[:900]); page.close()
    return there, w
def begun(by, tag, plain, edits=6):
    disk = Disk(re.sub(r"\W", "", f"g{tag}")); h = Home(f"home-{by}-{tag}", BUILDS[by]); h.start(); p = Own(h, tag, plain); names, saved = [], []
    page = CHROME.new_page(); u = (p.cozy("open", "--json").json() or {}).get("url"); u and page.goto(u); time.sleep(2)
    for n in range(edits): c, said = edit(p, f"e{n}"); c or saved.append(f"e{n}")
    return disk, h, p, saved, page
MINE = lambda tag: Home(f"home-new-{tag}", BUILDS["mine"])
def with_mine(p, h): p.h = h; return p
# 1. A gap that an earlier build left.
PART = "first"
for by in () if PART else ("rc",):
    for plain in (True, False):
        tag = f"gap-{by}-{'plain' if plain else 'encrypted'}"
        for turn in range(6):
            disk, h, p, saved, page = begun(by, f"{tag}-{turn}", plain); log = root(p) / "project.db-wal"; subprocess.run(["sync"]); end, size = ending(log); begin = end // 4096; f = stored(p, "project.db-wal")
            first, last = (begin * 4096, size) if plain else (((16 + begin * 4124) // 4096 + 1) * 4096, 16 + size // 4096 * 4124 // 4096 * 4096)
            bad = places(f, first, last) if f else []; disk.set(bad); met = [edit(p, f"r{n}") for n in range(2)]; disk.set([]); saved += [f"r{n}" for n, (c, _) in enumerate(met) if c == 0]
            for n in range(9): c, _ = edit(p, f"a{n}"); c or saved.append(f"a{n}")
            subprocess.run(["sync"]); two = [str(x.relative_to(p.dir)) for x in (stored(p, "project.db"), stored(p, "project.db-wal")) if x]; check(f"{tag}: where the database and its log are stored", len(two) == 2, two); page.close(); cut(h, p); disk.mount(); was = files(p); copy = T / f"copy-{tag}-{turn}"; shutil.copytree(p.dir, copy, symlinks=True, ignore=shutil.ignore_patterns(".vault-runtime"))
            say(f"{tag}: refused {bad}; while it refused {[c for c, _ in met]}; {len(saved)} reported as saved")
            new = MINE(f"{tag}-{turn}"); there, w = opened(new, with_mine(p, new), f"{tag}, by the new build", f"{tag}-{turn}"); missing = [n for n in saved if n not in (there or [])]; now = files(p)
            say(f"  {len(missing) if there is not None else '?'} of {len(saved)} missing {missing[:3]}..{missing[-1:]}; files before {was}; now {now}")
            if there is None: say("  changed:", [(k, v, now.get(k)) for k, v in was.items() if now.get(k) != v]); check(f"{tag}: it stays shut, and the database and its log are as they were", all(now.get(k) == was[k] for k in two), two)
            else: check(f"{tag}: it opens, and what is missing is told, with both files kept", not missing or ("missing" in w and (plain and any("damaged" in k for k in now) or not plain)), (missing, w)); c, said = edit(p, "last"); check(f"{tag}: it takes an edit", c == 0, said)
            gap = there is None or bool(missing); cut(new, p); disk.end()
            if gap: break
        check(f"{tag}: there was a gap", gap)
# 2. The database's first block, torn while a checkpoint wrote it: the log still has all of the page.
for by in ("mine",):
    tag = f"first-block-{by}"; disk, h, p, saved, page = begun(by, tag, False, 6); log = root(p) / "project.db-wal"; ones = 0
    for n in range(60): # until the log has the first page, as when a checkpoint is about to write it
        c, _ = edit(p, f"g{n}", 9000); c or saved.append(f"g{n}"); b = log.read_bytes(); step = 24 + int.from_bytes(b[8:12], "big"); ones = sum(b[at:at + 4] == b"\0\0\0\1" and b[at + 8:at + 16] == b[16:24] for at in range(32, len(b) - step, step))
        if ones: break
    subprocess.run(["sync"]); f = stored(p, "project.db") # the page stays: without it the project closes, and with it its log is empty
    say(f"{tag}: its log has the first page {ones} times; stored in {f}"); cut(h, p); page.close(); disk.mount()
    with open(f, "r+b") as raw: raw.seek(16 + 2000); x = raw.read(64); raw.seek(16 + 2000); raw.write(bytes(255 - b for b in x))
    there, w = opened(h, p, tag, tag); check(f"{tag}: it opens with all that was saved", there is not None and all(n in there for n in saved), (saved, there)); [say("  LOG", f, f.read_text(errors="replace")[-60000:]) for f in (h.dir / ".cozy").rglob("*.log*") if f.is_file()]; cut(h, p); disk.end()
# 3. A log that the new build wrote, never closed, read by the others and by SQLite alone.
for by in () if PART else ("rc",):
    for plain in (True, False):
        tag = f"new-log-{by}-{'plain' if plain else 'encrypted'}"; disk, h, p, saved, page = begun(by, tag, plain, 3); page.close(); plain or p.lock(); h.kill(signal.SIGTERM); time.sleep(1); new = MINE(tag); new.start(); with_mine(p, new); plain or p.unlock()
        for n in range(8): c, said = edit(p, f"n{n}"); c or saved.append(f"n{n}"); c and say("  refused:", said)
        log = root(p) / "project.db-wal"; b = log.read_bytes(); step = 24 + int.from_bytes(b[8:12], "big"); at, ends, last = 32, [], None
        while at + step <= len(b) and b[at + 8:at + 16] == b[16:24]:
            one = b[at:at + 8] + b[at + 24:at + step]; ended = b[at + 4:at + 8] != b"\0" * 4
            if ended and one == last: ends[-1] += 1
            elif ended: ends.append(1)
            last = one if ended else None; at += step
        say(f"{tag}: how often each save ends in the log: {ends}"); check(f"{tag}: three times each", ends and all(n == 3 for n in ends), ends)
        if plain:
            for name in ("project.db", "project.db-wal"): shutil.copy(p.dir / name, T / f"{tag}-{name}")
            os.rename(T / f"{tag}-project.db", T / f"{tag}.db"); os.rename(T / f"{tag}-project.db-wal", T / f"{tag}.db-wal"); c = sqlite3.connect(T / f"{tag}.db"); check(f"{tag}: SQLite alone finds it sound", c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]); c.close()
        cut(new, p); disk.mount(); there, w = opened(h, with_mine(p, h), tag, tag); check(f"{tag}: the earlier build opens it with all that was saved", there is not None and all(n in there for n in saved), (saved, there)); cut(h, p); disk.end()
finish()
