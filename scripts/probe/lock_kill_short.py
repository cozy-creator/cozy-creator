"""cl-1623 on #6007: what serves a project's view is killed in the middle of its runs and saves, as a lock does that leaves a run, many times. Does it open again, is every edit there, are both databases sound, and does it say that nothing was damaged?"""
import os, random, sqlite3, threading
os.environ.update(KINDS="none", SIDES="rc", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
random.seed(1623); LEFT = "in the middle of a step"
def note(p, name): o = subprocess.run([p.h.binary, "apply", "-f", "-"], cwd=p.dir, env=p.h.env(), input=f'{name}:\n  kind: text\n  text: "{name} {"x" * random.randrange(4000)}"\n', text=True, capture_output=True, timeout=90); return o.returncode
def sound(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=20); said = c.execute("PRAGMA integrity_check").fetchone()[0]; c.close(); return said
busy = [subprocess.Popen(["sh", "-c", "while :; do :; done"]) for _ in range(6)] # a run then takes long to stop
for side in ("rc", "mine"):
    h = HOMES[side]; h.start(); p = Project(h, f"{side}-locked"); saved, count, took, lines, damage, aside = [], {}, [], [], 0, 0
    def c(what, ok, detail=""):
        a = count.setdefault(what, [0, 0]); a[0] += bool(ok); a[1] += 1
        if not ok: say(f"{side}: not {what}:", str(detail)[:700])
    for turn in range(int(os.environ.get("TURNS", 3))):
        spin = p.cozy("run", f"{T}/pkg/module.wasm/spin", f"input=spin{turn}", "--detach", "--json"); stop = threading.Event()
        def runs(n):
            k = 0
            while not stop.is_set(): p.echo(f"t{turn}n{n}k{k}"); k += 1
        threads = [threading.Thread(target=runs, args=(n,)) for n in range(3)]; [t.start() for t in threads]
        def edits():
            k = 0
            while not stop.is_set():
                name = f"e{turn}x{k}"; k += 1
                if note(p, name) == 0: saved.append(name)
        e = threading.Thread(target=edits); e.start(); time.sleep(1 + random.random() * 3)
        t = time.time(); found = processes("securefs", str(p.dir)); [os.kill(pid, signal.SIGKILL) for pid, _ in found]; c("something serves the view", found); took.append((time.time() - t) * 1e3); lines.append(""); stop.set(); t0 = time.time(); phase = lambda what: say(f"{side} {turn}: {what} after {time.time() - t0:.1f} s"); was = None
        for _ in range(240):
            v = p.vault(); now = (v.get("state"), v.get("holding"), v.get("held_by"), v.get("next"), any(t.is_alive() for t in threads), e.is_alive())
            if now != was: phase(f"vault {now}"); was = now
            if v.get("state") == "locked": break
            time.sleep(.5)
        [t.join() for t in threads]; phase("the runs' commands ended"); e.join(); phase("the edits' command ended")
        for _ in range(60):
            if p.vault().get("state") == "locked": break
            time.sleep(.5)
        phase("looked at"); c("is locked", p.vault().get("state") == "locked", p.vault()); o = p.unlock(); phase("unlock answered"); c("unlocks", o.code == 0, o)
        if o.code: break
        said = str((p.cozy("status", "--json").json() or {}).get("warnings")); damage += "damaged" in said; "damaged" in said and say(f"{side}: says", said[:500])
        there = [n["name"] for n in (p.cozy("get", "--json", timeout=60).json() or {}).get("nodes", [])] if not isinstance((p.cozy("get", "--json", timeout=60).json() or {}).get("nodes"), dict) else list(p.cozy("get", "--all", "--json", timeout=60).json()["nodes"])
        gone = [n for n in saved if n not in there]; c("every saved edit is there", not gone, gone[:9]); view = p.view()
        for db in [view / "project.db", *view.rglob("objects.sqlite3")]: s = sound(db); c(f"{db.name} is sound", s == "ok", s)
        kept = [f.name for f in view.rglob("*.damaged-*")]; aside += bool(kept); kept and say(f"{side}: kept", kept); [f.unlink() for f in view.rglob("*.damaged-*")]; o = p.echo(f"after{turn}"); c("it runs", o.code == 0, o); phase("turn done")
    left = sum(LEFT in l for l in lines); took.sort(); say(f"{side}: " + ", ".join(f"{k} {a} of {b}" for k, (a, b) in count.items()) + f"; {len(saved)} edits saved; a lock takes {took[len(took) // 2]:.0f} ms at the median, the longest {took[-1]:.0f}; {damage} said that something was damaged, {aside} kept files aside"); say("  as one:", next((l for l in lines if LEFT in l), lines[-1])[:600])
    for k, (a, b) in count.items(): check(f"{side}: {k} {b} times", a == b, f"{a} of {b}")
    h.kill(signal.SIGTERM)
[b.kill() for b in busy]; finish()
