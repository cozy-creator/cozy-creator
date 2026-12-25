"""cl-1631: where a save's time goes: the calls that Calcifer makes for the disk during an edit of a plain project, this build and the RC in turn (strace), and the edit's time beside them."""
import os, re, statistics, collections
os.environ.update(KINDS="none", SIDES="rc", KIND="encrypted")
from pathlib import Path
exec((Path(__file__).with_name("enc_many.py")).read_text().split('\nfor side in os.environ.get("SIDES"')[0])
subprocess.run("command -v strace || sudo apt-get install -y -q strace", shell=True, stdout=subprocess.DEVNULL)
PS = {}
for side, h in HOMES.items(): h.start(); installed(h, Project(h, f"{side}-first", True)); PS[side] = Project(h, f"{side}-plain", True)
ALL = {s: collections.defaultdict(list) for s in HOMES}; EDITS = 40
for turn in range(6):
    for side in (("rc", "mine") if turn % 2 else ("mine", "rc")):
        h, p = HOMES[side], PS[side]; out = T / f"{side}-{turn}.strace"; s = subprocess.Popen(["sudo", "strace", "-f", "-y", "-ttt", "-T", "-e", "trace=fdatasync,fsync,sync_file_range,pwrite64,write,pread64,fcntl,openat,rename,renameat,ftruncate", "-o", str(out), "-p", str(h.pid())], stderr=subprocess.DEVNULL); time.sleep(1.5); marks = []
        for n in range(EDITS): began = time.time(); note(p, f"note{turn}x{n}", 10 + n * 37 % 600); marks.append((began, time.time()))
        time.sleep(1); sub = subprocess.run(["sudo", "pkill", "-INT", "strace"]); s.wait(); per = collections.defaultdict(lambda: [0, 0.0]); first = None; lines = subprocess.run(["sudo", "cat", str(out)], capture_output=True, text=True, errors="replace").stdout.splitlines()
        for l in lines:
            m = re.match(r"\d+\s+([\d.]+) (\w+)\((?:\d+<([^>]*)>|[^,]*)(.*)<([\d.]+)>$", l)
            if not m: continue
            at, call, name, rest, took = float(m[1]), m[2], m[3] or "", m[4], float(m[5])
            if not any(a <= at <= b for a, b in marks): continue
            name = re.sub(r"[0-9a-f]{12,}|\d{4,}", "#", name.split("/")[-1])[:40]
            if call in ("fdatasync", "fsync", "sync_file_range", "rename", "renameat", "ftruncate") or "project.db" in name or "store" in name: k = per[f"{call} {name}"]; k[0] += 1; k[1] += took
            else: k = per[call + " (rest)"]; k[0] += 1; k[1] += took
        ALL[side]["edit"].append(statistics.mean(b - a for a, b in marks) * 1e3)
        for k, (n, t) in per.items(): ALL[side][k].append((n / EDITS, t * 1e3 / EDITS))
        if turn == 1:
            a, b = marks[20]; say(f"{side}: one edit, {1e3 * (b - a):.1f} ms")
            for l in lines:
                m = re.match(r"\d+\s+([\d.]+) (.*)$", l)
                if m and a <= float(m[1]) <= b and re.search(r"sync|project\.db|rename", m[2]): say(f"  {1e3 * (float(m[1]) - a):7.2f} {re.sub(r'[^ (<]*/', '', m[2])[:150]}")
for side in ("rc", "mine"):
    say(f"{side}: an edit under strace takes {statistics.mean(ALL[side]['edit']):.1f} ms; per edit, calls and ms:")
    for k, v in sorted(((k, v) for k, v in ALL[side].items() if k != "edit"), key=lambda kv: -sum(t for _, t in kv[1])): say(f"  {k:48} {sum(n for n, _ in v) / 6:6.2f} {sum(t for _, t in v) / 6:8.3f}")
check("looked", True)
for h in HOMES.values(): h.kill(signal.SIGTERM)
finish()
