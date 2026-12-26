"""cl-1743: which writes to the disk wait for each other between an answer's last word and its version: every fsync of Calcifer and of the engine,
by strace, with the file it's of and how long it took. On a disk where each takes its time, so that their order shows."""
from chat_disk_base import *
sh("sudo apt-get install -y -qq strace > /dev/null 2>&1 || { sudo apt-get update -qq; sudo apt-get install -y -qq strace > /dev/null; }")
def traced(g, kind, words):
    pids = [pid for pid, cmd in processes("cozy") if str(h.binary) in cmd or "/cozy" in cmd.split(" ")[0]]; out = T / "syncs.txt"; out.unlink(missing_ok=True)
    s = subprocess.Popen(["sudo", "strace", "-f", "-ttt", "-T", "-y", "-e", "trace=fsync,fdatasync,sync_file_range,syncfs,msync,pwrite64,pwritev,write,rename,renameat,renameat2,unlink,unlinkat,ftruncate,fallocate,openat,mkdir,mkdirat,link,linkat,ioctl", "-o", str(out), *[a for pid in pids for a in ("-p", str(pid))]], stderr=subprocess.DEVNULL); time.sleep(1.5)
    row = g.ask(kind, words, 180); sh("sudo pkill strace; true"); s.wait(); t = json.loads(sorted(SHOTS.glob(f"{g.p.dir.name}-{kind.replace(' ', '_')}-*.json"), key=lambda f: f.stat().st_mtime)[0 if len(ROWS) == 0 else -1].read_text()) if False else None
    heard = g.page.evaluate("() => window.__t"); last = max(at for at, _, d in heard["heard"] if "output_text.delta" in d); send = max(at for at, label, *_ in heard["seen"] if label == "Send"); first = min(at for at, _, d in heard["heard"] if "output_text.delta" in d)
    names = {pid: ("Calcifer" if "calcifer" in cmd else "engine" if "machine" in cmd or "engine" in cmd else cmd[-40:]) for pid, cmd in processes("cozy")}; tasks = {}
    for pid in names:
        try: tasks.update({int(t.name): names[pid] for t in Path(f"/proc/{pid}/task").iterdir()})
        except Exception: pass
    print(f"== {g.p.dir.name}, {kind}: Send {send - last:.0f} ms after the last word. Each sync from 50 ms before that word until Send:")
    n, bytes_ = 0, {}
    lines, open_ = [], {}
    for l in out.read_text(errors="replace").splitlines(): # a call another thread's came between is two lines
        if m := re.match(r"(\d+)\s+([\d.]+) (\w+)\((.*) <unfinished \.\.\.>$", l): open_[m[1]] = l[: -len(" <unfinished ...>")]; continue
        if m := re.match(r"(\d+)\s+[\d.]+ <\.\.\. \w+ resumed>(.*)$", l): l = open_.pop(m[1], "") + m[2]
        lines.append(l)
    lines.sort(key=lambda l: l.split()[1] if len(l.split()) > 1 else "")
    for l in lines:
        m = re.match(r"(\d+)\s+([\d.]+) (\w+)\((.*)\)\s+= (\S+).*<([\d.]+)>$", l)
        if not m: continue
        at, ms = float(m[2]) * 1000 - last, float(m[6]) * 1000
        if not -50 < at < send - last + 200: continue
        files = [f.replace(str(T), "")[-80:] for f in re.findall(r"<(/[^>]*)>", m[4])] + [f.replace(str(T), "")[-80:] for f in re.findall(r'"(/[^"]*)"', m[4])]; file = files[0] if files else "?"; sync = "sync" in m[3]
        if m[3] in ("pwrite64", "pwritev", "write") and m[5].isdigit() and file.count("/") > 1 and at < send - last: bytes_[file] = bytes_.get(file, 0) + int(m[5])
        if sync: n += 1
        if sync or ms > 8: print(f"   {at:7.0f} {ms:6.0f} ms  {tasks.get(int(m[1]), 'ended thread'):12} {m[3]:10} {m[5]:>7}  {' '.join(files)[-150:]}")
    print("   written until Send:", sorted(((b, f) for f, b in bytes_.items()), reverse=True)[:14])
    print("  ", n, "syncs"); return row
ALL = [project(True), project(False)]
with sync_playwright() as pw:
    for p in ALL:
        g = Chat(pw, p); g.ask("warm", "Hello."); g.ask("warm again", "Hello again."); disk(40)
        for i in range(2): traced(g, f"traced {i}", ASKS[i])
        disk(0); g.b.close()
told(); sys.exit(0)
