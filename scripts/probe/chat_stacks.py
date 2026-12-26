"""cl-1743: who asks for each sync between an answer's last word and its version: the stack of every fsync, by strace -k. A fast disk, so only the order counts."""
from chat_time import *
sh = lambda line: subprocess.run(["bash", "-euo", "pipefail", "-c", line], check=True, text=True, capture_output=True).stdout.strip()
sh("sudo apt-get update -qq; sudo apt-get install -y -qq strace binutils > /dev/null")
def traced(g, kind, words):
    pids = [pid for pid, cmd in processes("cozy") if str(h.binary) in cmd or "/cozy" in cmd.split(" ")[0]]; out = T / "stacks.txt"; out.unlink(missing_ok=True)
    s = subprocess.Popen(["sudo", "strace", "-f", "-k", "-ttt", "-T", "-y", "-e", "trace=fsync,fdatasync,syncfs", "-e", "signal=none", "-o", str(out), *[a for pid in pids for a in ("-p", str(pid))]], stderr=subprocess.DEVNULL); time.sleep(3)
    g.ask(kind, words, 280); time.sleep(6); sh("sudo pkill strace; true"); s.wait()
    heard = g.page.evaluate("() => window.__t"); last = max(at for at, _, d in heard["heard"] if "output_text.delta" in d); send = max(at for at, label, *_ in heard["seen"] if label == "Send"); first = min(at for at, _, d in heard["heard"] if "output_text.delta" in d)
    print(f"== {g.p.dir.name}, {kind}: words for {last - first:.0f} ms, Send {send - last:.0f} ms after the last", flush=True)
    text = subprocess.run(["c++filt"], input=out.read_text(errors="replace"), text=True, capture_output=True).stdout; calls = []
    for l in text.splitlines():
        if m := re.match(r"(\d+)\s+([\d.]+) (\w+)\(\d+<([^>]*)>", l): calls.append([float(m[2]) * 1000 - last, m[3], m[4].replace(str(T), "")[-70:], []])
        elif l.startswith(" >") and calls:
            f = re.sub(r"::h[0-9a-f]{16}|\+0x[0-9a-f]+|\[0x[0-9a-f]+\]", "", l.split("(", 1)[-1]).strip(" )")
            if re.search(r"\b(calcifer|engine|api|cozy\w*|tensorfs|platform)::", f) and "{{closure}}" not in f[-14:]: calls[-1][3].append(re.sub(r"<([^<>]*) as [^<>]*>", r"\1", f)[-90:])
    for at, call, file, stack in calls:
        when = "" if at > -400 else None
        if when is None and at < first - last - 3000: continue
        print(f"   {at:7.0f} {call:9} {file}\n             " + " < ".join(dict.fromkeys(stack[:14])), flush=True)
ALL = [project(True), project(False)]
with sync_playwright() as pw:
    for p in ALL:
        g = Chat(pw, p); g.ask("warm", "Hello."); g.ask("warm again", "Hello again."); traced(g, "stacks", ASKS[1]); g.b.close()
sys.exit(0)
