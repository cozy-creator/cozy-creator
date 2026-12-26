"""cl-1743: reads a chat_waits log. waits_read.py <job log> [plain|encrypted]: who waited for the disk, by ms after the last word, and how many before the first word and after the last."""
import re, sys
def short(name):
    n = re.sub(r'<<?([^<>]*?)(?: as [^<>]*)?>', r'\1', name); n = re.sub(r'::<.*', '', n); n = re.sub(r'::\{closure#\d+\}', '', n).strip('<>')
    return n.replace('project::folder::Folder::', 'F::').replace('project::', 'p::')
SKIP = re.compile(r'flush_turn|store::blocking|acted|act_outer|^F::act$|Option|Result|^core|write_past|wrote_past')
SIDE = re.compile(r'purge_run_artifacts|needed_objects|Lifecycle') # beside the answer, so nobody waits in line for them
rows, now = {}, None
for l in open(sys.argv[1], errors='replace'):
    l = l[29:].rstrip()
    if l.startswith('=='): now = l[3:].split(':')[0] if l.startswith('== ') else None; rows.setdefault(now, []) if now else None; continue
    m = re.match(r'\s*(-?\d+) (\d+) ms (\S+ ?\S*) ?(\S*) \| (.*)', l) if now else None
    if m: rows[now].append((int(m[1]), int(m[2]), m[3].strip(), m[5]))
for run, got in rows.items():
    if len(sys.argv) > 2 and not run.startswith(sys.argv[2]): continue
    sync = [r for r in got if 'SYNC' in r[2]]; after = [r for r in sync if r[0] > -20]; line = [r for r in after if not SIDE.search(r[3])]
    print(f"== {run}: {len(sync) - len(after)} waits before the first word, {len(after)} after the last, {len(line)} of them in line, over after {max((r[0] + r[1] for r in line), default=0)} ms")
    for at, took, what, who in got:
        names = [n for n in dict.fromkeys(short(x) for x in who.split(' < ')) if n and not SKIP.search(n)]
        print(f"{at:>6} {took:>4} {what:24} {' < '.join(names)[:200]}")
