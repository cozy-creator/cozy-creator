"""cl-1637: the disk refuses writes for a moment (device-mapper's `error` target) while Cozy downloads a model, brings a run's outputs or takes a file into a project. What does Cozy say, and what is on the disk under the right names?"""
import array, hashlib, re
from lib import *
SIDES = os.environ.get("SIDES", "rc mine").split(); CASES = os.environ.get("CASES", "model output-plain output-encrypted put-plain put-encrypted").split(); MODEL = os.environ.get("MODEL", "fal/auraface")
def sudo(*a, **k): return subprocess.run(["sudo", *map(str, a)], capture_output=True, text=True, **k)
def must(o): o.returncode and check("the disk is made", False, f"{o.args} {o.stderr}"); return o.stdout.strip()
class Disk:
    def __init__(s, name, at, gb=4):
        s.name, s.at, image = name, at, T / f"{name}.ext4"; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{gb}G", str(image)], check=True); s.loop = must(sudo("losetup", "-f", "--show", image)); s.size = (gb << 30) // 512
        must(sudo("dmsetup", "create", name, "--table", s.table([]))); must(sudo("mkfs.ext4", "-q", "-m", "0", f"/dev/mapper/{name}")); must(sudo("mount", f"/dev/mapper/{name}", at)); must(sudo("chown", os.getuid(), at))
    def table(s, bad):
        at, rows = 0, []
        for begin, end in sorted(bad): rows += [f"{at} {begin - at} linear {s.loop} {at}"] * (begin > at) + [f"{begin} {end - begin} error"]; at = end
        return "\n".join(rows + [f"{at} {s.size - at} linear {s.loop} {at}"] * (at < s.size))
    def set(s, bad): # nothing is written out for it, and the filesystem isn't told
        must(sudo("dmsetup", "load", s.name, "--table", s.table(bad))); must(sudo("dmsetup", "suspend", "--noflush", "--nolockfs", s.name)); must(sudo("dmsetup", "resume", s.name))
    def free(s, spare=0): # `spare` blocks at the beginning of each stay sound, since a file that grows a little goes there; where a new large file goes: free places of 4 MB and more, in sectors
        o = must(sudo("dumpe2fs", f"/dev/mapper/{s.name}")); runs = [tuple(map(int, r.split("-"))) for l in o.splitlines() if l.strip().startswith("Free blocks:") for r in re.findall(r"\d+-\d+", l)]
        return [((a + spare) * 8, (b + 1) * 8) for a, b in runs if b - a >= 1024 + spare]
    def end(s): sudo("fuser", "-km", s.at); time.sleep(0.3); sudo("umount", "-l", s.at); sudo("dmsetup", "remove", "--force", s.name); sudo("losetup", "-d", s.loop); (T / f"{s.name}.ext4").unlink(missing_ok=True)
def places(f, begin, end):
    found = []
    for l in must(sudo("filefrag", "-e", "-b512", f)).splitlines():
        m = re.match(r"\s*\d+:\s*(\d+)\.\.\s*(\d+):\s*(\d+)\.\.\s*(\d+):", l)
        if m:
            a, b, c, _ = map(int, m.groups()); lo, hi = max(a, begin // 512), min(b + 1, end // 512)
            if hi > lo: found.append((c + lo - a, c + hi - a))
    return found
def drop(): subprocess.run(["sync"]); must(sudo("sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"))
def lost(): # and which files they were of
    return [l for l in must(sudo("dmesg")).splitlines() if re.search(r"writing to inode|lost async page write|lost sync page write", l)]
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as r:
        while b := r.read(1 << 20): h.update(b)
    return h.hexdigest()
def walk(root, want):
    for d, _, names in os.walk(root):
        for n in names:
            f = Path(d) / n
            try:
                if f.is_file() and not f.is_symlink() and want(f): yield f
            except OSError: pass
def logs(h, words): # what Calcifer and the machine say of it in their logs
    found = []
    for f in walk(h.dir / ".cozy", lambda f: ".log" in f.name): found += [f"{f.name}: {l[-330:]}" for l in f.read_text(errors="replace").splitlines() if re.search(words, l)]
    return found[-8:]
ERR = r"nput/output error|os error 5|not made durable|disk failed|disk refused"

def model(side):
    """The largest file of the model has 64 KB refused, at another place in each try. Each try begins with an empty store."""
    h = Home(f"home-model-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); root = T / f"store-{side}"; disk = Disk(f"dmodel{side}", root); o = h.cozy("config", "set", "machine.store", root); o.code and check("the store's place is set", False, o); ends = {}
    def stored():
        drop(); blobs = list(walk(root, lambda f: re.fullmatch(r"[0-9a-f]{64}", f.name) and "blobs" in f.parts)); return len(blobs), [f"{f.name[:12]} ({f.stat().st_size} bytes)" for f in blobs if sha(f) != f.name]
    def install(aim=None):
        q = h.popen("model", "install", MODEL, "--on", "local", "--json"); t = time.time(); bad = None; seen = len(lost())
        while q.poll() is None and time.time() - t < 240:
            if aim and not bad:
                big = max(walk(root, lambda f: f.name.startswith("partial-") and not f.name.endswith(".held") and f.stat().st_size >= 48 << 20), key=lambda f: f.stat().st_size, default=None)
                if big and (bad := places(big, aim, aim + (64 << 10))): disk.set(bad)
            time.sleep(0.002)
        q.poll() is None and q.kill(); out, err = q.communicate(); disk.set([]); return q.returncode, out + err, len(lost()) - seen
    for n in range(24):
        h.start(); aim = (2, 4, 6, 18, 20, 22, 34, 36)[n % 8] << 20; code, said, refused = install(aim); count, wrong = stored()
        why = re.findall(r'"message":"([^"]*)"', said)[:1]; end = "no write was refused" if not refused else f"exit {code}, {'wrong bytes under a right name' if wrong else 'no wrong file'}"; ends[end] = ends.get(end, 0) + 1
        say(f"{side}, model, try {n}, 64 KB from {aim >> 20} MB: {end}; {count} files", wrong, *(w[:260] for w in why)); again = None
        if refused and n < 8: code, said, _ = install(); count, wrong = stored(); say(f"  asked again on the sound disk: exit {code}, {len(wrong)} of {count} files wrong")
        h.kill(); time.sleep(0.5); [shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink() for d in root.iterdir() if d.name != "lost+found"]
    check(f"{side}, model: {ends}", not any("wrong bytes" in e for e in ends), ends); disk.end()

def big(h):
    d = T / f"big-{h.dir.name}"; d.mkdir(exist_ok=True); shutil.copy(HERE / "big.wasm", d / "module.wasm")
    (d / "cozy.toml").write_text('[package]\nname = "journeys/big"\nversion = "0.1.0"\nsummary = "Answers with seven files of 32 MB"\n\n[[functions]]\nname = "big"\naccelerator = false\n[functions.request]\nfields = [{ name = "input", type = "str", wire = "required" }]\n[functions.result]\nfields = [' + ", ".join('{ name = "f%d", type = { asset = "video" } }' % i for i in range(7)) + "]\n")
    o = h.cozy("package", "build", d, "--json"); o.code and check("the package builds", False, o); shutil.copy(d / "manifest.json", d / "interface.json"); return d
def expected(n): return {hashlib.sha256(array.array("Q", range((n << 32) + (i << 22), (n << 32) + ((i + 1) << 22))).tobytes()).hexdigest() for i in range(7)}
def project(side, case, kind, gb=4):
    h = Home(f"home-{case}-{side}", os.environ["COZY_RC" if side == "rc" else "COZY_MINE"]); disk = Disk(f"d{case}{side}{kind}", T / "projects", gb); h.start(); p = Project(h, f"{side}-{case}-{kind}", kind == "plain"); root = p.dir if kind == "plain" else p.view()
    for i in range(12): subprocess.run([h.binary, "apply", "-f", "-"], cwd=p.dir, env=h.env(), input=f'n{i}:\n  kind: text\n  text: "{"x" * 9000}"\n', text=True, capture_output=True, timeout=90)
    subprocess.run(["sync"]); return h, disk, p, root
def f_parts(p): return Path(p).parts
def joined(ranges):
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(b, out[-1][1]))
        else: out.append((a, b))
    return out
def backing(disk): return [f for f in walk(disk.at, lambda f: "project.vault.data" in f.parts and ".vault-runtime" not in f.parts and f.stat().st_size >= 8 << 20)] # an encrypted project's files as they are on the disk
def refuse(disk, q, when, pid=None, late=90):
    """From the moment that `when` says where (or that nothing new shall get to the disk) until the kernel has lost a write."""
    seen, on, off = len(lost()), None, None; t = time.time()
    while time.time() - t < late and (q.poll() is None or (on and not off)):
        if not on and (aim := when()) is not None:
            if pid: os.kill(pid, signal.SIGSTOP)
            disk.set(aim or disk.free()); on = time.time() - t
            if pid: os.kill(pid, signal.SIGCONT)
        if on and not off and len(lost()) > seen: time.sleep(0.2); disk.set([]); off = time.time() - t
        time.sleep(0.002 if not on else 0.05)
    disk.set([]); told = lost()[seen:]; say("  the kernel:", told[:3], {i: sudo("find", disk.at, "-xdev", "-inum", i).stdout.strip()[-110:] for i in set(re.findall(r"inode (\d+)", " ".join(told)))}); return len(told), on, off
def middle(root, known, least):
    """64 KB in the middle of the new file, if it has its places already. All that is free, if it hasn't."""
    new = [f for f in walk(root, lambda f: str(f) not in known and f.stat().st_size >= least)]
    if not new: return None
    at = new[0].stat().st_size * 3 // 8 >> 16 << 16; return [] if "view" in Path(root).parts else places(new[0], at, at + (64 << 10))

def output(side, kind):
    """Plain: the disk refuses from the project's first `.part` on; the machine's own store is on another disk, so that nothing the machine writes is hit. Encrypted: from the moment the machine has stored all seven, but not where small files grow, tried until it's only the project's copies."""
    h, disk, p, root = project(side, "output", kind, 8); pkg = big(h); n = 100; tag = f"{side}, seven outputs of 32 MB, {kind}"; own = None
    if kind == "plain": h.kill(); (root / ".vault-machine").mkdir(exist_ok=True); shutil.copytree(root / ".vault-machine", T / f"vm-{side}"); own = Disk(f"dm{side}", root / ".vault-machine"); sudo("rmdir", root / ".vault-machine/lost+found"); shutil.copytree(T / f"vm-{side}", root / ".vault-machine", dirs_exist_ok=True); h.start()
    p.cozy("run", f"{pkg}/module.wasm/big", "input=9", "--on", "local", "--json"); time.sleep(3); subprocess.run(["sync"])
    for _ in range(8):
        n += 1; want = expected(n); known = {str(f) for f in walk(root, lambda f: True)}; q = p.h.popen("run", f"{pkg}/module.wasm/big", f"input={n}", "--on", "local", "--json", cwd=p.dir)
        stored = lambda: all((root / ".vault-machine/objects/blobs" / x[:2] / x[2:4] / x).exists() for x in want)
        refused, on, off = refuse(disk, q, lambda: (disk.free(1024) if stored() else None) if not own else disk.free(1024) if any(str(f) not in known and ".vault-machine" not in f.parts for f in walk(root, lambda f: f.name.endswith(".part"))) else None, h.pid())
        try: out, err = q.communicate(timeout=90)
        except subprocess.TimeoutExpired: q.kill(); out, err = q.communicate()
        say(f"{tag}: exit {q.returncode}; the disk refused from {on} to {off}, {refused} lines of the kernel; {(err or '')[-300:].strip() if q.returncode else ''}")
        if refused and q.returncode == 0: break
    check(f"{tag}: a write was refused and the run completed", refused and q.returncode == 0); t = time.time()
    def there(): return list(walk(root, lambda f: str(f) not in known and f.stat().st_size == 32 << 20 and {"files", ".runs"} & set(f.relative_to(root).parts) and not f.name.endswith((".part", ".linked"))))
    while len(there()) < 7 and time.time() - t < 60: time.sleep(0.5)
    time.sleep(3); r = (p.runs() or [{}])[0]; show = p.cozy("run", "show", r.get("number") or r.get("id") or "1", "--json").json() or {}; v = show.get("run", show); say("  the run says:", v.get("status"), v.get("reason"), v.get("warnings"), [o.get("export_error") for o in v.get("output") or []]); say("  the box or the project says:", str((p.cozy("status", "--json").json() or {}).get("warnings"))[:500]); say("  logs:", logs(h, ERR))
    drop(); found = there(); right, wrong = set(), []
    for f in found:
        try: d = sha(f)
        except OSError as e: d = str(e)
        right.add(d); d in want or wrong.append(f"{f.relative_to(root)}: {d[:40]}")
    check(f"{tag}: {len(wrong)} of {len(found)} files have wrong bytes on the disk", not wrong, wrong); check(f"{tag}: all seven are there in the end", want <= right, f"{len(want & right)} of 7"); h.kill(); own and own.end(); disk.end()

def put(side, kind):
    h, disk, p, root = project(side, "put", kind); tag = f"{side}, a sound of 400 MB put into a project, {kind}"; src = T / "in.wav"; size = 400 << 20
    for n in range(5):
        with open(src, "wb") as f:
            f.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
            for _ in range(size >> 20): f.write(os.urandom(1 << 20))
        want = sha(src); note = T / "put.yaml"; note.write_text(f'snd{n}:\n  kind: audio\n  takes:\n    - file: "{src}"\n'); known = {str(f) for f in walk(root, lambda f: True)}; q = p.h.popen("apply", "-f", note, "--json", cwd=p.dir); refused, on, off = refuse(disk, q, lambda: middle(root, known, 100 << 20))
        try: out, err = q.communicate(timeout=120)
        except subprocess.TimeoutExpired: q.kill(); out, err = q.communicate()
        say(f"{tag}: exit {q.returncode}; the disk refused from {on} to {off} s, {refused} lines of the kernel\n    {(out + err)[-400:].strip()}")
        if refused: break
    check(f"{tag}: a write was refused", refused); say("  logs:", logs(h, ERR)); drop(); files = list(walk(root, lambda f: f.stat().st_size == size + 44)); wrong = [str(f.relative_to(root)) for f in files if sha(f) != f.name.split(".")[0]]
    check(f"{tag}: exit {q.returncode}; {len(wrong)} of {len(files)} files have wrong bytes on the disk", not wrong, wrong); h.kill(); disk.end()

def cut(side, kind):
    """The power goes 7 s after seven outputs and a file of 400 MB are reported as saved: nothing gets to the disk any more, all processes end, and the disk is mounted again. What has its final name must be whole."""
    h, disk, p, root = project(side, "cut", kind, 10); pkg = big(h); tag = f"{side}, the power goes, {kind}"; src = T / "cut.wav"; size = 400 << 20
    with open(src, "wb") as f:
        f.write(b"RIFF" + (size + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (48000).to_bytes(4, "little") + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
        for _ in range(size >> 20): f.write(os.urandom(1 << 20))
    note = T / "cut.yaml"; note.write_text(f'snd:\n  kind: audio\n  takes:\n    - file: "{src}"\n'); p.cozy("run", f"{pkg}/module.wasm/big", "input=9", "--on", "local", "--json"); time.sleep(3); subprocess.run(["sync"]); bad = []; total = 0
    for n in range(4):
        with open(src, "r+b") as f: f.seek(4096); f.write(os.urandom(4096))
        put = sha(src); want = expected(200 + n) | {put}; subprocess.run(["sync"]); o = p.cozy("run", f"{pkg}/module.wasm/big", f"input={200 + n}", "--on", "local", "--json"); w = p.cozy("apply", "-f", note, "--json"); dirty = re.findall(r"(?:Dirty|Writeback): +(\d+)", Path("/proc/meminfo").read_text()); time.sleep(7); at = p.dir if kind == "plain" else p.view(); had = {f.name.split(".")[0]: str(f.relative_to(at)) for f in walk(at, lambda f: f.name.split(".")[0] in want and "files" in f.parts)}
        disk.set([(0, disk.size)]); subprocess.run(["sync"]); h.kill(); sudo("fuser", "-km", disk.at); time.sleep(1)
        for m in [l.split()[1] for l in open("/proc/mounts") if str(T) in l and "fuse" in l]: sudo("umount", "-l", m)
        sudo("umount", disk.at); still = str(disk.at) in Path("/proc/mounts").read_text(); disk.set([]); sudo("blockdev", "--flushbufs", f"/dev/mapper/{disk.name}"); must(sudo("mount", f"/dev/mapper/{disk.name}", disk.at))
        h.start(); u = p.unlock() if kind != "plain" else None; at = p.dir if kind == "plain" else p.view(); found = list(walk(at / "files", lambda f: re.fullmatch(r"[0-9a-f]{64}", f.name.split(".")[0]) and not f.name.endswith((".part", ".linked")))) if at else []; end = []
        for f in found:
            total += 1
            try: d = sha(f)
            except OSError as e: d = str(e)
            if d != f.name.split(".")[0]: end.append(f"{f.name[:12]}… {f.stat().st_size} bytes: {d[:60]}")
        say(f"{tag}, try {n}: run {o.code}, put {w.code}; {dirty} kB unwritten before the 7 s; {'STILL MOUNTED' if still else ''} opened again {u.code if u else ''}: {len([f for f in found if f.name.split('.')[0] in want])} of 8 new files have their names (before the cut {len(had)}, {'with' if put in had else 'without'} the sound: {w.out[-160:].strip()}), {len(end)} of {len(found)} files are wrong", end[:4], str(u)[:300] if u and u.code else ""); bad += end
    check(f"{tag}: {len(bad)} of {total} files have wrong bytes under their names", not bad and total, bad[:3]); h.kill(); disk.end()

if __name__ == "__main__":
    for case in CASES:
        for side in SIDES:
            try: model(side) if case == "model" else {"output": output, "put": put, "cut": cut}[case.split("-")[0]](side, case.split("-")[1])
            except Exception as e:
                import traceback; check(f"{side}, {case}: the probe works", False, traceback.format_exc())
    finish()
