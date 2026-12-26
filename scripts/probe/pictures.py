"""pictures.py <user> <build with today's RC> <build with cr-583>: as root on a rental, both builds with pins, <user> has FLUX.3 Klein. Which of NVIDIA's libraries are opened, are the pictures the same files, how long do they take, what is downloaded?
rc: no cuDNN of the system's. moved: cr-583 takes over the RC's files, which stay beside the kernels too, as links, until the next start. again: from the start once more. systems: the system's cuDNN is back, and in /usr/local/lib too. rc-2: the RC once more, as a control. fresh: cr-583 with nothing there."""
import ctypes, glob, hashlib, json, os, pwd, re, shutil, signal, statistics, struct, subprocess, sys, threading, time
U, RC, NEW = sys.argv[1:4]; HERE = os.path.dirname(os.path.abspath(__file__)); HOME = pwd.getpwnam(U).pw_dir; OUT = "/srv/card/cr583"; os.makedirs(OUT, exist_ok=True)
S, L, OWN = HOME + "/.cozy/sidecars", "/usr/lib/x86_64-linux-gnu", HOME + "/.local/bin/cozy"; NVIDIAS = re.compile(r"lib(cudart|cublas|cublasLt|nvrtc|nvrtc-builtins|cudnn\w*)\.so"); bad, opened, first, warm, alone = [], set(), {}, {}, False
def sh(*a, **k): return subprocess.run(a, capture_output=True, text=True, stdin=subprocess.DEVNULL, **k)
def user(command): return sh("timeout", "600", "su", "-", U, "-c", f"export PATH={HOME}/.local/bin:$PATH NO_COLOR=1; {command}")
def say(line): line = time.strftime("%H:%M:%S ", time.gmtime()) + line; open(OUT + "/log.txt", "a").write(line + "\n"); alone or tell(line)
def tell(line):
    global alone
    try: print(line, flush=True)
    except OSError: alone = True; sys.stdout = open(os.devnull, "w")  # nobody listens any more: what was moved away still comes back
def check(right, line): say(("ok: " if right else "NO: ") + line); right or bad.append(line)
def received(): return sum(int(open(f).read()) for f in glob.glob("/sys/class/net/*/statistics/rx_bytes") if "/lo/" not in f)
def stop(): sh("pkill", "-u", U); time.sleep(2); sh("pkill", "-9", "-u", U); time.sleep(1)
def watch():
    """Another program's maps can't be read on a rental, so this notes what is opened in each folder."""
    c = ctypes.CDLL(None); fd, at = c.inotify_init1(0), {}
    def folders():
        while True:
            for d in [L, "/usr/local/lib", "/usr/local/cuda/lib64", "/usr/local/lib/cozy/strassen", *glob.glob(S + "/*/"), *glob.glob(S + "/cuda-runtime/*/")]:
                d = d.rstrip("/")
                if d not in list(at.values()) and os.path.isdir(d) and (w := c.inotify_add_watch(fd, os.fsencode(d), 0x20 | 0x01000000)) > 0: at[w] = d
            time.sleep(.05)
    threading.Thread(target=folders, daemon=True).start()
    while True:
        b, i = os.read(fd, 1 << 16), 0
        while i < len(b):
            w, mask, _, n = struct.unpack_from("iIII", b, i); name = b[i + 16:i + 16 + n].split(b"\0")[0].decode(); i += 16 + n
            if mask & 0x8000: at.pop(w, None)  # the folder is gone, and may come again
            if NVIDIAS.match(name): opened.add(f"{at.get(w)}/{name}")
def picture(part, seed):
    r = user(f"cd ~/p583-{part} && rm -rf out && cozy run flux.3-klein/generate_turbo --on local --json --no-enhance -o out 'prompt=A red lighthouse on a cliff at dawn, photograph' megapixels=1 aspect_ratio=1:1 seed={seed}")
    open(f"{OUT}/{part}-{seed}.jsonl", "w").write(r.stdout + r.stderr); run = re.search(r"run-[0-9a-f]{24}", r.stdout)
    try: ms = json.loads(user(f"cd ~/p583-{part} && cozy run show {run[0]} --json --full").stdout)["execution_ms"]
    except (TypeError, ValueError, KeyError): ms = None
    made = [p for p in glob.glob(f"{HOME}/p583-{part}/out/**/*", recursive=True) if p.endswith((".png", ".webp", ".jpg"))]
    if not made: check(False, f"{part}, seed {seed}: no picture, exit {r.returncode}: {(r.stdout + r.stderr)[-500:]!r}"); return None, ms
    shutil.copy(made[0], f"{OUT}/{part}-{seed}" + os.path.splitext(made[0])[1]); return hashlib.sha256(open(made[0], "rb").read()).hexdigest()[:12], ms
def part(name, ours, links=False):
    """One picture on a worker that starts, five on a warm one. In a project of its own: in the same one the second build gets the first one's pictures from memory."""
    user(f"cozy new --unencrypted --no-open p583-{name}"); time.sleep(.2); opened.clear(); b, began = received(), time.time(); got = [picture(name, seed) for seed in range(41, 47)]; came = (received() - b) / 1e6; took = time.time() - began
    files, times = [g[0] for g in got], [g[1] for g in got if g[1] is not None]; first.setdefault("files", files); warm[name] = statistics.median(times[1:]) if len(times) == 6 else None
    say(f"{name}: {files} in {times} ms, warm {warm[name]} ms; {came:.0f} MB received in {took:.0f} s; packages {[os.path.basename(p)[:12] for p in glob.glob(S + '/cuda-runtime/*')]}")
    check(files == first["files"], f"{name}: the same files as the RC's")
    seen = {}
    for f in opened: seen.setdefault(os.path.dirname(f), []).append(os.path.basename(f))
    for d, names in sorted(seen.items()): say(f"    opened in {d}: {' '.join(sorted(names))}")
    if ours:
        beside = [f for f in glob.glob(S + "/v*/*") if NVIDIAS.match(os.path.basename(f))]; package = (glob.glob(S + "/cuda-runtime/*/") or ["/none/"])[0]; own = (S + "/cuda-runtime/", S + "/v") if links else S + "/cuda-runtime/"
        check(all(d.startswith(own) for d in seen) and any(n.startswith("libcudnn") for names in seen.values() for n in names), f"{name}: every one of NVIDIA's libraries, cuDNN too, comes from the package{' or its links' if links else chr(39) + 's folder'}")
        if not links: check(len(seen) == 1 and {"libcudnn.so.9", "libcublasLt.so.13"} <= {n for names in seen.values() for n in names}, f"{name}: cuDNN and cuBLASLt come from one and the same folder")
        check(bool(beside) == links and all(os.path.exists(package + os.path.basename(f)) and os.path.samefile(f, package + os.path.basename(f)) for f in beside), f"{name}: beside the kernels {'lie links to the package' if links else 'none is left'} ({len(beside)} files)")
    return came
def take(build): stop(); os.makedirs(os.path.dirname(OWN), exist_ok=True); shutil.copy(build, OWN + ".new"); os.chmod(OWN + ".new", 0o755); os.rename(OWN + ".new", OWN); sh("chown", "-R", U + ":", HOME + "/.local"); shutil.rmtree(HOME + "/.cozy/machine", ignore_errors=True); say("now " + user("cozy --version").stdout.strip())
def cudnn(how): say(f"the system's cuDNN, {how}: " + sh("bash", HERE + "/cudnn.sh", how).stdout.strip().splitlines()[-1].strip()[:140])
def gone(): [shutil.rmtree(p, ignore_errors=True) for p in glob.glob(HOME + "/p583-*")]
def main():
    say(sh("nvidia-smi", "--query-gpu=name,driver_version,memory.used", "--format=csv,noheader").stdout.strip()); threading.Thread(target=watch, daemon=True).start()
    shutil.rmtree(S, ignore_errors=True); gone()
    take(RC); part("rc", False)
    take(NEW); came = part("moved", True, links=True); check(came < 400, f"moved: NVIDIA's package isn't downloaded again ({came:.0f} MB received, the package has 858)")
    stop(); came = part("again", True); check(came < 20, f"again: nothing is downloaded ({came:.0f} MB received)")
    stop(); cudnn("back"); [shutil.copy(f, "/usr/local/lib/") for f in glob.glob(L + "/libcudnn*")]; sh("ldconfig"); say(f"of cuDNN the loader finds {len(re.findall('libcudnn', sh('ldconfig', '-p').stdout))} files on the system"); part("systems", True)
    stop(); [os.remove(f) for f in glob.glob("/usr/local/lib/libcudnn*")]; cudnn("away"); shutil.rmtree(S); take(RC); part("rc-2", False)
    shutil.rmtree(S); take(NEW); part("fresh", True)
    rc = [warm[n] for n in ("rc", "rc-2") if warm[n]]; ours = [warm[n] for n in ("moved", "again", "systems", "fresh") if warm.get(n)]
    if rc and ours: check(statistics.median(ours) <= 1.03 * statistics.median(rc), f"a warm picture: the RC {rc} ms, cr-583 {ours} ms, at most 3% slower by the median")
for ends in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT): signal.signal(ends, lambda *_: sys.exit("ended from outside"))  # what is moved away comes back then too
stop(); CONFIG = HOME + "/.cozy/config.toml"; config = open(CONFIG).read() if os.path.exists(CONFIG) else None
if config: open(CONFIG, "w").write("".join(l for l in config.splitlines(True) if not l.startswith("gpu_memory_limit")))  # another part's
THEIRS = "/usr/local/lib/cozy"; mode = os.stat(THEIRS).st_mode & 0o7777 if os.path.exists(THEIRS) else None
kept = os.path.exists(OWN); kept and os.rename(OWN, OWN + ".kept"); cudnn("away")
if mode is not None: os.chmod(THEIRS, 0o700)  # the rental's own files, out of <user>'s reach
through = False
try: main(); through = True
finally:
    through or bad.append("it didn't come to its end")
    stop(); [os.remove(f) for f in glob.glob("/usr/local/lib/libcudnn*")]; cudnn("back")
    if config: open(CONFIG, "w").write(config)
    if mode is not None: os.chmod(THEIRS, mode)
    sh("sh", "-c", f"cat $(find {HOME}/.cozy -name '*.log' -size -20M) > {OUT}/cozy.log 2>/dev/null"); shutil.rmtree(S, ignore_errors=True); gone()
    if os.path.exists(OWN): os.remove(OWN)
    if kept: os.rename(OWN + ".kept", OWN)
    say("RULE: " + (f"no, {len(bad)}: " + "; ".join(bad) if bad else "yes"))
sys.exit(bool(bad))
