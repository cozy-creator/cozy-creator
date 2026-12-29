"""cl-1762: where does the first render in a Cozy folder that was never used wait? Fresh folders in turns, the RC and mine, one store of models; then the same with strace: what sleeps for about a second."""
import hashlib, json, os, re, signal, subprocess, sys, time
from pathlib import Path
T = Path(os.environ["PROBE_DIR"]); T0 = time.time(); RC_RUN = os.environ.get("RC_RUN", "52430967938")
def say(*a): print(f"{time.time() - T0:7.1f}", *a, flush=True)
def sh(line, **k): return subprocess.run(line, shell=True, text=True, capture_output=True, executable="/bin/bash", **k)
say(sh("sudo apt-get install -y -qq strace > /dev/null 2>&1; strace -V | head -1; nproc; df -h / | tail -1").stdout)
def program(run, name):
    """The program in a build's artifact, whatever it's packed in."""
    at = T / f"bin-{name}"; o = sh(f"gh run download {run} -R cozy-creator/cozy-creator -D {at} && cd {at} && for a in $(find . -name '*.tar.gz' -o -name '*.tgz'); do tar xzf $a; done; find {at} -type f -size +20M"); say(o.stdout.strip(), o.stderr[-300:])
    f = Path(o.stdout.split()[0]); f.chmod(0o755); return str(f)
bins = {"rc": program(RC_RUN, "rc"), "mine": program(os.environ.get("MINE_RUN", "52433169209"), "mine")}
for w, b in bins.items(): say(w, sh(f"{b} --version").stdout.strip())
store = T / "store"; n = 0
def start(which, traced=False, wait=900):
    """One fresh folder: the project, this computer chosen, one box, one render. How long until its run was made."""
    global n; n += 1; home = T / f"home{n}"; (home / ".cozy").mkdir(parents=True); (home / ".cozy/config.toml").write_text(f'[machine]\nstore = "{store}"\n' + ('models_budget = "500000000000"\n' if which == "mine" else ""))
    env = {**os.environ, "HOME": str(home), "NO_COLOR": "1"}; proj = home / "harbour"; cozy = bins[which]; trace = T / f"trace{n}"
    pre = ["strace", "-f", "-tt", "-T", "-o", str(trace), "-e", "trace=clock_nanosleep,nanosleep,futex,fcntl,flock,fdatasync,fsync,syncfs,sync_file_range,msync,connect,epoll_wait,ppoll"] if traced else []
    def run(*args, cwd=proj, stdin=None, pre=()): return subprocess.run([*pre, cozy, *map(str, args)], cwd=cwd, env=env, input=stdin, text=True, capture_output=True)
    o = run("new", proj, "--unencrypted", "--no-open", "--json", cwd=home, pre=pre)
    if o.returncode: say("!! new", o.stdout[-300:], o.stderr[-300:])
    run("machine", "use", "local"); run("apply", "-f", "-", stdin=json.dumps({"sea": {"kind": "image", "rewriter": "off", "flux.3-klein/image": {"prompt": "a wooden sailing boat leaves the harbour at dawn, gulls over its mast"}}}))
    t = time.time(); o = subprocess.run([cozy, "render", "sea", "--seed", str(n), "--on", "local"], cwd=proj, env=env, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=wait); took = time.time() - t
    r = (json.loads(run("run", "ls", "--all", "--limit", "0", "--json").stdout or "{}").get("runs") or [{}])[0]; made = r.get("created_at_ms", 0) / 1e3 - t
    log = "".join(f.read_text(errors="replace") for f in (home / ".cozy").rglob("health.log*")); slow = re.findall(r"T\d\d:(\d\d:\d\d\.\d{3})\d*Z.*?(slow \w+) .*?(?:route=\"([^\"]*)\"|task=\"([^\"]*)\").*?ms=(\d+)", re.sub(r"\x1b\[[0-9;]*m", "", log))
    say(f"{n} {which}{' traced' if traced else ''}: run made after {made:.2f} s, in all {took:.2f} s | slow: {[(a, r or k, m) for a, _, r, k, m in slow]} | {(o.stdout + o.stderr)[-160:]!r}" if made > -1 else f"{n} {which}: no run | {took:.1f} s | {(o.stdout + o.stderr)[-500:]!r}")
    try: pid = json.load(open(home / ".cozy/run/calcifer.lock.holder"))["pid"]; os.kill(pid, signal.SIGTERM)
    except Exception as e: say("!! stop", e); return made, home, trace
    for _ in range(150):
        try: os.kill(pid, 0); time.sleep(.1)
        except ProcessLookupError: break
    return made, home, trace
start("rc"); say("the model is here:", sh(f"du -sh {store}").stdout.strip())
got = {"rc": [], "mine": []}
for which in ("mine", "rc", "rc", "mine") * 4: got[which].append(start(which)[0])
for w, all in got.items(): say(f"{w}: run made after {sorted(round(m, 2) for m in all)}")
for which in ("mine", "rc", "mine", "rc"):
    made, home, trace = start(which, True); lines = trace.read_text(errors="replace").splitlines(); say(f"--- {which}: {len(lines)} calls; those of 0.8 to 1.2 s, but for idle waits")
    for l in lines:
        m = re.search(r"<(\d+\.\d+)>$", l)
        if m and .8 <= float(m.group(1)) <= 1.2 and "epoll_wait" not in l: print("   ", l[:210])
    for l in lines:
        if "nanosleep" in l and re.search(r"tv_sec=1|tv_nsec=[5-9]\d{8}", l): print("  sleep", l[:180])
