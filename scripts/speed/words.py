# Do words just typed ever go from the field? words.spec.ts (the browser test of #5973) on this page, all of it on 1.6 processors as there.
# FRAME_MS, STREAM_MS, AGENT, RUNS: see words.spec.ts.
from lib import *
import glob
h = Home(); temp = Path(os.environ["RUNNER_TEMP"]); src = Path(sorted(glob.glob(str(temp/"src-*/web/journeys")))[0]); browsers = str(temp/"pw"); out = W/"journeys"
own = lambda k, v: os.environ.get(k, v); runs, how = own("RUNS", "12"), {k: own(k, v) for k, v in (("FRAME_MS", "0"), ("STREAM_MS", "0"), ("AGENT", ""))}
if not (src/"node_modules").exists():
    subprocess.run(["pnpm", "install", "--frozen-lockfile"], cwd=src, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pnpm", "exec", "playwright", "install", "chromium"], cwd=src, check=True, stdout=subprocess.DEVNULL, env={**os.environ, "PLAYWRIGHT_BROWSERS_PATH": browsers})
shutil.copy(Path(__file__).parent/"words.spec.ts", src/"specs/words.spec.ts"); out.mkdir(exist_ok=True); first = W/"projects"/"first"
if not first.exists(): h.project("first", plain=True)
port = json.loads(h.cozy("open", "--json", cwd=first).stdout.strip().splitlines()[-1])["url"].split("/p/")[0]; subprocess.run(["pkill", "-TERM", "-f", COZY]); time.sleep(5); print("still running", subprocess.run(["pgrep", "-fc", COZY], capture_output=True, text=True).stdout.strip())
env = {**h.env, **how, "RUNS": runs, "CI": "1", "NO_COLOR": "1", "COZY_UI_URL": port, "COZY_JOURNEY_ARTIFACTS": str(out), "PLAYWRIGHT_BROWSERS_PATH": browsers, "PATH": f"{W}:{os.environ['PATH']}"}
go = f"cozy open --json > /dev/null; cd {src}; pnpm exec playwright test specs/words.spec.ts"
p = subprocess.run(["sudo", "systemd-run", "--scope", "-q", "-p", "CPUQuota=160%", f"--uid={os.getuid()}", f"--gid={os.getgid()}", "env", "-i", *[f"{k}={v}" for k, v in env.items()], "bash", "-c", f"cd {first}; {go}"], text=True, capture_output=True)
subprocess.run(["pkill", "-TERM", "-f", COZY]); time.sleep(3)
said = [l for l in p.stdout.splitlines() if l.startswith("WORDS")]; [print(l[:900], flush=True) for l in said]
if len(said) < int(runs): print((p.stdout + p.stderr)[-3000:])
print("SUMMARY", os.environ["PAGE"], how, f"{len(said)} of {runs} runs: fell back in {sum('FELL BACK' in l for l in said)}, saved wrong in {sum(l.startswith('WORDS WRONG') for l in said)}", flush=True)
