"""cl-1543's card run, tried from beginning to end: `run.sh` as it is, with this runner as the rental and small stand-ins as the models."""
from lib import *
here = T / "card"; shutil.copytree(HERE / "card", here); BIN = T / "shims"; BIN.mkdir(); run = os.environ.get("BUILD_RUN") or os.environ["GITHUB_RUN_ID"]
def script(path, text): path.write_text("#!/bin/bash\n" + text); path.chmod(0o755)
script(BIN / "cozy", 'case "$1 $2" in "machine ssh") shift 3; [ "$1" = -- ] && shift; exec sudo bash -c "$*";; *) echo "$@" >> ' + str(T / "shim.log") + ";; esac\n")
script(T / "nvidia-smi", 'case "$*" in *"-l 1"*) while :; do echo "now, 1234, 50"; sleep 1; done;; *"=memory.used "*) echo 300;; *) echo "Stand-in, 0, 32000 MiB, 400 W";; esac\n')
subprocess.run(["sudo", "install", "-m755", T / "nvidia-smi", "/usr/local/bin/nvidia-smi"], check=True)
# A rental has no systemd, whose service would end with each login here.
script(T / "systemctl", "exit 1\n"); subprocess.run(["sudo", "install", "-m755", T / "systemctl", "/usr/local/bin/systemctl"], check=True)
subprocess.run(["sudo", "bash", "-c", "mkdir -p /usr/local/lib/cozy/strassen /opt/joint/joint/lib/cozy/strassen && touch /usr/local/lib/cozy/strassen/libstrassen_kernels_sm120.so && cd /opt/joint/joint/lib/cozy/strassen && touch libstrassen_kernels_sm120.so libcudnn_engines_tensor_ir.so.9 && echo x > other.so"], check=True)
builds = (here / "builds.txt").read_text().replace(" run 0 ", f" run {run} "); (here / "builds.txt").write_text(builds); say(builds)
(here / "models.txt").write_text("9b journeys/small/ask\nqwen4 journeys/small/ask\n")
# The stand-in's package, put where the script asks for one before it installs models.
from fit_lib import d; pkg = Path("/opt/small"); subprocess.run(["sudo", "cp", "-r", d, pkg], check=True)
script(T / "prepare", """python3 -I - <<'P'
import json, os, urllib.request as u
at = json.load(open(os.path.expanduser("~/.cozy/run/calcifer.lock.holder")))
ask = {"package": "journeys/small", "version": "0.1.0", "path": "/opt/small/module.wasm", "interface_path": "/opt/small/interface.json"}
print(u.urlopen(u.Request(f"http://{at['address']}/v1/packages/install", json.dumps(ask).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {at['token']}"})).read()[:300])
P
""")
subprocess.run(["sudo", "bash", "-c", f"mkdir -p /opt/fit && cp {T}/prepare /opt/fit/prepare && chmod -R a+rX /opt/small /opt/fit"], check=True)
long = json.loads((here / "long-chat.json").read_text()); long["turns"] = [" ".join(say.split(" ")[:300]) for say in long["turns"]]; (here / "long-chat.json").write_text(json.dumps(long)) # A stand-in reads no more.
# Both builds, each with its own engine, and the fault of 2026-12-25 put back: a home whose record names the other build's `cozy`.
env = {**os.environ, "PATH": f"{BIN}:{os.environ['PATH']}"}
def go(at, minutes, phases): o = subprocess.run(["bash", here / "run.sh", "trial", T / at, minutes], env={**env, "PHASES": phases}, timeout=1500); return o.returncode == 0 and "all done" in (T / at / "run.log").read_text()
t = time.time(); check("both builds get to their end", go("short", "20", "setup plain:9b:base::1 plain:9b:head::1 outgrown:qwen4:head:10GiB knows:9b:head")); say("minutes", round((time.time() - t) / 60, 1))
engine = lambda at: json.loads(at.read_text())["engine"].split()[-1] if at.exists() else None
wants = {arm: subprocess.run([f"/opt/fit/{arm}/bin/cozy", "--version"], capture_output=True, text=True).stdout.split("+g")[-1].strip()[:8] for arm in ("head", "base")}; say(wants)
for arm in ("base", "head"):
    out = T / "short/out"; said = (out / f"plain-9b-{arm}--1.txt").read_text(); say(said[:1500])
    check(f"{arm}: its report is home and names its own engine", (engine(out / f"plain-9b-{arm}--1/chat.json") or "").startswith(wants[arm]), engine(out / f"plain-9b-{arm}--1/chat.json"))
    check(f"{arm}: the engine was checked before and after", f"the {arm}'s" in said and f"/opt/fit/{arm}/bin/cozy: " in said)
said = (T / "short/out/knows-9b-head.txt").read_text(); say(said[-900:]); check("what a model knows after a summary was asked", (T / "short/out/knows-9b-head/knows.json").exists())
check("the two builds differ", wants["head"] != wants["base"], wants)
chats = json.loads((T / "short/out/outgrown-qwen4-head-10GiB/chats.json").read_text()); check("the long chat is home, with its summaries", any(made["summed"] for project in chats.values() for chat in project.values() for made in chat.values()))
subprocess.run(["sudo", "bash", "-c", "pkill -9 -u fit-base; echo /opt/fit/head/bin/cozy > /home/fit-base/.cozy/installed; cat /home/fit-base/.cozy/installed"], check=True)
check("run.sh goes on with a wrong record", go("wrong", "6", "plain:9b:base::1")); at = T / "wrong/out/plain-9b-base--1"
said = (T / "wrong/out/plain-9b-base--1.txt").read_text(); say(said[-1500:]); counted = engine(at / "chat.json")
check("a base with the head's engine isn't counted", ("WRONG ENGINE" in said and counted is None) or (counted or "").startswith(wants["base"]), counted)
finish()
