"""cl-1543's card run, tried from beginning to end: `run.sh` as it is, with this runner as the rental and small stand-ins as the models."""
from lib import *
here = T / "card"; shutil.copytree(HERE / "card", here); BIN = T / "shims"; BIN.mkdir(); run = os.environ.get("BUILD_RUN") or os.environ["GITHUB_RUN_ID"]
def script(path, text): path.write_text("#!/bin/bash\n" + text); path.chmod(0o755)
script(BIN / "cozy", 'case "$1 $2" in "machine ssh") shift 3; [ "$1" = -- ] && shift; exec sudo bash -c "$*";; *) echo "$@" >> ' + str(T / "shim.log") + ";; esac\n")
script(T / "nvidia-smi", 'case "$*" in *"-l 1"*) while :; do echo "now, 1234, 50"; sleep 1; done;; *) echo "Stand-in, 0, 32000 MiB, 400 W";; esac\n')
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
# The summaries alone, as the shared session of 2026-12-25 runs them, on a machine nothing else ran on. A stand-in reads as long a chat only with a limit.
phases = (here / "phases.txt").read_text(); (here / "phases.txt").write_text(phases.replace("s:9b:head", "s:9b:head:40GiB").replace("s:qwen4:head", "s:qwen4:head:40GiB"))
t = time.time(); o = subprocess.run(["bash", here / "run.sh", "trial", T / "short", "14"], env={**os.environ, "PATH": f"{BIN}:{os.environ['PATH']}", "PHASES": "setup summaries:9b:head:40GiB wordings:9b:head:40GiB summaries:qwen4:head:40GiB wordings:qwen4:head:40GiB"}, timeout=900)
check("the summaries alone get to their end", o.returncode == 0 and "all done" in (T / "short/run.log").read_text(), o.returncode); say("minutes", round((time.time() - t) / 60, 1))
for name in ("summaries-9b-head-40GiB", "summaries-qwen4-head-40GiB"):
    at = T / "short/out" / name; talk = json.loads((at / "talk.json").read_text()) if (at / "talk.json").exists() else []
    check(f"{name}: the chat, its summary and what was asked before and after it are home", len(talk) == len(long["turns"]) + 5 and all(one["said"]["status"] == "completed" for one in talk) and "## The summary" in (at / "talk.md").read_text() and json.loads((at / "summary.json").read_text())["summary"]["text"], [one["title"] for one in talk][-6:])
for name, times in (("wordings-9b-head-40GiB", 10), ("wordings-qwen4-head-40GiB", 3)):
    at = T / "short/out" / name / "tries.json"; tries = json.loads(at.read_text()) if at.exists() else []; say((T / "short/out" / f"{name}.txt").read_text()[-1500:])
    check(f"{name}: both wordings, {times} times each, are home", sorted(one["wording"] for one in tries) == ["default"] * times + ["narrow"] * times and all(one["status"] == "completed" and one["text"] for one in tries), len(tries))
if os.environ.get("ONLY_SUMMARIES", "yes") == "yes": subprocess.run(["cat", T / "short/out/summaries-9b-head-40GiB/talk.md"]); finish(); sys.exit()
t = time.time(); o = subprocess.run(["bash", here / "run.sh", "trial", T / "damaged", "32"], env={**os.environ, "PATH": f"{BIN}:{os.environ['PATH']}"}, timeout=2160)
check("run.sh gets to its end", o.returncode == 0 and "all done" in (T / "damaged/run.log").read_text(), o.returncode); say("minutes", round((time.time() - t) / 60, 1))
out = T / "damaged/out"
for name in ("outgrown-9b-head-12GiB", "outgrown-qwen4-head-26GiB"): check(f"{name}: its summaries are home, whole", (out / f"summaries-{name}.txt").exists() and "cashew" in (out / f"summaries-{name}.txt").read_text())
limited = next(check for check in json.loads((out / "outgrown-9b-head-12GiB/chat.json").read_text())["checks"] if check["number"] == 13)
numbers = list(limited["numbers"].values()); check("the card's limit is lower than the model's, and a longer question is read", numbers and min(numbers) < max(numbers) and any(a["id"].endswith("more than the card has room for") and a["reply"]["text"] and not a["reply"].get("failure") for a in limited["answers"]), limited["numbers"])
for name in ("outgrown-9b-head-12GiB", "outgrown-qwen4-head-26GiB"):
    chats = json.loads((out / name / "chats.json").read_text()) if (out / name / "chats.json").exists() else {}; boxes = [chat for project in chats.values() for chat in project.values()]
    check(f"{name}: its chats are home, whole", any(len(chat) > 10 and all(made["asked"] and (made["answer"] or made["failure"]) for made in chat.values()) and any(made["summed"] for made in chat.values()) for chat in boxes), {box: len(chat) for project in chats.values() for box, chat in project.items()})
    check(f"{name}: and can be read", "Goes on from this summary" in ((out / name / "chats.md").read_text() if chats else ""))
for name in ("plain-9b-head", "plain-9b-base"): check(f"{name}: it ran", (out / name / "chat.json").exists())
finish()
