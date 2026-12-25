"""card.py without a card, to try it: the package that only says words stands for the model. `damaged_runs` may name a run with #5660's build."""
import os, threading; os.environ["ONLY"] = "chat"
from lib import *
exec((HERE / "words_chat.py").read_text().split("from playwright.sync_api")[0].split("from lib import *")[1].split("class Reader")[0])
exec("from playwright.sync_api import sync_playwright\n" + "def installed" + (HERE / "records_shared.py").read_text().split("def installed")[1].split("def most")[0])
installed(h, Project(h, "first", True)); h.kill(signal.SIGTERM)
bins = T / "bins"; bins.mkdir(); top = Path(os.environ["RUNNER_TEMP"]) / "bin"
for name, f in {"rc": top / "cozy-rc/cozy", "records": top / "cozy-mine/cozy", "apart": top / "cozy-mine/cozy"}.items(): shutil.copy(f, bins / name); (bins / name).chmod(0o755)
# card.sh as root, with a card that isn't there and a store with one file: what it makes and takes away, not what card.py says.
box = T / "box"; shutil.copytree(bins, box / "bins"); [shutil.copy(HERE / f, box / f) for f in ("card.py", "card.sh")]; (box / "kernels").mkdir(); (box / "kernels/libstrassen_kernels_sm120.so").write_bytes(b"none")
sh = lambda line: subprocess.run(["sudo", "bash", "-c", line], capture_output=True, text=True)
# The user that card.sh makes finds the package installed, as a rental has the model's.
sh(f"mkdir -p /etc/skel/.cozy /opt/x/tensorfs; cp -a {h.dir}/.cozy/. /etc/skel/.cozy/; rm -rf /etc/skel/.cozy/run; [ ! -d {h.dir}/cache/tensorfs ] || cp -a {h.dir}/cache/tensorfs/. /opt/x/tensorfs/")
sh("mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; touch /opt/x/tensorfs/leases/a /opt/x/tensorfs/owner.lock; printf '#!/bin/sh\ncase \"$*\" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi")
sh(f"chmod 755 {box}; cp {bins}/rc /usr/local/bin/cozytry; chmod 755 /usr/local/bin/cozytry")
def trial(name, prepare, line="cozytry new ~/p --unencrypted --no-open --json"):
    sh(f"useradd -M -s /bin/bash {name}; mkdir -p /home/{name}; {prepare}; mkdir -p /home/{name}/.cozy; printf 'dev = true\n' > /home/{name}/.cozy/config.toml; chown -R {name}: /home/{name}; chmod 750 /home/{name}")
    t = time.time(); o = sh(f"su - {name} -c 'timeout 40 {line}'"); say(f"#### {name}: exit {o.returncode} after {time.time() - t:.1f} s", o.stdout[-300:], o.stderr[-500:])
    d = sh(f"""ps -u {name} -o pid,ppid,etimes,args --forest | cut -c1-160; journalctl _UID=$(id -u {name}) --no-pager -o cat | tail -40 | cut -c1-300; echo -- health; find /home/{name} -name 'health.log' | while read -r f; do echo "$f"; tail -25 "$f"; done
p=$(pgrep -u {name} -x calcifer | head -1); [ -z "$p" ] || for t in /proc/$p/task/*; do echo "$(cat $t/comm) $(cat $t/wchan)"; done | sort | uniq -c"""); say(d.stdout, d.stderr[-300:])
    sh(f"pkill -KILL -u {name}; sleep 1")
skel = "cp -a /etc/skel/.cozy /home/{}/"
trial("unset", "true", "env -u XDG_RUNTIME_DIR sh -c \"echo runtime=\\$XDG_RUNTIME_DIR; cozytry new ~/p --unencrypted --no-open --json\"")
trial("isset", "true", "sh -c \"export XDG_RUNTIME_DIR=/run/user/\\$(id -u); cozytry new ~/p --unencrypted --no-open --json\"")
sh("printf '#!/bin/sh\nexit 1\n' > /usr/local/bin/systemctl; chmod 755 /usr/local/bin/systemctl")
trial("nosystemd", "true")
finish()
