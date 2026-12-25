"""card.py without a card, to try it: the package that only says words stands for the model. `damaged_runs` may name a run with #5660's build."""
import os; os.environ["ONLY"] = "chat"
from lib import *
exec((HERE / "words_chat.py").read_text().split("from playwright.sync_api")[0].split("from lib import *")[1].split("class Reader")[0])
exec("from playwright.sync_api import sync_playwright\n" + "def installed" + (HERE / "records_shared.py").read_text().split("def installed")[1].split("def most")[0])
installed(h, Project(h, "first", True)); h.kill(signal.SIGTERM)
bins = T / "bins"; bins.mkdir(); top = Path(os.environ["RUNNER_TEMP"]) / "bin"
for name, f in {"rc": top / "cozy-rc/cozy", "records": top / "cozy-mine/cozy", "apart": top / "cozy-mine/cozy"}.items(): shutil.copy(f, bins / name); (bins / name).chmod(0o755)
p = subprocess.run([sys.executable, str(HERE / "card.py"), str(bins), str(T / "damaged"), "--stand-in", "--tool", TOOL, "--rounds", "rc,records"], env=h.env()); say("card.py's exit", p.returncode)
for f in (T / "damaged").glob("cozy*"): f.unlink()
# card.sh as root, with a card that isn't there and a store with one file: what it makes and takes away, not what card.py says.
box = T / "box"; shutil.copytree(bins, box / "bins"); [shutil.copy(HERE / f, box / f) for f in ("card.py", "card.sh")]; (box / "kernels").mkdir(); (box / "kernels/libstrassen_kernels_sm120.so").write_bytes(b"none")
sh = lambda line: subprocess.run(["sudo", "bash", "-c", line], capture_output=True, text=True)
# The user that card.sh makes finds the package installed, as a rental has the model's.
sh(f"mkdir -p /etc/skel/.cozy /opt/x/tensorfs; cp -a {h.dir}/.cozy/. /etc/skel/.cozy/; rm -rf /etc/skel/.cozy/run; [ ! -d {h.dir}/cache/tensorfs ] || cp -a {h.dir}/cache/tensorfs/. /opt/x/tensorfs/")
sh("mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; touch /opt/x/tensorfs/leases/a /opt/x/tensorfs/owner.lock; printf '#!/bin/sh\ncase \"$*\" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi")
o = sh(f"bash {box}/card.sh --stand-in --tool {TOOL} --rounds rc,records,apart,apart,records,rc"); say(o.stdout[-3500:], o.stderr[-1500:])
left = sh("id cardcheck; ls -la /home/cardcheck /root/card-results; pgrep -u cardcheck; ls /opt/x/tensorfs/leases /opt/x/tensorfs"); say(left.stdout, left.stderr)
check("card.sh ends, with its results kept and its user gone", "CARDDONE" in o.stdout and "no such user" in left.stderr and "/root/card-results:" in left.stdout and "card.md" in left.stdout and "owner.lock" in left.stdout, o.stdout[-500:])
check("card.sh finds the store that is there, and copies it", "the model is in /opt/x/tensorfs" in o.stdout and "no room" not in o.stdout, o.stdout[-900:])
check("nothing failed in it, as that user", "Failed: nothing" in o.stdout, o.stdout[-1500:])
check("card.py ran to its end", (T / "damaged/card.md").exists()); finish()
