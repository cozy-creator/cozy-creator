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
DIAG = r"""
H=/home/cardcheck; echo "== processes"; ps -u cardcheck -o pid,ppid,etimes,stat,wchan:24,args --forest | cut -c1-200
echo "== descriptors"; for p in $(pgrep -u cardcheck); do echo "-- $p $(cat /proc/$p/comm)"; ls -l /proc/$p/fd 2>/dev/null | awk '{print $9,$10,$11}' | head -40; done
echo "== .cozy"; ls -laR $H/.cozy 2>/dev/null | head -80; cat $H/.cozy/config.toml $H/.cozy/run/* 2>/dev/null | head -c 1500
echo "== logs"; find $H/.cozy -name "*.log*" -size +0 | while read -r f; do echo "--- $f"; tail -c 5000 "$f"; done
echo "== listening"; ss -ltnp | cut -c1-200
"""
def look():
    for wait in (30, 30): time.sleep(wait); say(sh(DIAG).stdout)
    sh("pkill -f card.py")
threading.Thread(target=look, daemon=True).start()
o = sh(f"bash {box}/card.sh --stand-in --tool {TOOL} --rounds rc,records"); say(o.stdout[-6000:], o.stderr[-3000:])
finish()
