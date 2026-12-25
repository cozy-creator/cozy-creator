"""card.py without a card, to try it: the package that only says words stands for the model. `damaged_runs` may name a run with #5660's build."""
import os, re; os.environ["ONLY"] = "chat"
from lib import *
exec((HERE / "words_chat.py").read_text().split("from playwright.sync_api")[0].split("from lib import *")[1].split("class Reader")[0])
exec("from playwright.sync_api import sync_playwright\n" + "def installed" + (HERE / "records_shared.py").read_text().split("def installed")[1].split("def most")[0])
installed(h, Project(h, "first", True)); h.kill(signal.SIGTERM)
bins = T / "bins"; bins.mkdir(); top = Path(os.environ["RUNNER_TEMP"]) / "bin"
for name, f in {"rc": top / "cozy-rc/cozy", "records": top / "cozy-mine/cozy", "apart": top / "cozy-mine/cozy"}.items(): shutil.copy(f, bins / name); (bins / name).chmod(0o755)
if not os.environ.get("SH_ONLY"): p = subprocess.run([sys.executable, str(HERE / "card.py"), str(bins), str(T / "damaged"), "--stand-in", "--tool", TOOL, "--rounds", "rc,records"], env=h.env()); say("card.py's exit", p.returncode)
for f in (T / "damaged").glob("cozy*"): f.unlink()
# card.sh as root, with a card that isn't there and a store with one file: what it makes and takes away, not what card.py says.
box = T / "box"; shutil.copytree(bins, box / "bins"); [shutil.copy(HERE / f, box / f) for f in ("card.py", "card.sh", "big.wasm")]; (box / "kernels").mkdir(); (box / "kernels/libstrassen_kernels_sm120.so").write_bytes(b"none")
sh = lambda line: subprocess.run(["sudo", "bash", "-c", line], capture_output=True, text=True)
# The user that card.sh makes finds the package installed, as a rental has the model's.
sh(f"mkdir -p /etc/skel/.cozy /opt/x/tensorfs; cp -a {h.dir}/.cozy/. /etc/skel/.cozy/; rm -rf /etc/skel/.cozy/run; [ ! -d {h.dir}/cache/tensorfs ] || cp -a {h.dir}/cache/tensorfs/. /opt/x/tensorfs/")
sh("mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; touch /opt/x/tensorfs/leases/a /opt/x/tensorfs/owner.lock; printf '#!/bin/sh\ncase \"$*\" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi")
# A rental has no systemd, so Calcifer starts as a plain process there.
sh("printf '#!/bin/sh\nexit 1\n' > /usr/local/bin/systemctl; chmod 755 /usr/local/bin/systemctl")
o = sh(f"bash {box}/card.sh --stand-in --tool {TOOL} {os.environ.get('CARD_ARGS', '--rounds rc,records,apart,apart,records,rc')}"); say(o.stdout[-3500:], o.stderr[-1500:])
left = sh("id cardcheck; ls -la /home/cardcheck /root/card-results; pgrep -u cardcheck; ls /opt/x/tensorfs/leases /opt/x/tensorfs"); say(left.stdout, left.stderr)
check("card.sh ends, with its results kept and its user gone", "CARDDONE" in o.stdout and "no such user" in left.stderr and "/root/card-results:" in left.stdout and "card.md" in left.stdout and "owner.lock" in left.stdout, o.stdout[-500:])
check("card.sh finds the store that is there, and copies it", "the model is in /opt/x/tensorfs" in o.stdout and "no room" not in o.stdout, o.stdout[-900:])
rows = [l.split("|")[1:-1] for l in o.stdout.splitlines() if re.match(r"\| \d+ \|", l)]
check("card.py ran to its end as that user, and nothing failed", "Failed: nothing" in o.stdout and "card.py ended with" not in o.stdout, o.stdout[-1500:])
"CARD_ARGS" in os.environ or check("every turn of it has its numbers", len(rows) == 6 and all(re.match(r" *[\d.]+ *$", x) for r in rows for x in r[3:7]), rows)
"CARD_ARGS" in os.environ or check("both builds ran beside the other program", o.stdout.count("seven runs of the project cut by that kill") >= 2, o.stdout[-1500:])
check("both builds had two runs with large outputs at once", o.stdout.count("between_their_ends_s") >= 2, o.stdout[-1500:])
os.environ.get("SH_ONLY") or check("card.py ran to its end", p.returncode == 0 and (T / "damaged/card.md").exists(), p.returncode); finish()
