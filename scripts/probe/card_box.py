"""card.sh alone, on a runner: where its user's first `cozy new` waits."""
import os, shutil, subprocess, sys, threading, time
from pathlib import Path
T = Path(os.environ["RUNNER_TEMP"]) / "probe"; T.mkdir(exist_ok=True); top = Path(os.environ["RUNNER_TEMP"]) / "bin"; HERE = Path(__file__).parent; box = T / "box"; (box / "bins").mkdir(parents=True)
for name in ("rc", "words"): shutil.copy(top / f"cozy-{'mine' if name == 'words' else 'rc'}/cozy", box / "bins" / name)
[shutil.copy(HERE / f, box / f) for f in ("card.py", "card.sh")]
sh = lambda line: subprocess.run(["sudo", "bash", "-c", line], capture_output=True, text=True)
sh("mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; printf '#!/bin/sh\ncase \"$*\" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi")
def look():
    for _ in range(3):
        time.sleep(25); o = sh("ps -u cardcheck -o pid,ppid,etime,wchan:30,args; for p in $(pgrep -u cardcheck cozy); do echo == $p; tr '\\0' '\\n' < /proc/$p/environ | grep -v KEY | head -30; ls -l /proc/$p/fd | tail -n +2 | cut -d'>' -f2 | sort | uniq -c | head -40; done; ls -la /home/cardcheck/.cozy /home/cardcheck/.cozy/run /home/cardcheck/.cozy/logs; tail -n 40 /home/cardcheck/.cozy/logs/*; ss -tlnp | head -20"); print(o.stdout[-9000:], o.stderr[-800:], flush=True)
t = threading.Thread(target=look); t.start()
o = sh(f"bash {box}/card.sh --stand-in --tool journeys/none/none --rounds rc"); t.join(); print(o.stdout[-3500:], o.stderr[-2500:], flush=True)
