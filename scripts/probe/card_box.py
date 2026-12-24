"""card.sh alone, on a runner. First in a container without systemd, as on a rented machine; then on the runner itself, where Calcifer starts as a systemd service, with that service's log if its user's first `cozy new` waits."""
import os, shutil, subprocess, sys, threading, time
from pathlib import Path
T = Path(os.environ["RUNNER_TEMP"]) / "probe"; T.mkdir(exist_ok=True); top = Path(os.environ["RUNNER_TEMP"]) / "bin"; HERE = Path(__file__).parent; box = T / "box"; (box / "bins").mkdir(parents=True)
for name in ("rc", "words"): shutil.copy(top / f"cozy-{'mine' if name == 'words' else 'rc'}/cozy", box / "bins" / name); (box / "bins" / name).chmod(0o755)
[shutil.copy(HERE / f, box / f) for f in ("card.py", "card.sh")]
sh = lambda line: subprocess.run(["sudo", "bash", "-c", line], capture_output=True, text=True)
SETUP = r"""mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; printf '#!/bin/sh\ncase "$*" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi
"""
(T / "setup.sh").write_text(SETUP)
RUN = "bash /box/card.sh --stand-in --tool journeys/none/none --rounds rc"
def part(name, line):
    t = time.time(); o = sh(line); print(f"===== {name}: exit {o.returncode} in {time.time()-t:.0f} s\n{o.stdout[-9000:]}\n--- stderr\n{o.stderr[-3000:]}", flush=True)
inside = "apt-get update -qq >/dev/null; apt-get install -y -qq python3 procps ca-certificates iproute2 >/dev/null 2>&1; bash /setup.sh; ls -d /run/systemd/system; ls -l /dev/fuse; " + RUN + "; echo card.sh ended with $?; tail -n 60 /root/card-results/* | tail -c 5000"
part("a container", f"timeout 900 docker run --rm -v {box}:/box:ro -v {T}/setup.sh:/setup.sh:ro ubuntu:24.04 bash -c '{inside}'")
sh(SETUP)
def look():
    while sh("pgrep -u cardcheck cozy").returncode: time.sleep(0.5)
    time.sleep(20)
    part("the service", "U=$(id -u cardcheck); cat /home/cardcheck/.cozy/services/*.service; echo; cat /home/cardcheck/.cozy/run/calcifer.lock.holder; echo; journalctl _UID=$U --no-pager -n 80 -o cat; ls -laR /home/cardcheck/.cozy/run /run/user/$U/cozy; grep -v KEY /etc/environment | grep XDG; for p in $(pgrep -u cardcheck -f 'cozy calcifer'); do tr '\\0' '\\n' < /proc/$p/environ | grep 'XDG\\|^HOME'; ls -l /proc/$p/fd | cut -d'>' -f2 | sort | uniq -c; for t in /proc/$p/task/*; do echo $(cat $t/comm) $(cat $t/wchan); done | sort | uniq -c; done; ss -xlp | grep -i cozy; ss -tlnp | grep cozy")
    sh("pkill -u cardcheck -f 'cozy new'")
t = threading.Thread(target=look); t.start(); part("the runner", RUN.replace("/box/", f"{box}/")); t.join()
