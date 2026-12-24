"""on.sh and card.sh as they go to a rented machine: over ssh, into a container without systemd, /dev/fuse or a card. What can't be shown here is the model on a card: its first answer fails, or is ended after 150 s."""
import os, shutil, signal, subprocess, time
from pathlib import Path
T = Path(os.environ["RUNNER_TEMP"]) / "probe"; T.mkdir(exist_ok=True); top = Path(os.environ["RUNNER_TEMP"]) / "bin"; HERE = Path(__file__).parent; pack = T / "pack"; (pack / "bins").mkdir(parents=True); (pack / "kernels").mkdir()
for name in ("rc", "words"): shutil.copy(top / f"cozy-{'mine' if name == 'words' else 'rc'}/cozy", pack / "bins" / name); (pack / "bins" / name).chmod(0o755)
[shutil.copy(HERE / f, pack / f) for f in ("card.py", "card.sh")]; (pack / "kernels/libstrassen_kernels_sm120.so").write_bytes(b"ours"); shutil.copy(HERE / "on.sh", T / "on.sh"); subprocess.run(["tar", "czf", T / "card.tgz", "-C", pack, "."], check=True)
key = Path.home() / ".ssh/id_ed25519"; key.parent.mkdir(mode=0o700, exist_ok=True); key.exists() or subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key], check=True)
(T / "setup.sh").write_text(r"""set -e; apt-get update -qq >/dev/null; apt-get install -y -qq python3 procps ca-certificates iproute2 openssh-server openssh-client >/dev/null 2>&1
mkdir -p /opt/x/tensorfs/refs/qwen /opt/x/tensorfs/leases /usr/local/lib/cozy/strassen /run/sshd /root/.ssh; echo {} > /opt/x/tensorfs/refs/qwen/qwen3.5-9b.json; echo theirs > /usr/local/lib/cozy/strassen/libstrassen_kernels_sm120.so; echo theirs > /usr/local/lib/cozy/strassen/libvarena.so
printf '#!/bin/sh\ncase "$*" in *compute-apps*) ;; *memory.used*) echo 0 ;; *) echo none ;; esac\n' > /usr/local/bin/nvidia-smi; chmod 755 /usr/local/bin/nvidia-smi; cp /key.pub /root/.ssh/authorized_keys; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; exec /usr/sbin/sshd -D -e
""")
sh = lambda *a, **k: subprocess.run(a, capture_output=True, text=True, **k)
o = sh("docker", "run", "-d", "--name", "box", "-p", "2222:22", "-v", f"{T}/setup.sh:/setup.sh:ro", "-v", f"{key}.pub:/key.pub:ro", "ubuntu:24.04", "bash", "/setup.sh"); print(o.stdout, o.stderr[-300:])
for _ in range(90):
    if sh("ssh", "-p", "2222", "-i", key, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "root@127.0.0.1", "true").returncode == 0: break
    time.sleep(2)
else: print(sh("docker", "logs", "box"))
t = time.time(); q = subprocess.Popen(["bash", T / "on.sh", "2222", "root@127.0.0.1"], start_new_session=True)
while q.poll() is None and time.time() - t < 150:
    time.sleep(3)
    if 20 < time.time() - t < 24: print("--- its kernels:\n", sh("docker", "exec", "box", "bash", "-c", "ls -la /home/cardcheck/.cozy/sidecars/v0.30.0-dev; head -c 20 /home/cardcheck/.cozy/sidecars/v0.30.0-dev/*").stdout, flush=True)
if q.poll() is None: print("--- ended after 150 s", flush=True); os.kill(q.pid, signal.SIGTERM)
print("on.sh:", q.wait(120), f"{time.time() - t:.0f} s"); print(sh("bash", "-c", f"ls -la {T}/results-*/ {T}/results-*/card-results; tail -n 30 {T}/results-*/card.log").stdout[-6000:])
print("--- left there:", sh("docker", "exec", "box", "bash", "-c", "id cardcheck; ls -A /root /home; ps -eo user,args; cat /opt/x/tensorfs/refs/qwen/*").stdout, flush=True)
