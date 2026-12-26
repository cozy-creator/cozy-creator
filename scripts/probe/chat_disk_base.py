"""cl-1743: the same on a disk where each write takes long, as on a full or busy one, and in a project with many boxes. dm-delay under the
whole home and its projects; reads aren't slowed."""
import os, subprocess, sys, time
D = os.environ["PROBE_DIR"]
sh = lambda line: subprocess.run(["bash", "-euo", "pipefail", "-c", line], check=True, text=True, capture_output=True).stdout.strip()
sh("sudo modprobe dm-delay || { sudo apt-get update -qq; sudo apt-get install -y -qq linux-modules-extra-$(uname -r) > /dev/null; sudo modprobe dm-delay; }")
LOOP = sh(f"truncate -s 12G {D}.img; sudo losetup -f --show {D}.img"); SIZE = sh(f"sudo blockdev --getsz {LOOP}"); table = lambda ms: f"0 {SIZE} delay {LOOP} 0 0 {LOOP} 0 {ms}"
sh(f"echo '{table(0)}' | sudo dmsetup create slow; sudo mkfs.ext4 -q /dev/mapper/slow; mkdir -p {D}; sudo mount /dev/mapper/slow {D}; sudo chown $(id -u) {D}")
def disk(ms):
    sh(f"sync; sudo dmsetup suspend slow; echo '{table(ms)}' | sudo dmsetup reload slow; sudo dmsetup resume slow"); t = time.time()
    fd = os.open(f"{D}/t", os.O_CREAT | os.O_WRONLY); os.write(fd, b"x" * 4096); os.fsync(fd); os.close(fd); return (time.time() - t) * 1000
from chat_time import *
