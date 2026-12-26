"""Can a runner record a disk's writes (dm-log-writes)? What of device mapper is there?"""
import subprocess
def sh(c): o = subprocess.run(c, shell=True, capture_output=True, text=True); print(f"$ {c}\n{(o.stdout + o.stderr).strip()[:1500]}", flush=True)
for c in ("uname -r", "ls /lib/modules/$(uname -r)/kernel/drivers/md | tr '\\n' ' '", "sudo modprobe dm-log-writes; echo $?", "sudo modprobe dm-snapshot; echo $?", "sudo modprobe dm-flakey; echo $?", "sudo dmsetup targets",
          "zgrep -h 'DM_LOG_WRITES\\|DM_FLAKEY\\|DM_SNAPSHOT' /boot/config-$(uname -r)", "apt-cache policy linux-modules-extra-$(uname -r) | head -4", "sudo apt-get install -y -q linux-modules-extra-$(uname -r) 2>&1 | tail -2; sudo modprobe dm-log-writes; echo $?; sudo dmsetup targets | grep -i log"): sh(c)
