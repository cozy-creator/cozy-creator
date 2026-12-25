#!/bin/bash
# errno_alone.sh [kernel…]: errno_alone.py on this kernel, and in a small machine with each of those.
set -uo pipefail
cd "$(dirname "$0")/../.."; sudo apt-get -q update >/dev/null; sudo apt-get -qy install xfsprogs btrfs-progs exfatprogs dosfstools dmsetup fuse3 unzip >/dev/null; mkdir -p "$HOME/h"; unzip -oq .vault-helper/*.zip -d "$HOME/h"; chmod +x "$HOME/h/securefs"; bad=0
if [ $# = 0 ]; then sudo python3 scripts/probe/errno_alone.py "$HOME/h/securefs" || bad=1; else
  sudo apt-get -qy install qemu-system-x86 busybox-static udev kmod python3-pip python3-venv virtiofsd >/dev/null 2>&1; python3 -m venv "$HOME/v"; "$HOME/v/bin/pip" -q install virtme-ng; sudo chmod 666 /dev/kvm; mkdir -p "$HOME/k"; cd "$HOME/k"
  for k in "$@"; do echo "=== $k"; timeout 900 "$HOME/v/bin/vng" -v -r "$k" --user root --rw --memory 3G -- "mount -t tmpfs none /mnt && WORK=/mnt python3 $OLDPWD/scripts/probe/errno_alone.py $HOME/h/securefs" 2>&1 | tail -60 || bad=1; done; fi
exit $bad
