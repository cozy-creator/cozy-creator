#!/bin/bash
# run.sh <part>...: the newest published RC build of cozy (release profile, the built page inside), an isolated home, a scratch project, Chrome.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); export W=${RUNNER_TEMP:?}/speed; mkdir -p "$W/out"
base=https://github.com/cozy-creator/cozy-creator/releases/download/rc-0.30.0
curl -fsSL "$base/SHA256SUMS" -o "$W/sums"
read -r sum name < <(grep -E 'cozy-.*linux-x86_64$' "$W/sums" | head -1)
curl -fsSL "$base/${name//+/%2B}" -o "$W/cozy"; echo "$sum  $W/cozy" | sha256sum -c -; chmod +x "$W/cozy"
sudo apt-get install -y -qq ffmpeg >/dev/null 2>&1 || { sudo apt-get update -qq; sudo apt-get install -y -qq ffmpeg >/dev/null; }
python3 -m venv "$W/venv"; "$W/venv/bin/pip" -q install playwright numpy pillow
# DISK=<ms>: the home and the projects on a disk that takes that long for each write, as a full or failing one does; 0 until a part disk=<ms>.
delay() { sz=$(sudo blockdev --getsz "$loop"); echo "0 $sz delay $loop 0 0 $loop 0 $1"; }
if [ -n "${DISK:-}" ]; then
  sudo modprobe dm-delay || { sudo apt-get install -y -qq "linux-modules-extra-$(uname -r)" >/dev/null; sudo modprobe dm-delay; }
  truncate -s 12G "$W.img"; loop=$(sudo losetup -f --show "$W.img"); delay 0 | sudo dmsetup create slow; sudo mkfs.ext4 -q /dev/mapper/slow; mkdir -p "$W.d"; sudo mount /dev/mapper/slow "$W.d"; sudo chown "$(id -u)" "$W.d"; cp -a "$W"/. "$W.d"/; export W=$W.d
fi
nproc; free -g | sed -n 2p; google-chrome --version
# A part is its script's name, with settings before it: HOLD=1,writes
for part in "$@"; do set=()
  if [[ $part == disk=* ]]; then sync; sudo dmsetup suspend slow; delay "${part#disk=}" | sudo dmsetup reload slow; sudo dmsetup resume slow; echo "one small write and sync:"; for _ in 1 2 3; do dd if=/dev/zero of="$W/t" bs=4k count=1 conv=fsync 2>&1 | tail -1; done; continue; fi
  case $part in *,*) IFS=, read -ra set <<< "${part%,*}" ;; esac; echo "PART $part"; env "${set[@]}" "$W/venv/bin/python" "$here/${part##*,}.py" || echo "PART $part ended $?"; done
