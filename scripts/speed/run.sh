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
nproc; free -g | sed -n 2p; google-chrome --version
# A part is its script's name, with settings before it: HOLD=1,writes
for part in "$@"; do set=(); case $part in *,*) IFS=, read -ra set <<< "${part%,*}" ;; esac; echo "PART $part"; env "${set[@]}" "$W/venv/bin/python" "$here/${part##*,}.py" || echo "PART $part ended $?"; done
