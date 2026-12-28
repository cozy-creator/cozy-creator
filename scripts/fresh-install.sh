#!/usr/bin/env bash
# fresh-install.sh <release>: Cozy installed on this computer as a stranger does it, by the release's own installer, then opened in a
# browser and removed as the README says (cl-1849). For a computer that has no Cozy, as a CI runner: it ends by deleting ~/.cozy.
#   <release>: a release's address (…/releases/download/<tag>), or a folder with its installers and archives, which is served here.
# What each step says goes to $OUT, with the page's picture. Fails with the steps that did.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) release=${1:?release} OUT=${OUT:-$PWD/fresh-install} failed=0
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
[ ! -e "$HOME/.cozy" ] || { echo "there's a Cozy here already: $HOME/.cozy"; exit 2; }
py=$(command -v python3 || command -v python)
check() { if [ "$2" = 0 ]; then echo "ok      $1"; else echo "FAILED  $1"; failed=1; [ -z "${3:-}" ] || tail -n 25 "$3" | sed 's/^/        /'; fi; }
says() { grep -qiE "$2" "$OUT/$1"; }
if [ -d "$release" ]; then
  port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  (cd "$release" && exec "$py" -m http.server "$port" --bind 127.0.0.1 > "$OUT/server.txt" 2>&1) & server=$!
  trap 'kill $server 2> /dev/null' EXIT
  release=http://127.0.0.1:$port
  for _ in $(seq 40); do curl -fsS -o /dev/null "$release/cozy-installer.sh" && break; sleep 0.5; done
fi
case $(uname -s) in Linux) os=linux ;; Darwin) os=macos ;; *) os=windows ;; esac
echo "Cozy from $release on $os"

# A step that hangs ends after five minutes, and fails.
limited() { perl -e 'alarm 300; exec @ARGV or exit 127' -- "$@"; }
if [ $os = windows ]; then
  powershell -NoProfile -ExecutionPolicy Bypass -c "\$env:COZY_DOWNLOAD_URL = '$release'; irm $release/cozy-installer.ps1 | iex" > "$OUT/1-install.txt" 2>&1; check "the installer ends well" $? "$OUT/1-install.txt"
  bin=$HOME/.local/bin/cozy.exe
else
  curl -LsSf "$release/cozy-installer.sh" | COZY_DOWNLOAD_URL=$release limited sh > "$OUT/1-install.txt" 2>&1; check "the installer ends well" $? "$OUT/1-install.txt"
  bin=$HOME/.local/bin/cozy
fi
[ -x "$bin" ]; check "cozy is in ~/.local/bin" $? "$OUT/1-install.txt"
cozy() { limited "$bin" "$@" < /dev/null; }
cozy --version > "$OUT/2-version.txt" 2>&1; ran=$?; check "it says its version: $(head -1 "$OUT/2-version.txt")" $ran "$OUT/2-version.txt"
says 1-install.txt 'cozy open'; check "the installer says what comes next" $?
cozy doctor > "$OUT/3-doctor.txt" 2>&1; check "doctor finds nothing wrong" $? "$OUT/3-doctor.txt"

# Every file for a GPU that this Cozy names for this system, as anybody can fetch it, and for a published release from that release.
cozy __cozy_runtime --print-kernel-pins > "$OUT/kernels.json" 2> "$OUT/kernels.txt"
"$py" - "$OUT/kernels.json" "$release" >> "$OUT/kernels.txt" 2>&1 <<'PY'
import hashlib, json, platform, sys, urllib.request
here = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}[platform.system()]
arch = {"arm64": "aarch64", "aarch64": "aarch64"}.get(platform.machine().lower(), "x86_64")
pins = [p for p in json.load(open(sys.argv[1]))["pins"] if (p["os"], p["arch"]) == (here, arch)]
assert pins or (here, arch) == ("windows", "aarch64"), "it names none"
for pin in pins:
    assert not sys.argv[2].startswith("https://github.com/") or pin["url"].startswith(sys.argv[2] + "/"), pin["url"]
    got = hashlib.sha256()
    with urllib.request.urlopen(pin["url"]) as file:
        while part := file.read(1 << 20): got.update(part)
    assert got.hexdigest() == pin["sha256"], pin["url"]
    print("ok", pin["url"])
PY
right=$?; check "the $(grep -c '^ok' "$OUT/kernels.txt") files it names for a GPU here can be fetched and are the right ones" $right "$OUT/kernels.txt"
if [ $os = macos ]; then cozy doctor --install-gpu > "$OUT/kernels-installed.txt" 2>&1; check "it installs them" $? "$OUT/kernels-installed.txt"; fi

mkdir -p "$OUT/projects"; cd "$OUT/projects" || exit 1
cozy new first --unencrypted --no-open -y > "$OUT/4-new.txt" 2>&1; check "a project is made" $? "$OUT/4-new.txt"
printf 'a long enough passphrase' > "$OUT/pass"
cozy new sealed --passphrase-file "$OUT/pass" --recovery-out "$OUT/recovery" --no-open -y > "$OUT/5-encrypted.txt" 2>&1; check "an encrypted project is made" $? "$OUT/5-encrypted.txt"
cozy open "$OUT/projects/first" --json > "$OUT/6-open.txt" 2>&1; check "cozy open answers" $? "$OUT/6-open.txt"
url=$("$py" -c 'import re, sys; print((re.findall(r"https?://127\.0\.0\.1[^\"\s]+", open(sys.argv[1], errors="replace").read()) or [""])[0])' "$OUT/6-open.txt")
(cd "$here/../web/journeys" && node "$here/fresh-page.mjs" "$url" "$OUT/7-page.png") > "$OUT/7-page.txt" 2>&1; check "the page draws, with no error in it" $? "$OUT/7-page.txt"
(cd first && cozy run flux.3-klein/image prompt='a red kite' ) > "$OUT/8-render.txt" 2>&1
if [ $os = linux ]; then says 8-render.txt 'GPU'; else says 8-render.txt "can't run models on"; fi; check "a render here says why it can't, and what to do instead" $? "$OUT/8-render.txt"
# Only of what's Latest: before that, `cozy update` puts the older Latest in its place where that has the higher number.
latest=$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/cozy-creator/cozy-creator/releases/latest)
if [ "cozy ${latest##*/v}" = "$(head -1 "$OUT/2-version.txt")" ]; then cozy update > "$OUT/9-update.txt" 2>&1; check "cozy update finds nothing newer" $? "$OUT/9-update.txt"; fi

# Signing in, at a Hub that's only a file here. The key it leaves is readable by this user alone.
hub=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
(cd "$here/../web/journeys" && exec node "$here/fresh-signin.mjs" hub "$hub" > "$OUT/hub.txt" 2>&1) & hub_pid=$!
trap 'kill $hub_pid ${server:-} 2> /dev/null' EXIT
cozy config set hub_url "http://127.0.0.1:$hub" > "$OUT/10-signin.txt" 2>&1
cozy restart -y >> "$OUT/10-signin.txt" 2>&1; cozy open "$OUT/projects/first" --json >> "$OUT/10-signin.txt" 2>&1
(cd "$here/../web/journeys" && node "$here/fresh-signin.mjs" page "$url" "$OUT/10-signin.png") >> "$OUT/10-signin.txt" 2>&1; check "signing in works on the page" $? "$OUT/10-signin.txt"
keys=0 others=0
for key in "$HOME"/.cozy/keys/*; do
  case $key in *.pub) continue ;; esac; [ -f "$key" ] || continue
  keys=$((keys + 1))
  if [ $os = windows ]; then
    icacls "$(cygpath -w "$key")" > "$OUT/rights.txt"; cat "$OUT/rights.txt" >> "$OUT/11-keys.txt"
    # Windows' own system and its administrators read every file.
    ! grep ':(' "$OUT/rights.txt" | grep -qviE "($USERNAME|SYSTEM|Administrators):\(" || others=$((others + 1))
  else
    ls -l "$key" >> "$OUT/11-keys.txt"; [ -z "$(find "$key" -perm /077 2> /dev/null || find "$key" -perm +077)" ] || others=$((others + 1))
  fi
done
[ $keys -gt 0 ] && [ $others = 0 ]; check "its $keys key files are this user's alone" $? "$OUT/11-keys.txt"

# As the README's "Remove cozy" says, from its own text; it has encrypted projects locked first.
(cd "$OUT/projects/sealed" && cozy vault lock -y) > "$OUT/12-remove.txt" 2>&1
fence=$([ $os = windows ] && echo powershell || echo sh) title=Linux; [ $os != macos ] || title=macOS; [ $os != windows ] || title=Windows
awk -v title="$title" -v fence="$fence" '/^## Remove|^### Remove/ {on=1} on && $0 ~ "^" title ".*:$" {mine=1} mine && $0 == "```" fence {print_on=1; next} print_on && $0 == "```" {exit} print_on' "$here/../README.md" > "$OUT/remove.txt"
[ -s "$OUT/remove.txt" ]; check "the README says how to remove it on $title" $?
if [ $os = windows ]; then
  (cat "$OUT/remove.txt") > "$OUT/remove.ps1"; powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$OUT/remove.ps1")" >> "$OUT/12-remove.txt" 2>&1
else
  bash "$OUT/remove.txt" >> "$OUT/12-remove.txt" 2>&1
fi
sleep 2; find "$HOME/.cozy" "$bin" >> "$OUT/12-remove.txt" 2> /dev/null
if [ $os = windows ] && [ -e "$bin" ]; then
  powershell -NoProfile -c "Get-Process | Where-Object Path -like '*cozy*' | Format-List Id, Path, StartTime; Get-Acl ~\.local\bin\cozy.exe | Format-List Owner, AccessToString" >> "$OUT/12-remove.txt" 2>&1
fi
[ ! -e "$HOME/.cozy" ] && [ ! -e "$bin" ]; check "nothing of it is left" $? "$OUT/12-remove.txt"
exit $failed
