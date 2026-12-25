#!/bin/bash
# card.sh, as root on a rented machine whose own work is over: gives a user of its own the builds beside this file and a copy of the
# model that is there, runs card.py as that user, and takes the user away again. Results: /root/card-results
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) who=cardcheck model=qwen/qwen3.5-9b
say() { echo "$(date +%T) $*"; }
command -v python3 >/dev/null || { say "no python3 here"; exit 1; }
# A rental's own engine holds up to 1.1 GiB while it's idle.
busy() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; }
if busy; then say "another program uses the card, so nothing was started:"; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader; exit 1; fi
id $who >/dev/null 2>&1 && { say "the user $who is still there, from an earlier run?"; exit 1; }
useradd -m -s /bin/bash $who; home=$(getent passwd $who | cut -d: -f6)
end() { pkill -TERM -u $who || true; for _ in $(seq 60); do pgrep -u $who >/dev/null || break; sleep 0.5; done; pkill -KILL -u $who || true; rm -rf /root/card-results; [ -d "$home/out" ] && { rm -rf "$home/out/projects" "$home/out/cozy" "$home/out/big" "$home/out/files" "$home"/out/*.pass "$home"/out/*.recovery; cp -r "$home/out" /root/card-results; chown -R root: /root/card-results; }; userdel -r $who 2>/dev/null || true; [ -z "${was:-}" ] || chmod "$was" /var/lib/cozy; say "left of $who: $(pgrep -u $who 2>/dev/null | wc -l) processes; on the card: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; echo CARDDONE; }
# A build that sees the image's own machine takes this computer's for that one, and starts none of its own.
was=$(stat -c %a /var/lib/cozy 2>/dev/null || true); [ -z "$was" ] || chmod 700 /var/lib/cozy
trap end EXIT; trap 'exit 1' TERM INT HUP
# The model as it is here: its store is only read, and copied on this disk, which takes seconds. Downloaded only if there's none or no room.
# Of several stores the smallest that can have the weights: a rental's own may hold every model.
found() { [ ! -d "$1" ] || timeout 60 find "$1" -maxdepth 9 \( -path /proc -o -path /sys -o -path /dev \) -prune -o -path "*/tensorfs/refs/$model.json" -print 2>/dev/null || true; }
stores=$(for top in /var/lib /root /home /srv /workspace /data /mnt /opt; do found $top; done); [ -n "$stores" ] || stores=$(found /)
store=$(while read -r f; do [ -z "$f" ] || du -sm "${f%/refs/"$model".json}"; done <<< "$stores" | sort -n | awk -F'\t' '$1 >= 1000 { print $2; got = 1; exit } { most = $2 } END { if (!got) print most }')
if [ -n "$store" ]; then
  needs=$(du -sm "$store" | cut -f1) room=$(df -m --output=avail "$home" | tail -1)
  say "the model is in $store: $needs MB, $room MB free"; install -d -o $who -g $who "$home/.cache"
  if cp -a --reflink=always "$store/refs" "$home/.cache/try" 2>/dev/null || [ "$room" -gt $((needs + 10000)) ]; then
    rm -rf "$home/.cache/try"; time cp -a --reflink=auto "$store" "$home/.cache/tensorfs"
    rm -rf "$home"/.cache/tensorfs/{leases,uses,logs,tmp}/* "$home/.cache/tensorfs/owner.lock"; chown -R $who: "$home/.cache/tensorfs"
  else say "no room for a copy; it's downloaded"; fi
else say "the model isn't in a store here; it's downloaded"; fi
install -d -o $who -g $who -m700 "$home/.cozy"; printf 'dev = true\n' > "$home/.cozy/config.toml"; chown $who: "$home/.cozy/config.toml"; chmod 600 "$home/.cozy/config.toml"
# The kernels made for these builds (`kernel-blobs-eb9b3e605218`), where a build looks first: the machine's own are of another commit. The NVIDIA libraries are the machine's.
kernels="$home/.cozy/sidecars/v0.30.0-dev"; install -d -o $who -g $who -m700 "$home/.cozy/sidecars" "$kernels"; cp "$here"/kernels/*.so "$kernels/"
for f in /usr/local/lib/cozy/strassen/*; do [ ! -e "$f" ] || [ -e "$kernels/${f##*/}" ] || ln -s "$f" "$kernels/"; done; chown -hR $who: "$home/.cozy/sidecars"; say "its kernels: $(ls "$kernels" | wc -l) files, $(find "$kernels" -type f | wc -l) of them for these builds"
cp -r "$here/bins" "$here/card.py" "$here/big.wasm" "$home/"; chown -R $who: "$home/bins" "$home/card.py"; chmod 755 "$home"/bins/*
say "the machine: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader), load $(cut -d' ' -f1 /proc/loadavg)"
su - $who -c "unset XDG_RUNTIME_DIR; timeout 2700 python3 -u ~/card.py ~/bins ~/out $*" || say "card.py ended with $?"
