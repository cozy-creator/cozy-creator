#!/bin/bash
# run.sh <rental> <results folder> [minutes, 20]: all of cl-1543 on a card, from a computer that is signed in to GitHub and has rented the
# machine (RTX 5090, 90 GB of free disk, rented with --ssh, nothing else on the card). Results come home after every phase. It begins nothing it hasn't the time
# for, and never ends the rental: do that yourself. PHASES="setup plain:9b:head …" does only those.
set -euo pipefail
M=$1; mkdir -p "$2"; HOMEWARD=$(cd "$2" && pwd); END=$(($(date +%s) + ${3:-20} * 60)); cd "$(dirname "$0")"; R=cozy-creator/cozy-creator
on() { cozy machine ssh "$M" -- "$@"; }
say() { echo "$(date -u +%T) $*" | tee -a "$HOMEWARD/run.log"; }
# From the first phase on, as setup doesn't touch the card. A rental ends after 15 minutes without a job, and forgets the pause of its own preloading when Calcifer restarts here.
alive() {
    local was="" now n=0; while :; do
        now=$(pgrep -o -f 'cozy calcifer$' || true); if [ -n "$now" ] && [ "$now" != "$was" ]; then timeout 60 cozy machine evict "$M" -y >> "$HOMEWARD/alive.log" 2>&1 && was=$now || true; fi
        [ $((n++ % 60)) != 0 ] || timeout 60 cozy machine keepalive "$M" >> "$HOMEWARD/alive.log" 2>&1 || true
        sleep 5; done
}
home() { on "tar -czf - -C /opt/fit out" > "$HOMEWARD/out.tgz.new" && tar -tzf "$HOMEWARD/out.tgz.new" > /dev/null && mv "$HOMEWARD/out.tgz.new" "$HOMEWARD/out.tgz" && tar -xzf "$HOMEWARD/out.tgz" -C "$HOMEWARD"; }
# The machine gets links that work for some minutes, never a token: `run <id> <artifact>` and `asset <release> <file>`.
signed() { curl -sS -o /dev/null -w '%{redirect_url}' -H "Accept: $2" -K - "$1" <<< "header = \"Authorization: Bearer $(gh auth token)\""; }
run() { signed "https://api.github.com/repos/$R/actions/artifacts/$(gh api "repos/$R/actions/runs/$1/artifacts?per_page=100" --jq "[.artifacts[]|select(.name==\"$2\" and .expired==false)][0].id")/zip" application/json; }
asset() { signed "$(gh api "repos/$R/releases/tags/$1" --jq ".assets[]|select(.name==\"$2\").url")" application/octet-stream; }
setup() {
    local t; t=$(mktemp); { echo 'set -euo pipefail; F=/opt/fit; D=$(mktemp -d); mkdir -p $F'
        grep -v '^#' builds.txt | while read -r name kind from what; do u=$("$kind" "$from" "$what"); case $u in https://*) echo "curl -fsS --retry 3 -o \$D/$name.zip '$u' &";; *) echo "no link for $name" >&2; exit 1;; esac; done
        echo 'wait'
        cat <<'S'
# All of cuDNN has to be there (cr-538): the system's, or beside the image's kernels, or beside those of somebody else on the machine.
S=/usr/local/lib/cozy/strassen; P=libcudnn_engines_tensor_ir.so.9
ldconfig -p | grep $P || { for S in $S /opt/joint/lib/cozy/strassen /opt/joint/*/lib/cozy/strassen ""; do [ ! -e "$S/$P" ] || break; done; }
[ -n "$S" ] || { echo "no folder with all of cuDNN"; exit 1; }; echo "kernels from $S"
for arm in head base; do
    rm -rf $F/$arm; mkdir -p $F/$arm/bin $F/$arm/lib/cozy; python3 -I -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $D/$arm.zip $F/$arm/bin; chmod 755 $F/$arm/bin/*
    cp -al $S $F/$arm/lib/cozy/; rm -f $F/$arm/lib/cozy/strassen/libstrassen_kernels_sm120.so; install -m755 $D/kernels.zip $F/$arm/lib/cozy/strassen/libstrassen_kernels_sm120.so
    id fit-$arm >/dev/null 2>&1 || useradd -m -s /bin/bash fit-$arm
    su - fit-$arm -c 'mkdir -p ~/.cozy; printf "dev = true\n[machine]\nroot = \"$HOME/.cozy/machine\"\n" > ~/.cozy/config.toml'
done
# The same program asks both builds, beside the `cozy` it finds.
cp $F/head/bin/cozy-journeys $F/base/bin/; rm -rf $D $F/out; chmod -R a+rX $F; mkdir -p $F/out
{ sha256sum $F/*/bin/* $F/*/lib/cozy/strassen/libstrassen_kernels_sm120.so; for arm in head base; do echo "$arm $($F/$arm/bin/cozy --version)"; done; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader; nproc; free -g | sed -n 2p; df -h / | tail -1; } | tee $F/out/machine.txt
S
    } > "$t"; on nice -n 19 bash -s < "$t"; rm -f "$t"; for f in card.sh chats.py summaries.py tries.py near.py knows.py knows.json requests.json long-chat.json models.txt; do on "cat > /opt/fit/$f" < $f; done
}
# It runs on the machine by itself, so that a broken line here doesn't stop it.
phase() {
    local left=$(((END - $(date +%s)) / 60)) most=$2 last; rc=""; [ "$left" -ge "${3:-2}" ] || { say "$1 left out: $left minutes left"; return 0; }
    most=$((most < left ? most : left)); last=$(($(date +%s) + most * 60 + 60))
    on "cd /opt/fit; rm -f rc; setsid bash -c 'bash card.sh $1 $most > /opt/fit/out/${1//:/-}.txt 2>&1; echo \$? > rc' > /dev/null 2>&1 < /dev/null &"
    while [ -z "$rc" ]; do sleep 5; rc=$(on "cat /opt/fit/rc 2>/dev/null" 2>/dev/null || true); [ "$(date +%s)" -lt "$last" ] || rc=${rc:-"nothing: it hangs"}; done
    [ "${rc%%:*}" != nothing ] || on "pkill -f '[c]ard.sh $1'; pkill nvidia-smi; pkill -u fit-head; pkill -u fit-base" || true
    home || say "its results didn't come home"; tail -n 25 "$HOMEWARD/out/${1//:/-}.txt" | cut -c1-600; say "$1 ended with $rc"
}
A=""; trap '[ -z "$A" ] || kill $A 2>/dev/null || true' EXIT
# A phase, the most minutes it takes, and the fewest it's worth beginning with. What matters most comes first.
while read -r name most least; do
    case " ${PHASES:-$name} " in *" $name "*) ;; *) continue;; esac
    say "$name"; case $name in setup) setup 2>&1 | tee -a "$HOMEWARD/run.log";; *) [ -n "$A" ] || { alive & A=$!; }; phase "$name" "$most" "$least" < /dev/null; [ "$rc" != 3 ] || break;; esac
done < phases.txt
python3 -I read.py "$HOMEWARD/out" | tee "$HOMEWARD/found.txt"; say "all done; the rental is still running"
