#!/bin/bash
# on-card.sh <command> …: small.sh's side on the rental, as root. /srv/small has the builds and scripts; `pairs` runs #5867, cr-607 and line 16, `refs` runs #5875.
set -euo pipefail
S=/srv/small; say() { echo "$(date -u +%T) $*"; }
as() { local u=$1 b=$2; shift 2; su - "$u" -c "unset XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS; export PATH=$S/$b/bin:\$PATH NO_COLOR=1; cd ~; $*" < /dev/null; }
stop() { local u; for u in "${@:-pairs refs}"; do for u in $u; do pkill -u "$u" || true; for _ in $(seq 50); do pgrep -r S,R,D,T -u "$u" > /dev/null || break; sleep .2; done; pkill -9 -u "$u" || true; done; done; sleep 1; }
is() { say "$2: $("$S/$2/bin/cozy" --version), $(as "$1" "$2" "python3 -I $S/running.py $S/$2/bin/cozy" 2>&1 || true)"; }
card() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
bare() { local n=0; until [ "$(card)" -lt 700 ]; do sleep 2; ((++n < 30)) || { say "something is on the card: $(card) MiB"; nvidia-smi; exit 4; }; done; } # nothing else may be on the card
judged() { # judged <part> <build> <build>: both once, and once more the other way round if a limit is broken
    local p=$1 a=$2 b=$3; as pairs "$b" "python3 -I $S/pair.py ~/out judge $p $a $b" && return 0; say "$p: once more by itself"
    pair "$p" "$b" "$a"; as pairs "$b" "python3 -I $S/pair.py ~/out judge $p $a $b"; }
pair() { local p=$1 b; shift; for b in "$@"; do bare; as pairs "$b" "python3 -I $S/pair.py ~/out run $p $b $S/clip.mp4" || say "$p on $b: something failed"; is pairs "$b"; stop pairs; done; }
case $1 in
users) for u in pairs refs; do id $u > /dev/null 2>&1 || useradd -m -s /bin/bash $u; install -d -m700 -o $u -g $u /home/$u/.cozy; done
    for b in $S/*/bin/cozy; do say "$($b --version) ${b#$S/}"; done; nproc; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; cat /sys/fs/cgroup/memory.max; df -h /srv /home | tail -2;;
fetch) # fetch <user> <build> <model[:lane]>…: before the timed parts
    u=$2 b=$3; shift 3; as $u $b "[ -d ~/first ] || cozy new ~/first --unencrypted --no-open" > /dev/null; for m in "$@"; do say "$m: $(as $u $b "cozy model install ${m/:/ --lane } --on local -y" 2>&1 | tail -1 | cut -c1-200)"; done; stop $u; df -h /home | tail -1;;
pr5867) for p in mask seed relay; do pair $p before after; judged $p before after || rc=1; done; exit ${rc:-0};;
cr607) for _ in 1 2; do pair colors rc colors; done; as pairs colors "python3 -I $S/pair.py ~/out judge colors rc colors";;
five) pair five colors;;
line16) mkdir -p $S/words; install -m755 $S/base/bin/cozy $S/words/base; install -m755 $S/head/bin/cozy $S/words/head; chmod -R a+rX $S/words; bare; as pairs head "python3 -I $S/qwen4/qwen4.py $S/words ~/qwen4"; rc=$?; stop pairs; exit $rc;;
own) bare; HOME=/root/card-tests $S/tests/bin/tests --test-threads=1 --nocapture large_keys_are_held_once_and_read_where_they_lie;;
refs) # refs <cases> [<build>…]: each case with the base first
    for c in $2; do [ $c != h3 ] || { echo refs > $S/ram.jsonl.guard; }; for b in ${3:-base head}; do bare; rc=0; as refs refs-$b "python3 -I $S/refs/refs.py ~/out $b $c" || rc=$?; say "$c on $b ended with $rc"; is refs refs-$b; stop refs; done; done; rm -f $S/ram.jsonl.guard;;
stop) stop; card; pgrep -r S,R,D,T -u pairs,refs -a || say "nothing of ours runs";;
*) echo "what is $1?" >&2; exit 2;;
esac
