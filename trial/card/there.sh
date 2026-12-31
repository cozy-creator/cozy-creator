#!/bin/bash
# there.sh <seconds at most>: on the rental, as root. What the scripts need is checked first, then Qwen4 is fetched, then guides.py: the old guides against the new ones (cl-1965).
# It ends with ALL THROUGH only if nothing is missing, else with STOPPED AT. PRETEND: a script that sets up a pretended machine, and ON its name, for a dry run without a card.
set -uo pipefail; D=$(dirname "$(readlink -f "$0")") U=talker H=/home/talker; END=$(($(date +%s) + ${1:?seconds} - 30)); say() { echo "$(date -u +%T) $*"; }; stops() { say "STOPPED AT $*"; exit 1; }
TOOLS="ffmpeg python3 curl tar pgrep pkill su timeout"; lacks() { for c in $TOOLS; do command -v $c > /dev/null || echo $c; done; }
[ -z "$(lacks)" ] || { apt-get update -qq; apt-get -o DPkg::Lock::Timeout=60 install -y -qq ffmpeg python3 curl procps; } > /dev/null 2>&1; [ -z "$(lacks)" ] || stops "the start: no $(lacks | tr '\n' ' ')"
id $U > /dev/null 2>&1 || useradd -m -s /bin/bash $U; install -d -o $U -g $U -m 700 $H/.cozy $H/.cozy/bin; install -d -o $U -g $U $H/out; chmod 755 "$D"; chmod -R a+rX "$D"; chmod 755 "$D"/cozy-old "$D"/cozy-new || stops "the start: a program is missing"
python3 -c 'import ast,json,sys; ast.parse(open(sys.argv[1]).read()); json.load(open(sys.argv[2]))' "$D/guides.py" "$D/drafts.json" || stops "the start: the scripts"
as() { su - $U -c "unset XDG_RUNTIME_DIR; umask 022; ON=${ON:-local} $*" < /dev/null; }; install -o $U -g $U -m 755 "$D/cozy-new" $H/.cozy/bin/cozy; C=$H/.cozy/bin/cozy
for p in old new; do V=$(as "$D/cozy-$p --version") || stops "the start: the $p program doesn't run"; say "$p: $V"; w=$(sed -n "s/^$p //p" "$D/expect"); [ -n "$w" ] && [[ $V == *"+g$w"* ]] || stops "the start: the $p program is $V and not $w"; done
[ -n "${PRETEND:-}" ] || printf '[machine]\nvisible_devices = "0"\nstore = "%s/store"\nroot = "%s/.cozy/machine"\n' $H $H > $H/.cozy/config.toml; chown -R $U: $H/.cozy
say "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null), $1 s"; [ -z "${PRETEND:-}" ] || as "bash $PRETEND $C" || stops "the start: no pretended machine"
as "cd $H/out && $C new $H/out/warm --unencrypted --no-open > /dev/null; cd warm && $C config set machine.models_budget 500GB; timeout 1200 $C run qwen4/ask 'prompt=Say hello.' --on ${ON:-local} -y" | tail -2 | cut -c1-200; [ "${PIPESTATUS[0]}" = 0 ] || stops "the start: Qwen4 doesn't answer"; say "Qwen4 has said hello"
as "PRETEND=${PRETEND:-} END=$END timeout $((END - $(date +%s) + 15)) python3 -u $D/guides.py $H/out/guides"; c=$?; read -r r w l < $H/out/guides/count.txt || { r=0; w='?'; l='?'; }
# A guest's rows after ours (cl-1924: Ideogram without a language model), in what time is left. What becomes of them says nothing of ours.
s=$((END - $(date +%s) - 45)); [ ! -s "$D/guest/guest.sh" ] || { [ $s -lt 180 ] && say "NEWS no time for the guest: $s s"; } || { install -d -o $U -g $U $H/out/guest; as "PRETEND=${PRETEND:-} END=$((END - 45)) timeout $((s + 10)) bash $D/guest/guest.sh $C $H/out/guest"; g=$?; say "GUEST ended with $g, $(grep -c . $H/out/guest/rows.jsonl 2> /dev/null) rows"; }
pkill -TERM -u $U
[ "$c" = 0 ] && { say "ALL THROUGH"; exit 0; }; stops "$r right, $w wrong, $l left out (ended with $c)"
