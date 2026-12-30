#!/bin/bash
# go.sh <load|B1|B2|B3|B4|B5>: one row of the last whole pass (xs-300), on the rental, as root. The programs lie in /opt/room/$WAS (5ba1c1c5d9) and /opt/room/$NOW (T), each with bin/cozy and its own lib, as setup.sh leaves them;
# the models in /home/room/store. MOST: seconds at most, by default as below. Everything is written to /home/room/xs300/<row>/, log.txt among it.
# The last line is "<row> GREEN", "<row> RED: why" (exit 1) or "<row> NOT WHOLE: why" (exit 2). However it ends, no process of the user `room` is left. It neither rents nor ends anything.
set -uo pipefail; B=${1:?load, B1, B2, B3, B4 or B5}; F=/opt/room H=/home/room NOW=${NOW:-head} WAS=${WAS:-was}; O=$H/xs300/$B
declare -A M=([load]=1200 [B1]=1500 [B2]=2100 [B3]=420 [B4]=1560 [B5]=420); MOST=${MOST:-${M[$B]:?no such row}}; END=$(($(date +%s) + MOST))
[ "$(id -u)" = 0 ] && id room > /dev/null 2>&1 && [ "$(dirname "$(readlink -f "$0")")" = $F ] || { echo "$B NOT WHOLE: this isn't the rental"; exit 2; }
for p in $NOW $WAS; do [ -x $F/$p/bin/cozy ] || { echo "$B NOT WHOLE: no program in $F/$p/bin"; exit 2; }; done
for c in ffmpeg ffprobe python3 pgrep; do command -v $c > /dev/null || { echo "$B NOT WHOLE: no $c here: prepare.sh hasn't run"; exit 2; }; done; [ "$B" != B4 ] || [ -e $F/pw/ready ] || { echo "$B NOT WHOLE: no browser here: prepare.sh hasn't run"; exit 2; }
[ "$B" = load ] || for x in beekeeper cellist glazier scene clip; do ls $H/given/$x.* > /dev/null 2>&1 || { echo "$B NOT WHOLE: no $x: \`go.sh load\` hasn't run"; exit 2; }; done
rm -rf "$O"; install -d -o room -g room $H/xs300 "$O"; exec > >(tee -a "$O/log.txt") 2>&1
ends() { local u i; for u in room desk attic; do id $u > /dev/null 2>&1 || continue; pkill -TERM -u $u; for i in $(seq 40); do pgrep -u $u > /dev/null || break; sleep .1; done; pkill -KILL -u $u; for i in $(seq 40); do pgrep -u $u > /dev/null || break; sleep .1; done; done; }
over() { local c=$1; shift; trap - EXIT; ends; echo "$B $*"; sleep .3; exit "$c"; }
trap 'over 2 "NOT WHOLE: it was stopped"' EXIT INT TERM HUP
left() { echo $((END - $(date +%s))); }
home() { ends; rm -rf $H/.cozy $H/.cache/cozy; install -d -o room -g room -m 700 $H/.cozy; printf '[machine]\nvisible_devices = "0"\nstore = "%s/store"\nroot = "%s/.cozy/machine"\n' $H $H > $H/.cozy/config.toml; chown room: $H/.cozy/config.toml; }
# start <program> <name> <seconds> <script> <part>...: one fresh start of Cozy, with the models that are on the disk
start() { local p=$1 n=$2 s=$3 x=$4; shift 4; [ "$(left)" -gt 60 ] || return 3; local cut=; [ "$(left)" -gt "$s" ] || { s=$(left); cut=1; }; home; su - room -c "unset XDG_RUNTIME_DIR; CUT=$cut ARM=$p END=$(($(date +%s) + s)) timeout $((s + 8)) python3 -u $F/$x.py $F/$p/bin/cozy $O/$n $*" < /dev/null & wait $!; } # waited for, so that a kill is heard at once
judge() {  python3 -I $F/judge.py "$B" "$NOW" "$WAS" "$O" "$1"; }
# both <starts of each side> <seconds> <part>...: strictly in turns, the old one first; it stops where the new one fails and the old one doesn't
both() { local k=$1 s=$2 i; shift 2; for i in $(seq "$k"); do for p in $WAS $NOW; do start $p $p-$i "$s" rows "$@" || { [ $? = 3 ] && over 2 "NOT WHOLE: no time left at $p-$i"; }; done; r=$(judge now) || over 1 "RED: $r"; done; r=$(judge end); c=$?; echo "$r"; case $c in 0) over 0 GREEN;; 1) over 1 "RED: $(tail -1 <<< "$r")";; *) over 2 "NOT WHOLE: $(tail -1 <<< "$r")";; esac; }
echo "$(date -u +%T) $B, $MOST s at most; was: $($F/$WAS/bin/cozy --version), now: $($F/$NOW/bin/cozy --version)"
case $B in
  load) start $WAS load "$MOST" rows load core; grep -q " LOADED" "$O/log.txt" && over 0 GREEN; over 2 "NOT WHOLE: something isn't loaded";;
  B1) both 4 220 core;;
  B2) start $WAS first 200 rows edits > /dev/null; both "${STARTS:-2}" 560 film edits;;
  B3) both 1 200 six;;
  B4) start $NOW page $((MOST - 20)) b4; r=$(grep -E "WRONG|SHOWN" "$O/log.txt" | tail -40); if grep -q "WRONG" <<< "$r"; then over 1 "RED: $(grep WRONG <<< "$r" | head -1 | cut -c1-300)"; fi; grep -q "B4 IS WHOLE" "$O/log.txt" && over 0 GREEN; over 2 "NOT WHOLE: it didn't come to its end";;
  B5) bash $F/b5.sh "$O" "$NOW" "$WAS" "$END" & wait $!; c=$?; r=$(grep -E "WRONG|OPEN" "$O/log.txt" | head -1 | cut -c1-300); case $c in 0) over 0 GREEN;; 1) over 1 "RED: $r";; *) over 2 "NOT WHOLE: $r";; esac;;
esac
