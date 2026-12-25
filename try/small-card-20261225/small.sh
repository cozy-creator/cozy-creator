#!/bin/bash
# small.sh <rental, rented with --ssh> <results folder> <part…>: the small card session of 25 December (second.md's lines 16 and 17, #5867, cr-607, #5875). From a computer that is signed in to GitHub and the Hub. It rents and ends nothing.
# Parts, in this order: old (the build that reads the old files too, its path in OLD), setup, line17, look (are the pictures there), pr5867, cr607, line16, refs:own,one,tight,usual,fix,two,h3 (#5875 with its base; fix is #5852), five, home.
# Limits: a run over 3% slower or 100 MiB more runs once more by itself; no part starts 105 minutes after the rental did, the machine ends at 140.
set -euo pipefail
M=$1; mkdir -p "$2"; TO=$(cd "$2" && pwd); shift 2; H=$(cd "$(dirname "$0")" && pwd); E=$H/..; R=cozy-creator/cozy-creator; S=/srv/small
on() { cozy machine ssh "$M" -- "$@"; }
say() { echo "$(date -u +%T) $*" | tee -a "$TO/log.txt"; }
eval "$(sed -n '/^link() {/,/^    case /p' "$H/../next-card-20261225/session.sh")" # link <run> <artifact>: a link that works for some minutes, never a token
far() { # far <name> <on-card.sh's arguments>: runs there by itself, so that a broken line here doesn't stop it
    local name=$1 rc="" seen=0 n; shift; on "rm -f $S/$name.ended; setsid bash -c 'bash $S/on-card.sh $* > $S/$name.txt 2>&1; echo \$? > $S/$name.ended' > /dev/null 2>&1 < /dev/null &" < /dev/null
    [ -z "${LEAVE:-}" ] || return 0
    while [ -z "$rc" ]; do sleep 5; rc=$(on "cat $S/$name.ended 2>/dev/null" < /dev/null 2>/dev/null || true); n=$(on "cat $S/$name.txt" < /dev/null 2>/dev/null | tee "$TO/$name.txt" | wc -l) || true
        if ((n > seen)); then tail -n +$((seen + 1)) "$TO/$name.txt" | cut -c1-700; seen=$n; fi; done
    say "$name ended with $rc"; return "$rc"; }
builds() { # builds [<name>…]: fetched there; all of builds.txt if none is named
    { echo "set -euo pipefail; S=$S; mkdir -p \$S; D=\$(mktemp -d -p /srv); trap 'rm -rf \$D' EXIT; P="
      while read -r name run what commit; do case $name in \#*|"") continue;; esac; [ $# = 0 ] || [[ " $* " = *" $name "* ]] || continue; url=$(link "$run" "$what") || { say "$name isn't built yet" >&2; continue; }
        echo "( curl -fsS --retry 3 -o \$D/$name.zip '$url'; mkdir -p \$D/$name \$S/$name/bin; python3 -I -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \$D/$name.zip \$D/$name; f=\$(find \$D/$name -type f \( -name cozy -o -name tests -o -name 'cozy-*' -o -name $name \) ! -name '*.sha256' | head -1); install -m755 \$f \$S/$name/bin/$([ "$name" = tests ] && echo tests || echo cozy)"
        [ "$commit" = - ] || echo "\$S/$name/bin/cozy --version | grep -qF 'g${commit:0:8}' || { echo 'WRONG COMMIT: $name'; \$S/$name/bin/cozy --version; exit 3; }"; echo ") & P=\"\$P \$!\""
      done < "$H/builds.txt"; echo 'for p in $P; do wait $p; done; chmod -R a+rX $S'; } | on bash -s; }
setup() {
    on "command -v curl python3 file ffmpeg > /dev/null && command -v ffmpeg > /dev/null || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates python3 file ffmpeg procps; } > /tmp/apt.txt 2>&1" < /dev/null # the image has none of them
    builds
    ( cd "$E"; tar -cf - --transform 's,^small-card[^/]*/,,;s,^cr-593[^/]*/,qwen4/,;s,^cr-587[^/]*/,refs/,;s,^next-card[^/]*/,,' small-card-20261225/{on-card.sh,pair.py,ram.py} cr-593-qwen4s-words-20261225/{qwen4.py,asks.py} cr-587-references-held-once-20261225/refs.py next-card-20261225/{running.py,tight.webp} ) | on "tar -xf - -C $S --no-same-owner; cp $S/tight.webp $S/refs/; chmod -R a+rX $S; pkill -f $S/ram.py; setsid python3 -I $S/ram.py $S/ram.jsonl > /dev/null 2>&1 < /dev/null & sleep 1; tail -1 $S/ram.jsonl"
    far users users
    LEAVE=1 far fetch-refs fetch refs refs-base qwen/qwen-image-2.1@0.1.0:int8 atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1:q8_0 alibaba-pai/qwen-image-2.1-fun-acc@0.1.1 madebyollin/texture-fix-vae@0.3.0 black-forest-labs/flux-3-klein@0.1.0:int8 dreamfast/qwen3-vl-4b-heretic-klein@0.2.0 kopper/relayvsr minimaxai/minimax-h3@1.0.0-rc.8:int8 alibaba-pai/minimax-h3-turbo-lora@1.0.1
    LEAVE=1 far fetch-pairs fetch pairs before zhengpeng7/birefnet bytedance-seed/seedvr2-7b@0.1.1 kopper/relayvsr openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1 qwen/qwen3.5-9b@0.2.2 llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0; }
old() { cozy machine update "$M" --engine "$OLD" -y 2>&1 | tail -3; cozy machine show "$M" | tee "$TO/show.txt"; grep -q held "$TO/show.txt" || { say "the machine doesn't hold the build"; return 1; }
    sleep 20; cozy machine logs "$M" engine -n 0 > "$TO/engine-0.log" 2>&1 || true; grep "provisioning missing" "$TO/engine-0.log" || say "no line 'provisioning missing' in $(wc -l < "$TO/engine-0.log") lines of the engine's log"; } # cr-538
line17() { bash "$E/tfs-325-wave-2-runs-20261225/four.sh" "$M" "$TO/four" 2>&1 | tee "$TO/four.txt"; cozy machine logs "$M" engine -n 0 > "$TO/engine-17.log" 2>&1 || true; grep "provisioning missing" "$TO/engine-17.log" || true; cozy machine evict "$M" -y; }
look() { find "$TO/four" -path '*/files/*' -type f | sort; cat "$TO/four/compare.txt"; }
clip() { # line 17's video of the bicycle is what gets enlarged; without it, a slow pan over the lighthouse
    local v; v=$(find "$TO/four/h3-v2/files" -name '*.mp4' 2>/dev/null | head -1); [ -n "$v" ] || { v=$TO/pan.mp4; ffmpeg -v error -y -loop 1 -i "$E/next-card-20261225/tight.webp" -t 3 -r 24 -vf "scale=1066:-2,crop=832:480:x='(iw-ow)*t/3':y='(ih-oh)/2'" -c:v libx264 -crf 12 -pix_fmt yuv420p "$v"; }
    ffmpeg -v error -y -i "$v" -vf "scale=640:360:force_original_aspect_ratio=increase,crop=640:360" -frames:v 72 -an -c:v libx264 -crf 12 -pix_fmt yuv420p "$TO/clip.mp4"; on "cat > $S/clip.mp4; chmod a+r $S/clip.mp4" < "$TO/clip.mp4"; }
there() { local n=0; until [ "$(on "ls $S/fetch-$1.ended 2>/dev/null | wc -l" < /dev/null | tr -d '\r')" = 1 ]; do ((n++ % 6)) || say "still fetching for $1: $(on "tail -1 $S/fetch-$1.txt; df -h /home | tail -1" < /dev/null | tr '\n' ' ')"; sleep 10; done; on "cat $S/fetch-$1.txt" < /dev/null | tee "$TO/fetch-$1.txt"; } # nobody downloads beside what's timed
home() { on "cd / && tar -czf - --exclude='project*' --exclude=cozy srv/small/*.txt srv/small/ram.jsonl \$(ls -d home/pairs/out home/pairs/qwen4 home/refs/out 2>/dev/null)" < /dev/null > "$TO/home.tgz"; mkdir -p "$TO/home"; tar -xzf "$TO/home.tgz" -C "$TO/home"; find "$TO/home" -type f | wc -l; }
( was=""; n=0; while sleep 5; do now=$(pgrep -o -f 'cozy calcifer$' || true); if [ -n "$now" ] && [ "$now" != "$was" ]; then timeout 60 cozy machine evict "$M" -y < /dev/null && was=$now || true; fi # a rental ends after 15 minutes without a job
    [ $((n++ % 40)) != 0 ] || timeout 60 cozy machine keepalive "$M" < /dev/null || true; done ) >> "$TO/alive.log" 2>&1 & ALIVE=$!; trap 'kill $ALIVE 2>/dev/null || true' EXIT
[ -e "$TO/began" ] || date +%s > "$TO/began"
for p in "$@"; do past=$((($(date +%s) - $(cat "$TO/began")) / 60)); [ $past -lt 105 ] || [ "$p" = home ] || { say "$past minutes: $p isn't started"; continue; }
    say "=== $p, minute $past"; began=$SECONDS; set +e; (set -e; case $p in refs:*) for c in $(tr , ' ' <<< "${p#refs:}"); do case $c in own) far refs-own own;; fix) far refs-fix-tight refs tight fix; far refs-fix-usual refs usual fix;; *) far "refs-$c" refs "$c";; esac; done;; pr5867) clip; there pairs; there refs; far pr5867 pr5867;; line16) there pairs; far line16 line16;; cr607) on "[ -x $S/colors/bin/cozy ]" < /dev/null || builds colors; far cr607 cr607;; five) far "$p" "$p";; old|setup|line17|look|home|clip|there) "$p";; *) echo "what is $p?"; exit 2;; esac); rc=$?; set -e
    if [ $rc = 0 ]; then say "$p is through, $((SECONDS - began)) s"; else say "$p FAILED with $rc, $((SECONDS - began)) s"; [ "$p" != setup ] && [ "$p" != old ] || exit 1; fi; done
