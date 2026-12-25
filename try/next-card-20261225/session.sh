#!/bin/bash
# session.sh <rental, rented with --ssh and 400 GB of disk> <results folder> <until, UTC HH:MM> <part…>: the card session of 25 December for everybody (plan.md), from a computer that is signed in to GitHub.
# Parts: setup, words, norm, few, core, video, rewrite, summary, prompt, room, graded, and more below; `fits` and `peak` need no `setup`. Each can be run again by itself. Whatever runs on the rental goes through this script, because only it keeps the rental from ending after 15 minutes: `far <name> run <build> <command>` for what has no part of its own. It never ends the rental: do that yourself, and look at `cozy machine ls`.
set -euo pipefail
M=$1; mkdir -p "$2"; TO=$(cd "$2" && pwd); UNTIL=$3; shift 3; PARTS=$*; H=$(cd "$(dirname "$0")" && pwd); R=cozy-creator/cozy-creator; LIB=d7d49cfdcdce; S=/srv/card
E=$H/.. EVAL=${EVAL:-} # a cozy-eval with #5797
on() { cozy machine ssh "$M" -- "$@"; }
say() { echo "$(date -u +%T) $*" | tee -a "$TO/log.txt"; }
link() { # the machine gets links that work for some minutes, never a token
    local id url; id=$(gh api "repos/$R/actions/runs/$1/artifacts?per_page=100" --jq "[.artifacts[]|select(.name==\"$2\" and .expired==false)][0].id")
    url=$(curl -sS -o /dev/null -w '%{redirect_url}' -K - "https://api.github.com/repos/$R/actions/artifacts/$id/zip" <<< "header = \"Authorization: Bearer $(gh auth token)\"")
    case $url in https://*) echo "$url";; *) echo "no link for $2 of run $1" >&2; return 1;; esac; }
pub() { gh api "repos/$R/releases/tags/$1" --jq ".assets[]|select(.name==\"$2\")|\"'\(.browser_download_url)' \(.digest|ltrimstr(\"sha256:\"))\"" | grep .; }
far() { # far <name> <card.sh's arguments>: runs there by itself, so that a broken line here doesn't stop it
    local name=$1 rc="" seen=0 n; shift; on "rm -f $S/$name.ended; setsid bash -c 'bash $S/card.sh $* > $S/$name.txt 2>&1; echo \$? > $S/$name.ended' > /dev/null 2>&1 < /dev/null &" < /dev/null
    while [ -z "$rc" ]; do sleep 5; rc=$(on "cat $S/$name.ended 2>/dev/null" < /dev/null 2>/dev/null || true); n=$(on "cat $S/$name.txt" < /dev/null 2>/dev/null | tee "$TO/$name.txt" | wc -l) || true
        if ((n > seen)); then tail -n +$((seen + 1)) "$TO/$name.txt" | cut -c1-400; seen=$n; fi; done
    say "$name ended with $rc"; return "$rc"; }
home() { local name=$1; shift; on "cd / && tar -czf - $*" < /dev/null > "$TO/$name.tgz"; tar -tzf "$TO/$name.tgz" > /dev/null; } # home <name> <tar's arguments>

builds() { # builds <name…>: the lines that fetch these builds there, all if none is named; one that isn't built yet is left out if it's `fix`
    local name run what commit url
    echo "set -euo pipefail; S=$S; mkdir -p \$S/lib \$S/flat \$S/gguf \$S/llama \$S/gemma; D=\$(mktemp -d -p /srv); trap 'rm -rf \$D' EXIT; P="
    echo 'zip() { curl -fsS --retry 3 -o $D/$1.zip "$2"; mkdir -p $D/$1; python3 -I -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $D/$1.zip $D/$1; (cd $D/$1 && sha256sum -c --quiet SHA256SUM); }'
    echo 'file() { [ -e "$1" ] || { curl -fsSL --retry 5 -C - -o "$1.part" "$2"; [ -z "${3:-}" ] || echo "$3  $1.part" | sha256sum -c --quiet; mv "$1.part" "$1"; }; }'
    while read -r name run what commit; do case $name in \#*|"") continue;; esac; [ "$run" != - ] || continue; [ $# = 0 ] || [[ " $* " = *" $name "* ]] || continue
        url=$(link "$run" "$what") || { [ "$name" = fix ] || return 1; continue; }
        echo "( zip $name '$url'; mkdir -p \$S/$name/bin; f=\$(find \$D/$name -type f \( -name cozy -o -name $name \) | head -1); install -m755 \$f \$S/$name/bin/cozy; f=\$(find \$D/$name -type f -name tests); [ -z \"\$f\" ] || install -m755 \$f \$S/$name/bin/tests; \$S/$name/bin/cozy --version | grep -qF '+g${commit:0:8}' || { echo 'WRONG COMMIT: $name'; exit 3; } ) & P=\"\$P \$!\""
    done < "$H/builds.txt"
}

tools() { on "command -v curl python3 file > /dev/null || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates python3 file; } > /dev/null 2>&1" < /dev/null; } # the image has none of them
chip() { on "nvidia-smi --query-gpu=compute_cap --format=csv,noheader" < /dev/null | sed -n 1p | tr -dc 0-9 | sed 's/^/sm/'; }
library() { # the lines that fetch the kernels for this card and what comes from NVIDIA
    local sm; sm=$(chip)
    echo "file \$S/lib/libstrassen_kernels_$sm.so $(pub "kernel-blobs-$LIB" "libstrassen_kernels_$sm-linux-x86_64-$LIB.so") & P=\"\$P \$!\""
    echo "( file \$D/runtime.tar.gz $(pub "kernel-blobs-$LIB" "cuda-runtime-linux-x86_64-$LIB.tar.gz"); tar -xzf \$D/runtime.tar.gz -C \$S/lib ) & P=\"\$P \$!\""; }
scripts() {
    ( cd "$E"; tar -cf - --transform 's,.*20261224/quality,quality,;s,.*cr-521[^/]*/,joint/,;s,^\(cr-571\|next-card\)[^/]*/,,' next-card-20261225/{card.sh,opened.py,running.py,room.py,tight.py,tight.webp,series.py} cr-521-drafted-round-20261224/{quality,joint.py,three.py,warm.py,cudnn.sh,few_rows.py,kernels.py,check531.py} cr-571-run-speed-audit-20261224/rewrite-cost.sh ) | on "tar -xf - -C $S --no-same-owner; chmod -R a+rX $S"; }
setup() {
    ! grep -vE '^#' "$H/builds.txt" | awk -v p="${PARTS_NEED:-base norm products summary base-odds norm-odds products-odds}" 'BEGIN{split(p,a," ");for(i in a)w[a[i]]} ($1 in w)&&($2=="-"||$4=="-")' | grep . || { echo "not built yet" >&2; exit 2; }
    local t; t=$(mktemp); card=$(on "nvidia-smi --query-gpu=compute_cap,memory.total,driver_version --format=csv,noheader" < /dev/null | tr -d '\r'); say "card: $card"
    tools
    { builds
      library
      echo "file \$S/gguf/qwen4.gguf https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/81a0b3d826fcfb27cdc3a04ee91df94218a451d7/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf & P=\"\$P \$!\""
      echo "file \$S/gemma/gemma-4-12B-it-Q4_0.gguf https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/resolve/501d13dba70e3c02b1b12c78fd9e6b08ad413960/gemma-4-12B-it-Q4_0.gguf 3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70 & P=\"\$P \$!\""
      echo "file \$S/gemma/mmproj-gemma-4-12B-it-Q8_0.gguf https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/resolve/501d13dba70e3c02b1b12c78fd9e6b08ad413960/mmproj-gemma-4-12B-it-Q8_0.gguf 6b1088334bda27d7f293dcf426c0efaf1f1f20b65415ea354b695dbed9a0d65d & P=\"\$P \$!\""
      echo "for a in llama-b13683-bin-ubuntu-cuda-13.5-x64 cudart-llama-b13683-bin-ubuntu-cuda-13.5-x64; do ( curl -fsSL --retry 5 https://github.com/ggml-org/llama.cpp/releases/download/b13683/\$a.tar.gz | tar -xz --strip-components=1 -C \$S/llama ) & P=\"\$P \$!\"; done"
      echo 'for p in $P; do wait $p; done; chmod -R a+rX $S; ls $S/lib | wc -l; ls $S/llama | grep -c . ; df -h /srv | tail -1'
    } > "$t"; on bash -s < "$t" | tee "$TO/setup.txt"; rm -f "$t"
    scripts
    far user user; case " $PARTS " in *" video "*) h3 > "$TO/h3.txt" 2>&1 & ;; esac
    far models models openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1 qwen/qwen3.5-9b@0.2.2 black-forest-labs/flux-3-klein@0.1.0 dreamfast/qwen3-vl-4b-heretic-klein@0.2.0 qwen/qwen-image-2.1@0.1.0:int8 atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1:q8_0 alibaba-pai/qwen-image-2.1-fun-acc@0.1.1 madebyollin/texture-fix-vae@0.3.0; }
own() { # the machine's own Cozy gets the models of `summary` and `graded` while the questions are asked, which nobody times
    for m in openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1 qwen/qwen3.5-9b@0.2.2 "qwen/qwen-image-2.1@0.1.0 --lane int8" atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1 madebyollin/texture-fix-vae@0.3.0; do cozy model install $m --on "$M" -y < /dev/null 2>&1 | tail -1; done
    cozy machine evict "$M" -y | cut -c1-200; touch "$TO/own-models.done"; }
words() { # the RC against products, which has the norm too; if that's a no, norm by itself says whose fault it is
    far base ask base base.jsonl auto; far products ask products products.jsonl auto; far verdict judge pair base.jsonl products.jsonl
    if grep -q "^RULE: again" "$TO/verdict.txt"; then far base2 ask base base2.jsonl auto --seed 2; far products2 ask products products2.jsonl auto --seed 2; far verdict judge pair base.jsonl products.jsonl base2.jsonl products2.jsonl; fi
    if grep -q "^RULE: no" "$TO/verdict.txt"; then far normq ask norm norm.jsonl auto; far verdict-norm judge pair base.jsonl norm.jsonl; fi
    far base-off ask base base-off.jsonl off --kinds calc --most 60; far products-off ask products products-off.jsonl off --kinds calc --most 60; far differ judge words base-off.jsonl products-off.jsonl
    home words --exclude=home/q4/w/chat home/q4/w; }
norm() { # one length further away than the earlier build's worst text can be chance: five new texts there
    far norm series norm "$UNTIL"; for a in $(grep -o 'ASK AGAIN: again-[0-9]*' "$TO/norm.txt" | sort -u | cut -d' ' -f3); do far "$a" series "$a" "$UNTIL"; done; home norm "home/q4/out-*"; }
head() { if grep -qs "^RULE: no" "$TO/verdict.txt"; then echo norm; else echo products; fi; } # what the questions said no to isn't measured
few() { [ "$(head)" = products ] || { say "left out: the questions said no"; return 0; }; far few few "$UNTIL"; home few root/joint-out; }
runs() { local how=$1 rc=0; shift; far "room-$how" room "$how" "$@" || rc=$?; home "room-$how" home/q4/room; return $rc; } # room.py's modes
core() { runs core base "$(head)"; }
h3() { far h3-user @v4 user; far h3 @v4 models minimaxai/minimax-h3@1.0.0-rc.8:int8 alibaba-pai/minimax-h3-turbo-lora@1.0.1 && touch "$TO/h3.done"; on "bash $S/card.sh @v4 stop" < /dev/null; }
video() { # 70 GB come beside the other parts, by a user of their own; the card waits 5 minutes for them at most
    local rc=0 n=0; until [ -e "$TO/h3.done" ]; do sleep 5; ((++n < 60)) || { say "H3 isn't here: second session"; return 1; }; done
    far refs refs; far room-video @v4 room video base "$(head)" || rc=$?; home room-video home/v4/room; return $rc; }
rewrite() { runs rewrite base summary; }
room() { runs 24GiB base "$(head)"; }
fits() { # #5852: the 27B at 18 GiB, a chat that outgrows the card. Fetches only what it needs itself
    on "[ -x $S/fix/bin/cozy ] && [ -x $S/base/bin/cozy ] && [ -e $S/series.py ]" < /dev/null || { tools; { builds base fix; library; echo 'for p in $P; do wait $p; done; chmod -R a+rX $S'; } | on bash -s; scripts; far fits-user user; }
    far 27b models llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.1:q4_k; asked fits; }
fit() { # fit <results> <minutes> <phase…, or all of phases.txt>: #5702's own script, with two users of its own, whose Cozy it leaves running
    local rc=0 to=$1 most=$2; shift 2; ! on "[ -e $S/card.sh ]" < /dev/null || far stop stop; ( cd "$E/cl-1543-compaction-20261224/card"; [ $# = 0 ] || export PHASES="$*"; bash run.sh "$M" "$TO/$to" "$most" ) || rc=$?
    on "pkill -9 -u fit-head; pkill -9 -u fit-base; true" < /dev/null; return $rc; }
peak() { # #5702: the 9B's peak in an ordinary chat, ten samples a second, at most 100 MiB more than the base
    [ "$(chip)" = sm120 ] || { say "left out: run.sh fetches the kernels of sm120 only"; return 1; }
    tools; fit peak 9 setup plain:9b:base::1 plain:9b:head::1; local b h; b=$(top peak base); h=$(top peak head); say "the 9B's peak: base ${b:-none} MiB, head ${h:-none} MiB"
    [ -n "$b" ] && [ -n "$h" ] || { say "no numbers"; return 1; }; ((h - b <= 100)) || { say "NO: $((h - b)) MiB more"; return 1; }; }
top() { sed -n 's/^Most memory in use: *\([0-9]*\) MiB$/\1/p' "$TO/$1/out/plain-9b-$2--1.txt" 2>/dev/null | tail -1 || true; }
asked() { local rc=0; far "$1" series "$1" "$UNTIL" || rc=$?; home "$1" "home/q4/out-$1"; return $rc; } # a part of series.py; its output comes home also if a limit is broken
full() { asked full; }; series() { asked series; }; draft() { asked draft; }; turns() { asked turns; }; whole() { asked whole; }; beside() { asked beside; } # the second session's
. "$H/libs.sh"
prompt() { far prompt prompt; home prompt --exclude=out home/q4/rewrite-cost; }
summary() { until [ -e "$TO/own-models.done" ]; do sleep 5; done # #5702
    fit summary 53; } # all of phases.txt
graded() { until [ -e "$TO/own-models.done" ]; do sleep 5; done; far stop stop; bash "$E/cl-1592-graded-items/judged.sh" "$M" $S/gemma $S/llama $S/llama "$TO/graded" "${EVAL:?a cozy-eval with #5797}" rtx-5090 2>&1 | tee "$TO/graded.txt"; }

# a rental ends after 15 minutes without a job, and forgets the pause of its own preloading when its Calcifer starts again
( was=""; n=0; while sleep 5; do now=$(pgrep -o -f 'cozy calcifer$' || true); if [ -n "$now" ] && [ "$now" != "$was" ]; then timeout 60 cozy machine evict "$M" -y < /dev/null && was=$now || true; fi
    [ $((n++ % 40)) != 0 ] || timeout 60 cozy machine keepalive "$M" < /dev/null || true; done ) >> "$TO/alive.log" 2>&1 & ALIVE=$!; OWN=; trap 'kill $ALIVE 2>/dev/null || true' EXIT
for p in "$@"; do say "=== $p"; began=$SECONDS
    [ ! -e "$TO/h3.txt" ] || [ -e "$TO/h3.done" ] || say "H3 still comes beside this part"
    case $p in words|summary|graded) [ -n "$OWN" ] || [ -e "$TO/own-models.done" ] || { own > "$TO/own-models.txt" 2>&1 & OWN=$!; };; esac
    set +e; (set -e; "$p"); rc=$?; set -e; if [ $rc = 0 ]; then say "$p is through, $((SECONDS - began)) s"; else say "$p FAILED with $rc, $((SECONDS - began)) s"; [ "$p" != setup ] && [ "$p $rc" != "whole 4" ] || exit 1; fi; done
[ -z "$OWN" ] || wait $OWN || true
