#!/bin/bash
# there.sh <seconds at most>: first half, on a small card, as root. The real Preview: fetch, import, 8 bits, lent for the upload, single steps beside the maker's.
set -uo pipefail; D=$(dirname "$(readlink -f "$0")"); O=$D/out; W=$D/w; mkdir -p $O $W/{transformer,text_encoder,vae,audio_vae}; cd "$D"; END=$(($(date +%s) + $1)); left() { echo $((END - $(date +%s))); }; say() { echo "$(date -u +%T) $*"; }; news() { say "NEWS $*"; }
say "$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>&1 | head -1), $(nproc) cores, $1 s, $(df -BG --output=avail "$D" | tail -1) free"; chmod +x new/*
for i in 1 2 3; do command -v curl > /dev/null && command -v aria2c > /dev/null && command -v ffprobe > /dev/null && ldconfig -p | grep -q libgomp.so.1 && break; apt-get update -qq; apt-get -o DPkg::Lock::Timeout=60 install -y -qq curl ca-certificates libgomp1 ffmpeg aria2; done > apt.log 2>&1
if [ -z "${READY:-}" ]; then
H=https://huggingface.co; M=sand-ai/MAGI-2-preview
( for f in $(curl -s "$H/api/models/$M/tree/main?recursive=true" | grep -oE '"path":"(preview|text_encoder)/[^"]+\.(safetensors|json|txt|jinja)"' | cut -d'"' -f4); do printf '%s/%s/resolve/main/%s\n  out=%s\n' $H $M "$f" "w/${f/#preview/transformer}"; done
  printf '%s/%s/resolve/main/stable-audio-open-1.0/model.safetensors\n  out=w/audio_vae/model.safetensors\n' $H $M; for f in config.json model.safetensors; do printf '%s/sand-ai/MAGI-2-TurboVAED/resolve/main/%s\n  out=w/vae/%s\n' $H $f $f; done ) > all.list; say "$(grep -c out= all.list) files"
for i in 1 2 3; do aria2c -q -x16 -s16 -k16M -j4 --file-allocation=none --auto-file-renaming=false --continue=true -i all.list >> aria.log 2>&1 && break; done; say "fetched: $(du -sBG w | cut -f1) in $SECONDS s"; [ -z "$(find w -name '*.aria2')" ] || news "not whole: $(find w -name '*.aria2' | head -3 | tr '\n' ' ')"
fi
mkdir -p w/tokenizer; for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do [ -e w/text_encoder/$f ] && cp w/text_encoder/$f w/tokenizer/; done; echo '{"_class_name": "Magi2PreviewPipeline", "transformer": ["magi_2", "Transformer"], "text_encoder": ["transformers", "Qwen3_5ForConditionalGeneration"], "tokenizer": ["transformers", "Qwen2TokenizerFast"], "vae": ["magi_2", "TurboVAED"], "audio_vae": ["magi_2", "AudioAutoencoder"]}' > w/model_index.json
export HOME=$D/own NO_COLOR=1; mkdir -p $HOME/.cozy; STORE=$HOME/store; T="new/tfs --store $STORE"
step() { local n=$1 t=$SECONDS; shift; "$@" > $O/$n.txt 2>&1; x=$?; say "$n: ended with $x after $((SECONDS - t)) s: $(tail -2 $O/$n.txt | tr '\n' ' ' | cut -c1-330)"; [ $x = 0 ] || news "$n failed"; return $x; }
free() { df -BG --output=avail "$D" | tail -1 | tr -dc 0-9; }
# waits <why>: keeps the machine until more.sh says how to go on. It may set ON=1; `enough` or the end of the time ends it.
waits() { news "WAITING: $1"; while [ $(left) -gt 90 ] && [ ! -e "$D/enough" ]; do if [ -e "$D/more.sh" ]; then mv "$D/more.sh" "$D/now.sh"; say "more"; ON=; . "$D/now.sh"; [ -z "$ON" ] || { say "goes on"; return 0; }; say "WAITING"; fi; sleep 2; done; return 1; }
# must <free GB> <name> <command...>: until it has worked.
must() { local need=$1; shift; while :; do [ "$(free)" -ge $need ] || { waits "$1 needs $need GB, $(free) are free" || return 1; continue; }; step "$@" && return 0; waits "$1 failed, $(free) GB free" || return 1; done; }
must ${ROOM1:-290} import $T import w --name local/preview || { say "ALL THROUGH"; exit 1; }
find w -type f -name '*.safetensors' -exec truncate -s 0 {} +; say "the fetched files are emptied, $(free) GB free"
must ${ROOM2:-280} int8 $T quantize local/preview --scheme int8.convrot --component transformer --include 'block.heads.*_proj.weight' --name local/preview-int8 || { say "ALL THROUGH"; exit 1; }
must ${ROOM3:-200} text $T quantize local/preview-int8 --scheme ggml.q8_0 --component text_encoder --name local/preview-8 || { say "ALL THROUGH"; exit 1; }
$T inspect local/preview-8 > $O/inspect.txt 2>&1; df -BG --output=avail "$D" | tail -1
L=$(dirname "$(find / -xdev -name 'libstrassen_kernels_sm120.so' -not -path "$D/*" 2> /dev/null | head -1)"); for f in "$L"/*; do [ -e "new/$(basename "$f")" ] || cp -rL "$f" new/; done; sha256sum new/libstrassen_kernels_sm120.so | cut -c1-80
# The rental's own Cozy gets the model by hard links, so that it can upload it itself; nobody signs in here.
lend() { local R=/var/lib/tensorfs S=$STORE n=0 f r; [ -d $R/blobs ] || { news "no store of the rental's at $R"; return 1; }; while IFS= read -r f; do r=${f#"$S"/}; mkdir -p "$R/$(dirname "$r")"; [ -e "$R/$r" ] || { ln "$f" "$R/$r" && n=$((n + 1)); }; done < <(find $S/blobs -type f); mkdir -p $R/refs/local $O/refs; cp $S/refs/local/preview-8* $R/refs/local/; cp $S/refs/local/preview-8* $O/refs/; news "lent: $n files, $(ls $R/refs/local | tr '\n' ' ')"; }
lend
( while sleep 1; do echo "$(date -u +%T), $(nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits), $(awk '/^anon /{print int($2/1e9)}' /sys/fs/cgroup/memory.stat 2> /dev/null)"; done > $O/card.txt ) & N=$!
( while sleep 2; do for p in $(pgrep -f '__gpu_worker|new/real'); do grep -oE '/[^ ]*libstrassen_kernels[^ ]*' /proc/$p/maps 2> /dev/null; done | sort -u >> $O/loaded.txt; done ) & N="$N $!"
ROOM_GIB=$(($(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 - 3)) RUST_LOG=info STEADY=3 timeout 1500 new/real $STORE local/preview-8 films/dancers films/cliff > $O/real.txt 2> $O/real.err; say "real ended with $?"; grep REAL $O/real.txt | cut -c1-500; tail -c 600 $O/real.err
worst=$(grep -E 'REAL .*attention in' $O/real.txt | grep -oE '[0-9.]+ %' | sort -n | tail -1 | tr -dc 0-9.); say "the worst number beside the maker's: ${worst:-none} %"
awk -v w="${worst:-999}" 'BEGIN { exit !(w < 12) }' || waits "the numbers are wrong or missing (${worst:-none} %): look for the first layer that differs"
say "WAITING"; while [ $(left) -gt 90 ] && [ ! -e "$D/enough" ]; do if [ -e "$D/more.sh" ]; then mv "$D/more.sh" "$D/now.sh"; say "more"; . "$D/now.sh"; say "WAITING"; fi; sleep 2; done
kill $N 2> /dev/null; sort $O/loaded.txt | uniq -c; cp -r $HOME/.cozy/machine/logs $O/logs 2> /dev/null; for p in $(pgrep -f "$D/new/cozy|__gpu_worker"); do case "$(readlink /proc/$p/exe)" in "$D"/new/*) kill $p;; esac; done
say "ALL THROUGH"; sleep 60
