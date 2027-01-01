#!/bin/bash
# there.sh <seconds at most>: on the rental, as root. Lines that count begin with PARITY, INT8, TOY, CARD, GRAPHS or NEWS. WALK=1: on a runner without a card.
set -uo pipefail; D=$(dirname "$(readlink -f "$0")"); O=/home/guest/out; mkdir -p $O; cd "$D"; END=$(($(date +%s) + $1)); left() { echo $((END - $(date +%s))); }; say() { echo "$(date -u +%T) $*"; }
say "$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>&1 | head -1), $1 s"
( for i in 1 2 3; do command -v curl > /dev/null && command -v git > /dev/null && ldconfig -p | grep -q libgomp.so.1 && break; apt-get update -qq; apt-get -o DPkg::Lock::Timeout=60 install -y -qq curl git ca-certificates libgomp1; done > /dev/null 2>&1
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh > /dev/null 2>&1
  uv venv -q --python 3.12 v && uv pip install -q --python v/bin/python torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu && uv pip install -q --python v/bin/python numpy safetensors pydantic pydantic-settings einops tqdm diffusers transformers scipy pillow unfoldNd ftfy regex
  git clone -q https://github.com/SandAI-org/MAGI-2-preview up && git -C up checkout -q f68a0f9; export MAGI2_PREVIEW_UPSTREAM=$D/up; mkdir -p t/weights; cd toy
  ../v/bin/python toy.py ../t --shape 4 16 28 && mv ../t/model.safetensors ../t/weights/ && ../v/bin/python truth.py ../t && ../v/bin/python ours.py ../t/weights/model.safetensors ../t/config.json ../t/ours.safetensors; echo "after $SECONDS s" ) > venv.log 2>&1 & VENV=$!
# Each program has a folder of its own with copies of all kernels, so that nobody's update changes them: this branch's in new/, those it starts from in old/. Everything else in them is the machine's.
L=$(dirname "$(find / -xdev -name 'libstrassen_kernels_sm120.so' -not -path "$D/*" 2> /dev/null | head -1)"); say "the machine's kernels: $L"
for w in new old; do for f in "$L"/*; do [ -e "$w/$(basename "$f")" ] || cp -rL "$f" $w/; done; chmod +x $w/*; done; sha256sum {new,old}/libstrassen_kernels_sm120.so | tee $O/kernels.txt
loads() { LD_DEBUG=libs "$@" 2>&1 | grep -oE '(calling init|trying file=).*libstrassen_kernels[^ ]*' | grep 'calling init' | sort -u | head -2; }; say "new loads: $(loads timeout 60 new/int8_attention probe | tr '\n' ' ')"; say "old loads: $(loads timeout 60 old/int8_attention probe | tr '\n' ' ')"
for i in 1 2; do for w in old new; do say "$w, round $i"; timeout 120 $w/int8_attention 2> $O/int8-$w-$i.err | tee $O/int8-$w-$i.txt || say "NEWS $w int8_attention ended with $?"; done; done
run() { local n=$1 t=$2; shift 2; timeout $t "$@" > $O/$n.txt 2> $O/$n.err; x=$?; grep -E 'PARITY|TOY|CARD|GRAPHS|KERNEL' $O/$n.txt | cut -c1-900; [ $x = 0 ] || { say "NEWS $n ended with $x"; tail -6 $O/$n.err | cut -c1-500; }; }
run attention 150 new/attention_card parity
wait $VENV; tail -3 venv.log | cut -c1-400; cp venv.log $O/
CARD=1 run toy 300 new/toy t
run moe 400 new/moe_card parity
for f in int8-old-2.txt int8-new-2.txt attention.txt toy.txt moe.txt; do [ -s "$O/$f" ] || say "NEWS missing: $f"; done
say "ALL THROUGH"
