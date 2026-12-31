#!/bin/bash
# there.sh <seconds at most>: on the rental, as root. WALK=1: on a runner without a card. Lines with NEWS count.
set -uo pipefail; D=$(dirname "$(readlink -f "$0")"); cd "$D"; END=$(($(date +%s) + $1)); left() { echo $((END - $(date +%s))); }; say() { echo "$(date -u +%T) $*"; }; news() { say "NEWS $*"; }; W=${WALK:-0}; mkdir -p out
say "$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>&1 | head -1), $1 s, $(nproc) threads"
for i in 1 2 3; do command -v curl > /dev/null && command -v git > /dev/null && command -v aria2c > /dev/null && command -v gcc > /dev/null && command -v ffmpeg > /dev/null && break; { apt-get update -qq; apt-get -o DPkg::Lock::Timeout=60 install -y -qq curl git ca-certificates gcc libc6-dev aria2 ffmpeg libgl1 libglib2.0-0; } > apt.log 2>&1; done
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh > /dev/null 2>&1
( git clone -q --depth 1 -b v0.50.0 https://github.com/Comfy-Org/ComfyUI comfy; git clone -q https://github.com/mamad8c/ComfyUI-MAGI2-Mamad comfy/custom_nodes/ComfyUI-MAGI2-Mamad; git -C comfy/custom_nodes/ComfyUI-MAGI2-Mamad checkout -q 3d935c918392c71fdb098dbc1f1b3e1431da1ab6 ) || news "ComfyUI or the nodes couldn't be fetched"
say "ComfyUI $(git -C comfy describe --tags), nodes $(git -C comfy/custom_nodes/ComfyUI-MAGI2-Mamad rev-parse --short HEAD)"
cp marks.py comfy/custom_nodes/ComfyUI-MAGI2-Mamad/cozy_marks.py; printf '\nif __package__:\n    from . import cozy_marks\n' >> comfy/custom_nodes/ComfyUI-MAGI2-Mamad/__init__.py
T=https://download.pytorch.org/whl/$([ $W = 1 ] && echo cpu || echo cu130)
( uv venv -q --python 3.12 v && uv pip install -q --python v/bin/python torch==2.13.0 torchvision torchaudio --index-url $T && uv pip install -q --python v/bin/python -r comfy/requirements.txt && { [ ! -s comfy/custom_nodes/ComfyUI-MAGI2-Mamad/requirements.txt ] || uv pip install -q --python v/bin/python -r comfy/custom_nodes/ComfyUI-MAGI2-Mamad/requirements.txt; } ) > venv.log 2>&1 || news "packages: $(tail -3 venv.log | tr '\n' ' ' | cut -c1-400)"
v/bin/python -c 'import torch, comfy_kitchen; print("torch", torch.__version__, torch.cuda.is_available(), "kitchen", comfy_kitchen.__version__ if hasattr(comfy_kitchen, "__version__") else "")' 2>&1 | tail -1; say "installed"
get() { local i; for i in 1 2 3; do aria2c -q -x16 -s16 -k16M -j4 --file-allocation=none --auto-file-renaming=false --continue=true -i "$1.list" >> "$1.aria.log" 2>&1 && { say "there: $1, $SECONDS s"; return 0; }; done; news "$1 isn't there: $(tail -3 "$1.aria.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
if [ $W = 1 ]; then v/bin/python files.py small walk; v/bin/python files.py large walk; v/bin/python files.py small | grep -c checksum; ffmpeg -v error -y -i films/lighthouse.mp4 -t 1 -vf scale=256:144 films/small.mp4; export COMFY_ARGS=--cpu
  printf '\n    nodes.MAGI2HomeLoadModel.VALIDATE_INPUTS = classmethod(lambda cls: True)\n' >> comfy/custom_nodes/ComfyUI-MAGI2-Mamad/__init__.py
  v/bin/python drive.py walk; for f in out/*.log; do echo "== $f"; tail -60 "$f" | cut -c1-300; done; v/bin/python plans.py; v/bin/python tryout.py; ls -la out; say "ALL THROUGH"; exit; fi
v/bin/python files.py small > small.list; v/bin/python files.py large > large.list; get small || exit 1; get large & LARGE=$!
[ $(left) -gt 3000 ] && v/bin/python drive.py old
wait $LARGE || { news "no large file, no films"; exit 1; }
B=comfy/models/diffusion_models/magi2_1-2-4bit.safetensors; t=$(date +%s%N); for i in 0 1 2 3 4 5 6 7; do dd if=$B of=/dev/null bs=16M count=250 skip=$((i * 2200)) iflag=direct 2> /dev/null & done; for j in $(jobs -p | tail -8); do wait $j; done; news "the disk reads $(awk -v n=$(($(date +%s%N) - t)) 'BEGIN { printf "%.1f", 8 * 250 * 16777216 / n }') GB/s, eight at once"
v/bin/python drive.py probe
for r in greenhouse-dense greenhouse-sparse trumpet-dense trumpet-sparse; do n=$([ "${r#*-}" = dense ] && echo 2700 || echo 2200); [ $(left) -gt $n ] || { news "no time for $r: $(left) s left"; continue; }; v/bin/python drive.py $r; done
cp comfy/user/magi2_home/runs.jsonl out/ 2> /dev/null; cp venv.log *.aria.log out/ 2> /dev/null; for f in old.json probe.jsonl probe.json marks.jsonl runs.jsonl {greenhouse,trumpet}-{dense,sparse}{,-refined}.mp4 {greenhouse,trumpet}-{dense,sparse}.report.txt; do [ -s "out/$f" ] || news "missing: $f"; done
say "ALL THROUGH"
