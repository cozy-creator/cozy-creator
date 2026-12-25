#!/bin/bash
# try.sh <cozy>: on-card.sh, pair.py and ram.py without a card, as root on a throwaway machine. First with a real Cozy, whose runs have to end without a card: does each script say so, and does nothing of Cozy's stay? Then with a stand-in that answers as Cozy does.
set -uo pipefail; : > /etc/environment # the runner sets its own folders for every user there
H=$(cd "$(dirname "$0")" && pwd); S=/srv/small; mkdir -p $S/refs $S/qwen4; cp "$H"/{on-card.sh,pair.py,ram.py} "$H"/../next-card-20261225/{running.py,tight.webp} $S/; cp "$H"/../cr-593*/*.py $S/qwen4/; cp "$H"/../cr-587*/refs.py $S/refs/; cp $S/tight.webp $S/refs/
for b in before after rc colors base head refs-base refs-head refs-fix; do mkdir -p $S/$b/bin; install -m755 "$1" $S/$b/bin/cozy; done
cat > /usr/bin/nvidia-smi <<'X'
#!/bin/bash
case "$*" in *memory.total*) echo 24467;; *name*) echo "none, 24467 MiB, 0";; *) echo 12;; esac
X
chmod 755 /usr/bin/nvidia-smi; chmod -R a+rX $S; ffmpeg -v error -y -loop 1 -i $S/tight.webp -t 2 -r 24 -vf "scale=640:-2,crop=640:360" -c:v libx264 -pix_fmt yuv420p $S/clip.mp4; chmod a+r $S/clip.mp4
python3 -I $S/ram.py $S/ram.jsonl & RAM=$!
o() { echo "::group::$*"; bash $S/on-card.sh "$@"; echo "ended with $?"; echo ::endgroup::; }
o users; o fetch pairs before zhengpeng7/birefnet; o refs one; o line16; o pr5867
echo "of Cozy's still there: $(pgrep -a -u pairs,refs || echo nothing)"
cat > /tmp/cozy <<'X'
#!/usr/bin/python3 -I
import json, os, shutil, sys, time
a = sys.argv[1:]; me = os.path.dirname(os.path.dirname(os.path.realpath(sys.argv[0]))).split("/")[-1]
if a[:1] == ["--version"]: print("cozy 0-" + me); sys.exit()
if a[0] == "new": os.makedirs(next(x for x in a[1:] if not x.startswith("-"))); sys.exit()
if a[:2] == ["run", "show"]: print(json.dumps({"id": a[2], "status": "completed", "execution_ms": 1000 if me in ("before", "rc") else 1010 if me == "colors" else 1100, "measurements": {"memory": {"peak_allocated_bytes": 5 << 30}}})); sys.exit()
if a[:2] == ["run", "watch"]: print("{}"); sys.exit()
o = a[a.index("-o") + 1]; os.makedirs(o); f = next(x for x in a if x.startswith(("image=", "video="))).split("=")[1]
print(json.dumps({"run": "run-" + "0" * 24})); print(json.dumps({"progress": {"stage": "decode", "completed": 1}}), flush=True); time.sleep(.3)
shutil.copy(f, o + "/out" + os.path.splitext(f)[1])
X
for b in before after rc colors; do install -m755 /tmp/cozy $S/$b/bin/cozy; done; rm -rf /home/pairs/out; o pr5867; o cr607; o stop; tail -2 $S/ram.jsonl; kill $RAM
sleep 300 & Z=$!; echo nobody > $S/g.jsonl.guard; rm -f $S/g.jsonl.guard; kill $Z
