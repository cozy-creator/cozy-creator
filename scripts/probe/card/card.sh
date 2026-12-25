#!/bin/bash
# card.sh <phase> <minutes>, as root in /opt/fit on the rental (run.sh starts it): models, outgrown:<model>[:<arm>:<GPU memory limit>],
# plain:<model>:<arm>, summaries:<model>[:<arm>], which needs no phase before it but setup,
# wordings:<model>[:<arm>], after summaries.
set -uo pipefail
minutes=$2; IFS=: read -r what model arm limit <<< "$1"; arm=${arm:-head}; O=/home/fit/out; name=${1//:/-}
fit() { su - fit -c "unset XDG_RUNTIME_DIR; export PATH=/opt/fit/$arm/bin:\$PATH; cd ~/w 2>/dev/null; $1" < /dev/null; }
of() { awk -v model="$model" -v at="$1" '$1 == model {print $at}' models.txt; }
# Its chats come home whole beside its report, and also when it's out of time and has none.
asks() {
    install -d -o fit -g fit "$O/$name"; python3 -I chats.py /tmp/cozy-journeys "$O/$name" 2> "$O/$name.chats.txt" & C=$!
    fit "timeout -k 10 ${minutes}m /opt/fit/head/bin/cozy-journeys chat --on local --function $(of 2) --check $1 --artifacts ~/out/$name"; rc=$?
    kill $C
}
logs() { find /home/fit/.cozy /tmp/cozy-journeys -name '*.log*' -size +0 2>/dev/null | while read -r at; do echo "--- $at"; tail -c 30000 "$at"; done > "$O/$name.logs.txt"; }
# Nothing of the arm before stays: one Calcifer, one machine, one build, and as much of the GPU's memory as it says.
[ "$(cat arm 2>/dev/null)" = "$arm $limit" ] || {
    pkill -u fit; sleep 2; pkill -9 -u fit; echo "$arm $limit" > arm
    sed -i -e '/^gpu_memory_limit/d' -e "s/^\[machine\]$/&${limit:+\ngpu_memory_limit = \"$limit\"}/" /home/fit/.cozy/config.toml
}
pkill -u fit -x cozy-journeys; rm -rf /tmp/cozy-journeys
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$O/$name.gpu.csv" & G=$!
# Without it nothing runs: 3 says so.
opens() {
    fit "cd; [ -d w ] || timeout 120 cozy new ~/w --unencrypted --no-open; cd ~/w && timeout 120 cozy open --json" || { kill $G; echo "Calcifer doesn't start"; logs; exit 3; }
    [ ! -x prepare ] || fit /opt/fit/prepare
    echo '{"messages": [{"role": "user", "text": "Say hello in one word."}], "thinking": false, "max_tokens": 16}' > "$O/hello.json"
}
# The rental's own models, linked, so that what it has isn't downloaded again. They have to be complete.
links() {
    local S=/var/lib/tensorfs T=/home/fit/.cache/tensorfs
    [ -d $S/refs ] && [ ! -e $T ] || return 0
    install -d -o fit -g fit /home/fit/.cache $T; cp -al $S/blobs $T/; cp -a $S/refs $S/uses $S/format $T/
    find $T -type d -exec chown fit:fit {} +; find $T -type f -not -path "$T/blobs/*" -exec chown fit:fit {} +
}
# Its first answer installs a model.
hello() { fit "time timeout ${minutes}m cozy run $1 --on local --input ~/out/hello.json"; }
date -u +"%T $1"
case $what in
models)
    links; opens; asked=""; while read -r _ function; do hello "$function" & asked="$asked $!"; done < models.txt
    rc=0; for one in $asked; do wait "$one" || rc=$?; done; df -h / | tail -1;;
outgrown)
    asks 13;;
plain) # A chat that isn't summed up, on both builds: the same program asks.
    asks 1,2,3,5;;
summaries) # One long chat that is summed up when asked, and what the model still knows.
    opens; hello "$(of 2)"; date -u +"%T it's installed"; install -d -o fit -g fit "$O/$name"
    fit "timeout -k 10 ${minutes}m python3 -I /opt/fit/summaries.py ~ ~/w $(of 2) ~/out/$name"; rc=$?;;
wordings) # The request for a summary against a narrower one, on that chat and what comes after it in long-chat.json.
    opens; install -d -o fit -g fit "$O/$name"; times=10; [ "$model" = 9b ] || times=3
    fit "python3 -I /opt/fit/tries.py ~ ~/w $(of 2) ~/out/${name/wordings/summaries}/talk.json ~/out/$name $times $((minutes * 60 - 30)) default narrow"; rc=$?;;
esac
kill $G; date -u +"%T ended"
echo "Most memory in use: $(cut -d, -f2 "$O/$name.gpu.csv" | sort -n | tail -1) MiB"
find /home/fit/.cozy -name '*.log*' -newer arm -size +0 -print0 | xargs -0 -r grep -hE 'a conversation can get this long|how long a conversation fits|out of memory|OutOfMemory|panicked' | sort -u | tail -20 | tee "$O/$name.log.txt"
[ "$rc" = 0 ] || logs
exit $rc
