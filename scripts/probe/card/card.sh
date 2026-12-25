#!/bin/bash
# card.sh <phase> <minutes>, as root in /opt/fit on the rental (run.sh starts it): plain:<model>:<arm>[:<GPU memory limit>[:<round>]],
# outgrown:<model>[:<arm>:<limit>], near:<model>[:<arm>:<limit>], knows:<model>[:<arm>:<limit>], summaries:<model>[:<arm>:<limit>], and wordings:<model>[:<arm>:<limit>] after summaries.
# An arm is a build with an account of its own: in a home that both share, the base started the head's engine on 2026-12-25.
set -uo pipefail
minutes=$2; IFS=: read -r what model arm limit round <<< "$1"; arm=${arm:-head}; O=/opt/fit/out; name=${1//:/-}; U=fit-$arm; H=/home/$U
fit() { su - $U -c "unset XDG_RUNTIME_DIR; export PATH=/opt/fit/$arm/bin:\$PATH; cd ~/w 2>/dev/null; $1" < /dev/null; }
of() { awk -v model="$model" -v at="$1" '$1 == model {print $at}' models.txt; }
# Its chats come home whole beside its report, and also when it's out of time and has none.
asks() {
    python3 -I chats.py /tmp/cozy-journeys "$O/$name" 2> "$O/$name.chats.txt" & C=$!
    fit "timeout -k 10 ${minutes}m cozy-journeys chat --on local --function $(of 2) --check $1 --artifacts $O/$name"; rc=$?
    kill $C; ! [ -e "$O/$name/chat.json" ] || is "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"].split()[-1])' "$O/$name/chat.json")"
}
logs() { find $H/.cozy /tmp/cozy-journeys -name '*.log*' -size +0 2>/dev/null | while read -r at; do echo "--- $at"; tail -c 30000 "$at"; done > "$O/$name.logs.txt"; }
stops() { kill $G; echo "$1"; [ ! -e "$O/$name/chat.json" ] || mv "$O/$name/chat.json" "$O/$name/not-counted.json"; logs; exit "$2"; }
# Only this arm's engine counts, by the program that runs and the commit that a run's record and the report name.
want=$(/opt/fit/$arm/bin/cozy --version | sed 's/.*+g//')
is() { case "$1" in "$want"*) echo "The engine is $1, the $arm's";; *) stops "WRONG ENGINE: $1 instead of the $arm's $want" 4;; esac; }
# Every phase begins alike: nothing of the one before runs, and the card is empty.
for user in $(cut -d: -f1 /etc/passwd | grep '^fit'); do pkill -9 -u $user; done; rm -rf /tmp/cozy-journeys
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$O/$name.gpu.csv" & G=$!
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
for _ in $(seq 20); do [ "$(used)" -ge 1500 ] || break; sleep 1; done
[ "$(used)" -lt 1500 ] || { nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv; stops "The card isn't empty: $(used) MiB" 4; }
echo "In use before: $(used) MiB"; touch begun
sed -i -e '/^gpu_memory_limit/d' -e "s/^\[machine\]$/&${limit:+\ngpu_memory_limit = \"$limit\"}/" $H/.cozy/config.toml
install -d -o $U -g $U "$O/$name"
# Without it nothing runs: 3 says so. Its first answer installs the model and says which engine wrote it.
opens() {
    links; fit "cd; [ -d w ] || timeout 120 cozy new ~/w --unencrypted --no-open; cd ~/w && timeout 120 cozy open --json" || stops "Calcifer doesn't start" 3
    [ ! -x prepare ] || fit /opt/fit/prepare
    echo '{"messages": [{"role": "user", "text": "Say hello in one word."}], "thinking": false, "max_tokens": 16}' > "$O/hello.json"
    fit "time timeout ${minutes}m cozy run $(of 2) --on local --input $O/hello.json" 2>&1 | tee "$O/$name.hello.txt"
    local run; run=$(grep -m1 -oE '^run [A-Z0-9]+-[0-9]+' "$O/$name.hello.txt" | cut -d' ' -f2)
    local pid exe commit; for pid in $(pgrep -u $U); do
        exe=$(readlink /proc/$pid/exe); case $exe in */cozy) echo "$exe: $(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-60)"; [ "$exe" = "/opt/fit/$arm/bin/cozy" ] || stops "WRONG ENGINE: $exe" 4;; esac; done
    commit=$(fit "cozy run show $run --json --full" | python3 -I -c 'import json,sys; print(((json.load(sys.stdin).get("measurements") or {}).get("software") or {}).get("engine_commit") or "")')
    [ -z "$commit" ] || is "$commit"
}
# The rental's own models, linked, so that what it has isn't downloaded again. They have to be complete.
links() {
    local S=/var/lib/tensorfs T=$H/.cache/tensorfs
    [ -d $S/refs ] && [ ! -e $T ] || return 0
    install -d -o $U -g $U $H/.cache $T; cp -al $S/blobs $T/; cp -a $S/refs $S/uses $S/format $T/
    find $T -type d -exec chown $U:$U {} +; find $T -type f -not -path "$T/blobs/*" -exec chown $U:$U {} +
}
date -u +"%T $1"; opens; date -u +"%T it's installed"
case $what in
outgrown)
    asks 13;;
plain) # A chat that isn't summed up, on both builds: the same program asks.
    asks 1,2,3,5;;
near) # How usable a conversation is that takes most of the room, and how it comes back after another model's answer.
    fit "timeout -k 10 ${minutes}m python3 -I /opt/fit/near.py ~ ~/w $(of 2) $(awk -v model="$model" '$1 != model {print $2; exit}' models.txt) $O/$name 0.9 0.45"; rc=$?;;
knows) # What the model says when it's asked for something its summary left out.
    fit "python3 -I /opt/fit/knows.py ~ ~/w $(of 2) $O/$name $((minutes * 60 - 30))"; rc=$?;;
summaries) # One long chat that is summed up when asked, and what the model still knows.
    fit "timeout -k 10 ${minutes}m python3 -I /opt/fit/summaries.py ~ ~/w $(of 2) $O/$name"; rc=$?;;
wordings) # The request for a summary against a narrower one, on that chat and what comes after it in long-chat.json.
    times=10; [ "$model" = 9b ] || times=3
    fit "python3 -I /opt/fit/tries.py ~ ~/w $(of 2) $O/${name/wordings/summaries}/talk.json $O/$name $times $((minutes * 60 - 30)) default narrow"; rc=$?;;
esac
kill $G; date -u +"%T ended"
echo "Most memory in use: $(cut -d, -f2 "$O/$name.gpu.csv" | sort -n | tail -1) MiB"
find $H/.cozy -name '*.log*' -newer begun -size +0 -print0 | xargs -0 -r grep -hE 'a conversation can get this long|how long a conversation fits|out of memory|OutOfMemory|panicked|experts on the card|fewer experts' | sort -u | tail -40 | tee "$O/$name.log.txt"
[ "$rc" = 0 ] || logs
exit $rc
