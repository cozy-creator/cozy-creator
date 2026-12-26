#!/usr/bin/env bash
set -uo pipefail
O=$RUNNER_TEMP/out T=$RUNNER_TEMP; failed=
ok() { printf 'ok    %s\n' "$*" | tee -a "$O/result"; }; bad() { printf 'FAIL  %s\n' "$*" | tee -a "$O/result"; failed=1; }
[ "$JOB" = new ] && run=$NEW || run=$OLD
gh run download "$run" -R cozy-creator/cozy-creator -D "$T/bin"; c=$(find "$T/bin" -type f -name 'cozy*' -size +50M | head -1); chmod +x "$c"
mkdir -p ~/.local/bin; cp "$c" ~/.local/bin/cozy; export PATH=$HOME/.local/bin:$PATH; cozy --version | tee -a "$O/result"
sudo NEEDRESTART_MODE=l apt-get install -y -q fuse3 > /dev/null 2>&1
sudo loginctl enable-linger "$USER"; export XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus; sleep 3
cozy open --port 18818 --json > "$O/open.json" 2>&1 || cat "$O/open.json"
pid=$(pgrep -f 'cozy.*(calcifer|serve)' | head -1); ps -o pid,args -p "$pid"
# `cozy open` has started the engine already; after a restart of Calcifer it's stopped until someone asks.
timeout 60 cozy --json machine show local > /dev/null; systemctl --user stop cozy-calcifer; u=$(find ~/.cozy -type d -path "*/cozy/engine/update" | head -1); q=$u/queued.json; echo "the engine's folder: $u"; rm -f "$q"; mkfifo "$q"; systemctl --user start cozy-calcifer; sleep 3
state=$(cozy --json machine ls | jq -r '.machines[]|select(.name=="local").state'); echo "before: $state" | tee -a "$O/result"; [ "$state" = stopped ] || bad "the engine is stopped before the test"
# A start reads this file once, after it opened its store. It's a pipe that gives nothing for 20 s, then an empty list to each start.
(sleep 20; while printf '[]' > "$q"; do echo read >> "$O/reads"; sleep 0.3; done) & feeder=$!
t0=$(date +%s); at() { echo $(( $(date +%s) - t0 )); }
timeout 5 cozy --json machine show local > "$O/first.json" 2>&1; e=$?; echo "$(at)s: the first caller left, exit $e" | tee -a "$O/result"
cozy machine ls > "$O/ls.txt" 2>&1; cat "$O/ls.txt"; cozy --json machine ls | jq -c '.machines[]|select(.name=="local")|{state,boot}' | tee -a "$O/result"
timeout 90 cozy --json machine show local > "$O/second.json" 2>&1; e=$?; say=$(jq -c '{state,kind,code,message}|with_entries(select(.value))' "$O/second.json" 2> /dev/null || head -c 600 "$O/second.json")
echo "$(at)s: the second caller, exit $e: $say" | tee -a "$O/result"
[ "$(grep -c read "$O/reads")" -ge 1 ] || bad "the start was slowed"
[ "$e" = 0 ] && [ "$(jq -r .state "$O/second.json")" = ready ] && ok "the second caller gets the ready machine" || bad "the second caller gets the ready machine"
sleep 30; timeout 90 cozy --json machine show local > "$O/third.json" 2>&1; e=$?; say=$(jq -c '{state,kind,code,message}|with_entries(select(.value))' "$O/third.json" 2> /dev/null || head -c 600 "$O/third.json")
echo "$(at)s: a third one later, exit $e: $say" | tee -a "$O/result"
[ "$e" = 0 ] && [ "$(jq -r .state "$O/third.json")" = ready ] && ok "and so does a later one" || bad "and so does a later one"
grep -c read "$O/reads" | sed 's/^/starts of the engine: /' | tee -a "$O/result"
cozy doctor 2>&1 | grep -E '^machine|did not start' | tee -a "$O/result"; journalctl --user -u cozy-calcifer --no-pager > "$O/calcifer.log" 2>&1
kill $feeder 2> /dev/null; [ -z "$failed" ]
