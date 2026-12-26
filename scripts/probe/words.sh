#!/usr/bin/env bash
set -uo pipefail
O=$RUNNER_TEMP/out T=$RUNNER_TEMP; failed=
ok() { printf 'ok    %s\n' "$*" | tee -a "$O/result"; }; bad() { printf 'FAIL  %s\n' "$*" | tee -a "$O/result"; failed=1; }
gh run download "$NEW" -R cozy-creator/cozy-creator -D "$T/bin"; c=$(find "$T/bin" -type f -name 'cozy*' -size +50M | head -1); chmod +x "$c"
mkdir -p ~/.local/bin; cp "$c" ~/.local/bin/cozy; export PATH=$HOME/.local/bin:$PATH; cozy --version | tee -a "$O/result"
sudo NEEDRESTART_MODE=l apt-get install -y -q fuse3 > /dev/null 2>&1
sudo loginctl enable-linger "$USER"; export XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus; sleep 3
cozy open --port 18818 --json > "$O/open.json" 2>&1 || cat "$O/open.json"
timeout 60 cozy --json machine show local > /dev/null; systemctl --user stop cozy-calcifer; u=$(find ~/.cozy -type d -path "*/cozy/engine/update" | head -1); q=$u/queued.json; rm -f "$q"; mkfifo "$q"; systemctl --user start cozy-calcifer; sleep 3
state=$(cozy --json machine ls | jq -r '.machines[]|select(.name=="local").state'); [ "$state" = stopped ] || bad "the engine is stopped before the test, not $state"
(sleep 23; while printf '[]' > "$q"; do echo read >> "$O/reads"; sleep 0.3; done) & feeder=$!
# The same wait with --json at the same time: its stderr stays empty.
timeout 90 cozy --json machine show local > "$O/json.out" 2> "$O/json.err" & j=$!
timeout 90 cozy machine show local > "$O/words.out" 2> "$O/words.err"; e=$?; wait $j; je=$?
{ echo "in a terminal, exit $e:"; cat "$O/words.err"; echo "with --json, exit $je, $(wc -c < "$O/json.err") bytes beside the answer"; } | tee -a "$O/result"
n=$(grep -c "this computer's machine is starting" "$O/words.err"); [ "$n" -ge 3 ] && ! grep -q "no response yet" "$O/words.err" && ok "it says that the machine is starting" || bad "it says that the machine is starting"
[ "$e" = 0 ] && [ "$je" = 0 ] && grep -q ready "$O/words.out" && [ ! -s "$O/json.err" ] && ok "both get the ready machine" || bad "both get the ready machine"
kill $feeder 2> /dev/null; sleep 1
# A Calcifer that answers nothing at all: the line it has today.
rm -f "$q"; systemctl --user kill -s STOP cozy-calcifer; (sleep 13; systemctl --user kill -s CONT cozy-calcifer) &
timeout 60 cozy machine show local > "$O/still.out" 2> "$O/still.err"; e=$?
{ echo "Calcifer stopped for 13 s, exit $e:"; cat "$O/still.err"; } | tee -a "$O/result"
[ "$e" = 0 ] && grep -qE "Calcifer .*stopped" "$O/still.err" && ok "a Calcifer that says nothing is still named" || bad "a Calcifer that says nothing is still named"
[ -z "$failed" ]
