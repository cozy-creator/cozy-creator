#!/usr/bin/env bash
set -uo pipefail
O=$RUNNER_TEMP/out T=$RUNNER_TEMP; failed=
ok() { printf 'ok    %s\n' "$*" | tee -a "$O/result"; }; bad() { printf 'FAIL  %s\n' "$*" | tee -a "$O/result"; failed=1; }
[ "$JOB" = upold ] && run=$OLD || run=$NEW
gh run download "$run" -R cozy-creator/cozy-creator -D "$T/bin"; c=$(find "$T/bin" -type f -name 'cozy*' -size +50M | head -1); chmod +x "$c"
mkdir -p ~/.local/bin ~/.cozy; printf 'dev = true\n[calcifer]\ndiagnostics = true\n' > ~/.cozy/config.toml; cp "$c" ~/.local/bin/cozy; export PATH=$HOME/.local/bin:$PATH; cozy --version | tee -a "$O/result"
sudo NEEDRESTART_MODE=l apt-get install -y -q fuse3 > /dev/null 2>&1
sudo loginctl enable-linger "$USER"; export XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus; sleep 3
cozy open --port 18818 --json > "$O/open.json" 2>&1 || cat "$O/open.json"
timeout 60 cozy --json machine show local | jq -c '{state,v:.status.version}' | tee -a "$O/result"
curl -sfL https://github.com/cozy-creator/cozy-creator/releases/download/rc-0.30.0/SHA256SUMS > "$O/sums"
v=$(awk '$2 ~ /^cozy-.*linux-x86_64$/ {print $2; exit}' "$O/sums" | sed 's/^cozy-//; s/-linux-x86_64$//'); echo "to: $v" | tee -a "$O/result"
[ "$JOB" = uplater ] && { gh run download "$OLD" -R cozy-creator/cozy-creator -D "$T/other"; b=$(find "$T/other" -type f -name 'cozy*' -size +50M | head -1); chmod +x "$b"; w=$("$b" --version | sed 's/^cozy //'); echo "the second one: $w" | tee -a "$O/result"; }
gate() { sudo iptables "$1" INPUT -p tcp --sport 443 -j DROP; }; slow() { sudo iptables "$1" INPUT -p tcp --sport 443 -m hashlimit --hashlimit-above 7mb/s --hashlimit-burst 14mb --hashlimit-name slow -j DROP; }
if [ "$JOB" = uplater ]; then slow -I || bad "slow the connection"; else gate -I || bad "hold the connection"; fi
at() { echo $(( $(date +%s) - t0 )); }; t0=$(date +%s)
if [ "$JOB" = uplater ]; then
  # The first one is given up during its fetch; then another build is asked for, which is here already.
  t0=$(date +%s)
  timeout 4 cozy machine update local --engine "$v" > "$O/first.txt" 2>&1; e=$?; echo "$(at)s: the first one was given up, exit $e" | tee -a "$O/result"; [ "$e" = 124 ] || bad "it was given up in the middle"
  timeout 100 cozy machine update local --engine "$b" > "$O/second.txt" 2>&1 & s=$!; pid() { systemctl --user show cozy-calcifer -p MainPID --value; }; p=$(pid); sleep 5
  echo "$(at)s: the first one still fetches; Calcifer is $(pid), before it was $p" | tee -a "$O/result"; [ "$(pid)" = "$p" ] || bad "Calcifer doesn't restart while an update of its own work is going"; wait $s; echo "$(at)s: the second one, exit $?: $(tail -1 "$O/second.txt")" | tee -a "$O/result"
  p=$(pid); for _ in $(seq 60); do sleep 1; q=$(pid); [ "$q" = "$p" ] || { echo "$(at)s: Calcifer $p -> $q" | tee -a "$O/result"; p=$q; }; done; now=$(timeout 60 cozy --json machine show local | jq -r .status.version); echo "$(at)s: local runs $now" | tee -a "$O/result"; [ "$now" = "$w" ] && ok "the last command is what counts" || bad "the last command is what counts"
  find ~/.cozy ~/.cache/cozy -name "*.log*" -size +0 | tee -a "$O/result"; mkdir -p "$O/logs"; find ~/.cozy ~/.cache/cozy -name "*.log*" -size -20M -exec cp --backup=numbered {} "$O/logs/" \;; journalctl --user --no-pager -u cozy-calcifer > "$O/service.log" 2>&1; cat "$O"/logs/diagnostics.log* > "$O/journal.log"; grep "after its caller left" "$O/journal.log" | cut -c1-300 | tee -a "$O/result"; grep -q "update_superseded" "$O/journal.log" && ok "the first one was refused" || bad "the first one was refused"; echo "Calcifer is now $(pid)" | tee -a "$O/result"; [ -z "$failed" ]; exit
fi
timeout 4 cozy machine update local --engine "$v" > "$O/first.txt" 2>&1; e=$?; gate -D; echo "$(at)s: the caller left, exit $e; it was told: $(tail -1 "$O/first.txt")" | tee -a "$O/result"
[ "$e" = 124 ] || bad "the caller left in the middle"
now=; for _ in $(seq 60); do sleep 3; now=$(timeout 20 cozy --json machine show local 2> /dev/null | jq -r '.status.version // empty'); [ "$now" = "$v" ] && break; done
echo "$(at)s: local runs ${now:-nothing}" | tee -a "$O/result"
[ "$now" = "$v" ] && ok "the update goes on without its caller" || bad "the update goes on without its caller"
~/.local/bin/cozy --version | sed 's/^/installed: /' | tee -a "$O/result"
journalctl --user --no-pager > "$O/journal.log" 2>&1; cp -r ~/.cozy/logs "$O/logs" 2> /dev/null; [ -z "$failed" ]
