#!/bin/bash
# keys.sh <cozy> <new|old>: a project's times over another key, and a maximum that passes while the key changes.
set -u; C=$1 W=$2; export HOME=$(mktemp -d) NO_COLOR=1; mkdir -p "$HOME/run" "$HOME/.cozy"; chmod 700 "$HOME/run" "$HOME/.cozy"; export XDG_RUNTIME_DIR=$HOME/run; cd "$HOME"; umask 077; D=$HOME/Diary n=0; echo "pass 0" > p0
$C new "$D" --passphrase-file p0 --recovery-out r0 --no-open --json > /dev/null; printf 'note:\n  kind: text\n  text: "kept over the change"\n' > n.yaml; (cd "$D" && $C apply -f "$HOME/n.yaml" > /dev/null)
st() { (cd "$D"; $C vault status --json | jq -c '{state,idle_timeout_s,left_s:(if .expires_at_ms then ((.expires_at_ms/1000-now)|floor) else null end),kept}'); }
opens() { $C lock "$D" > /dev/null 2>&1; $C unlock "$D" "$@" > /dev/null 2>&1 && echo yes || echo no; }
$C lock "$D" > /dev/null; $C unlock "$D" --passphrase-file p0 --idle 0 --max-duration 3600 > /dev/null; echo "KEYS $W opened $(st)"; sleep 5; (cd "$D"; $C vault rotate --passphrase-file "$HOME/p0" --recovery-out "$HOME/rx" --json > /dev/null); echo "KEYS $W another key $(st)"
# Large enough that the change takes some seconds.
if [ "$W" = new ]; then V=$(cd "$D"; $C vault status --json | jq -r .view); head -c 500M /dev/urandom > "$V/large.bin"; H=$(sha256sum < "$V/large.bin")
  for d in 3 5 6 7 7.5; do old=p$n; n=$((n + 1)); echo "pass $n" > p$n; $C lock "$D" > /dev/null; $C unlock "$D" --passphrase-file $old --idle 0 --max-duration 8 > /dev/null; sleep $d; s=$(date +%s.%N)
    o=$(cd "$D"; $C vault rotate --passphrase-file "$HOME/p$n" --recovery-out "$HOME/r$n" --json 2>&1); c=$?; echo "KEYS $W after $d s, the change took $(echo "$(date +%s.%N)-$s" | bc) s, exit $c: $(tr '\n' ' ' <<< "$o" | sed 's/cozy1-[0-9a-f-]*/SECRET/g' | cut -c1-500)"
    echo "KEYS $W   at once $(st), left in its folder: $(ls -A "$D" | grep -cE 'cozy-(vault-stage|project-source)') stage or source, receipts: $(ls -A "$D" "$HOME" | grep -ciE 'conversion|transition')"; ls -A "$D" | tr '\n' ' '; echo
    if [ -s r$n ]; then echo "KEYS $W   opens with: new passphrase $(opens --passphrase-file p$n), old one $(opens --passphrase-file $old), new recovery secret $(opens --recovery-file r$n), the first one $(opens --recovery-file r0)"; else echo "KEYS $W   WRONG: no recovery secret came"; n=$((n - 1)); fi
    $C lock "$D" > /dev/null 2>&1; $C unlock "$D" --passphrase-file p$n > /dev/null; V=$(cd "$D"; $C vault status --json | jq -r .view); echo "KEYS $W   $(st) note: $(cd "$D"; $C get note --json | grep -c 'kept over the change'), large file whole: $([ "$(sha256sum < "$V/large.bin")" = "$H" ] && echo yes || echo NO)"; done
fi
f=$(find "$HOME" -name calcifer.lock.holder 2> /dev/null | head -1); [ -z "$f" ] || kill "$(jq -r .pid "$f")"
