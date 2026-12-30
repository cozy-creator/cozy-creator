#!/bin/bash
# forward.sh <earlier> <new> plain|sealed [boxes]: the one way that counts: a project made by <earlier>, opened by <new>, edited there, and opened once more. Every box with all its words, every take and
# film with its file, and no error. The last line is ALL OK or SOMETHING IS WRONG. Beside it: boxes.json (a box of each kind, from cozy-creator's old_boxes) and forward.py.
set -uo pipefail; D=$(cd "$(dirname "$0")" && pwd); old=$1 new=$2 kind=$3 N=${4:-120}; W=/tmp/forward-$kind; rm -rf $W; mkdir -p $W/pics; export HOME=$W/home; mkdir -p "$HOME/.cozy/bin"; P=$HOME/film; cozy=$HOME/.cozy/bin/cozy; hold=$HOME/.cozy/run/calcifer.lock.holder; bad=0
by() { jq -r '.version | sub(".*[+]"; "")' "$hold" 2> /dev/null; }; say() { echo "$(date +%T) [$(by)] $*"; }; wrong() { say "WRONG   $*"; bad=1; }
put() { cp "$1" $W/next; mv $W/next "$cozy"; [ ! -f "$hold" ] || $cozy restart >> $W/out 2>&1 || wrong "it doesn't restart: $(tail -3 $W/out)"; }
in_p() { (cd "$P" && $cozy "$@" 2>> $W/err); }; ask() { printf 'header = "Authorization: Bearer %s"\n' "$(jq -r .token "$hold")" > $W/auth; curl -sS -K $W/auth -X "$1" -H 'Content-Type: application/json' ${3:+-d "$3"} "http://$(jq -r .address "$hold")/v1/projects/$ID/$2"; }
view() { if [ $kind = plain ]; then echo "$P"; else mount | grep -o "$HOME/.cozy/run/cozy-vault-views/[^ ]*/view" | tail -1; fi; }
snap() { in_p get --all --takes --full --json > $W/$1.json || wrong "the project can't be read: $(tail -3 $W/err)"; (cd "$(view)/files" && sha256sum -- * 2> /dev/null | sort) > $W/$1.files; ask GET deleted | jq -cS '[.items[].name] | sort' > $W/$1.deleted; }
does() { "$@" > $W/last 2>&1 || wrong "$(printf '%.60s' "${*:2}"): $(cat $W/last $W/err 2> /dev/null | tail -c 400 | tr '\n' ' ')"; }
printf 'dev = true\n' > "$HOME/.cozy/config.toml"; printf 'a long enough passphrase' > $W/pass; put "$old"; if [ $kind = plain ]; then how=--unencrypted; else how="--passphrase-file $W/pass --recovery-out $W/recovery"; fi
$cozy new "$P" $how --no-open -y > $W/new 2>&1 || { wrong "no project: $(tail -3 $W/new)"; echo "SOMETHING IS WRONG"; exit 1; }; ID=$(in_p status --json --full | jq -r .project.id)
python3 -I $D/forward.py make $W "$N" $D/boxes.json; for f in $W/make-*.json; do does in_p apply -f $f; done
for i in $(seq 40); do ask PATCH "assets/pic_$((i % N))" "{\"fields\": {\"description\": \"edit $i: a light in the window, „spät\" abends\"}}" > $W/last 2>&1; done; does in_p delete pic_3 -y; snap old; say "made: $(jq '.nodes | length' $W/old.json) boxes, $(jq '[.nodes[].takes[]?] | length' $W/old.json) takes, $(wc -l < $W/old.files) files, deleted: $(cat $W/old.deleted)"
put "$new"; snap first; python3 -I $D/forward.py same $W old first || bad=1
# The first edits, which take the project over for good.
does in_p apply -f $W/edit.json; ask PATCH assets/pic_1 '{"fields": {"description": "changed in the new one"}}' > /dev/null; ask PATCH assets/words '{"fields": {"text": "changed in the new one, für immer"}}' > $W/last; jq -e .error $W/last > /dev/null 2>&1 && wrong "a save: $(cut -c1-300 $W/last)"; does in_p delete pic_4 -y; snap edited; python3 -I $D/forward.py edited $W first edited || bad=1
if [ $kind = sealed ]; then does in_p lock -y; does in_p unlock --passphrase-file $W/pass -y; fi; does $cozy restart; [ $kind = plain ] || in_p unlock --passphrase-file $W/pass -y > /dev/null 2>&1; snap again; python3 -I $D/forward.py exactly $W edited again || bad=1
w=$(jq -c '.differences' <<< "$(ask GET integrity)"); [ "$w" = "[]" ] && say "ok      integrity: $w" || wrong "integrity: ${w:0:400}"
e=$(grep -rhaE "panicked|ERROR" "$HOME/.cozy" --include='*.log*' 2> /dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220 | sort -u | head -4); [ -z "$e" ] && say "ok      nothing broke in the logs" || wrong "the logs: $e"
kill "$(jq -r .pid "$hold")"; [ $bad = 0 ] && echo "ALL OK" || echo "SOMETHING IS WRONG"
