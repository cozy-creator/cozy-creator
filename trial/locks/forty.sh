#!/bin/bash
# forty.sh <earlier> <new> [locks]: a large encrypted project of <earlier> (300 boxes with two takes) taken over by <new>, then locked and unlocked again and again with a page and three readers on it. Before each lock some words are written: they have to be
# there after the next unlock, as has all else. The last line is ALL OK or SOMETHING IS WRONG.
set -uo pipefail; old=$1 new=$2 ROUNDS=${3:-40} D=$(cd "$(dirname "$0")" && pwd) W=/tmp/forty; mkdir -p $W/pics; export HOME=$W/home NO_COLOR=1; mkdir -p $HOME/.cozy/bin; unset XDG_RUNTIME_DIR; P=$HOME/film cozy=$HOME/.cozy/bin/cozy hold=$HOME/.cozy/run/calcifer.lock.holder bad=0
now() { date +%s%3N; }; say() { echo "$(date +%T) $*"; }; wrong() { say "WRONG   $*"; bad=1; }; in_p() { (cd $P && $cozy "$@" 2>> $W/err); }
ask() { local f=$W/auth-$BASHPID; printf 'header = "Authorization: Bearer %s"\n' "$(jq -r .token $hold)" > $f; curl -sS -K $f -X "$1" -H 'Content-Type: application/json' ${3:+-d "$3"} "http://$(jq -r .address $hold)/v1/projects/$ID${2:+/$2}"; unlink $f; }
put() { cp "$1" $W/next; mv $W/next $cozy; [ ! -f $hold ] || $cozy restart >> $W/out 2>&1 || wrong "it doesn't restart: $(tail -2 $W/out)"; }
all() { in_p get --all --takes --full --json | jq -S '.nodes | map_values(del(.rev) | walk(if type == "object" and (.file | type) == "string" then .file |= (split("/") | last) else . end)) | del(.words)' > $W/$1; (cd "$(mount | grep -o "$HOME/.cozy/run/cozy-vault-views/[^ ]*/view" | tail -1)/files" && sha256sum -- * | sort) > $W/$1.files; }
same() { if diff -q $W/$1 $W/$2 > /dev/null && diff -q $W/$1.files $W/$2.files > /dev/null; then say "ok      $3: the same, $(jq length $W/$2) boxes, $(jq '[.[].takes[]?] | length' $W/$2) takes, $(wc -l < $W/$2.files) files"; else wrong "$3: $(diff $W/$1 $W/$2 | head -5 | tr '\n' ' ' | cut -c1-300)"; fi; }
python3 - $W/pics 300 <<'PY'
import os,sys,zlib,struct
c=lambda t,b: struct.pack(">I",len(b))+t+b+struct.pack(">I",zlib.crc32(t+b))
for i in range(int(sys.argv[2])):
    for k in range(2): open(f"{sys.argv[1]}/{i}-{k}.png","wb").write(b"\x89PNG\r\n\x1a\n"+c(b"IHDR",struct.pack(">IIBBBBB",256,256,8,2,0,0,0))+c(b"IDAT",zlib.compress(b"".join(b"\0"+os.urandom(768) for _ in range(256))))+c(b"IEND",b""))
PY
printf 'dev = true\n' > $HOME/.cozy/config.toml; printf 'a long enough passphrase' > $W/pass; put "$old"; $cozy new $P --passphrase-file $W/pass --recovery-out $W/recovery --no-open -y > $W/new 2>&1 || wrong "no project: $(tail -2 $W/new)"
for from in $(seq 0 50 299); do for i in $(seq $from $((from + 49))); do printf 'pic_%s:\n  kind: image\n  description: "a street in the rain, number %s"\n  takes:\n    - file: %s\n    - file: %s\n' $i $i $W/pics/$i-0.png $W/pics/$i-1.png; done | in_p apply -f - > /dev/null; done
printf 'words:\n  kind: text\n  text: first\n' | in_p apply -f - > /dev/null; ID=$(in_p status --json --full | jq -r .project.id); all made; say "made by $($cozy --version): $(jq length $W/made) boxes"; put "$new"; in_p get > /dev/null; all taken; same made taken "opened by $($cozy --version)"
echo off > $W/url; (cd $D && node page.cjs $W/url > $W/page.log 2>&1 &); cut -c1-64 $W/made.files > $W/shas
reads() { while [ ! -f $W/stop ]; do ask GET "" > /dev/null 2>&1; for f in $(shuf -n 6 $W/shas); do ask GET "thumbs/$f" > /dev/null 2>&1; done; in_p get --all --json > /dev/null 2>&1; done; }; pids=; for k in 1 2 3; do reads & pids="$pids $!"; done
refused=0; for n in $(seq $ROUNDS); do (cd $P && BROWSER=/usr/bin/true $cozy open --json 2> /dev/null) | jq -r .url > $W/url.n; mv $W/url.n $W/url; ask PATCH assets/words "{\"fields\": {\"text\": \"round $n\"}}" > /dev/null; sleep $((2 + n % 3)); t=$(now); in_p lock -y > $W/lock 2>&1; r=$?; t=$(($(now) - t)); m=$(mount | grep -c "$HOME/.cozy/run/cozy-vault-views/"); [ $r = 0 ] || refused=$((refused + 1))
  u=$(now); until in_p unlock --passphrase-file $W/pass -y > $W/unlock 2>&1; do [ $(($(now) - u)) -lt 20000 ] || { wrong "round $n doesn't unlock"; break; }; sleep .1; done; x=$(in_p get words --json | jq -r .nodes.words.text); [ "$x" = "round $n" ] || wrong "round $n: the words are '$x'"; echo "FORTY $t ms, exit $r, mounted then $m"; [ $r = 0 ] || tail -2 $W/err | cut -c1-300; done
touch $W/stop; wait $pids; echo end > $W/url; all after; same made after "after $ROUNDS locks"; w=$(ask GET integrity | jq -c .differences); [ "$w" = "[]" ] && say "ok      integrity $w" || wrong "integrity ${w:0:300}"; $cozy restart > /dev/null 2>&1; in_p unlock --passphrase-file $W/pass -y > /dev/null 2>&1; all restarted; same made restarted "after a restart"
say "refused: $refused of $ROUNDS"; kill "$(jq -r .pid $hold)"; [ $bad$refused = 00 ] && echo "ALL OK" || echo "SOMETHING IS WRONG"
