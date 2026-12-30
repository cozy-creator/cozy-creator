#!/bin/bash
# race.sh <was> <now> <what> [blocks] [locks a block]: how long `cozy lock` takes, both programs in turns on the same made-up project (300 pictures boxes with two takes, encrypted), each with a home of its own. <what>: idle: nothing goes on.
# page: a page is open on it and three readers ask for it all the time. waits: a rewrite asked for ahead stands in line on a machine that answers. Each line: the program, how long, what the lock said, what was still mounted right after.
set -uo pipefail; WHAT=$3 BLOCKS=${4:-4} EACH=${5:-5} D=$(cd "$(dirname "$0")" && pwd) W=/tmp/race-$3; mkdir -p $W/pics; declare -A prog=([was]=$1 [now]=$2) ID; unset XDG_RUNTIME_DIR; export NO_COLOR=1
printf 'a long enough passphrase' > $W/pass; now() { date +%s%3N; }; hold() { echo $W/$1/.cozy/run/calcifer.lock.holder; }
c() { local a=$1; shift; HOME=$W/$a ${prog[$a]} "$@"; }; in_p() { local a=$1; shift; (cd $W/$a/film && HOME=$W/$a ${prog[$a]} "$@" 2>> $W/$a.err); }
ask() { local a=$1; printf 'header = "Authorization: Bearer %s"\n' "$(jq -r .token "$(hold $a)")" > $W/auth-$a-$BASHPID; curl -sS -K $W/auth-$a-$BASHPID -X "$2" -H 'Content-Type: application/json' ${4:+-d "$4"} "http://$(jq -r .address "$(hold $a)")/v1/projects/${ID[$a]}/$3"; unlink $W/auth-$a-$BASHPID; }
python3 - $W/pics 300 <<'PY'
import os,sys,zlib,struct
c=lambda t,b: struct.pack(">I",len(b))+t+b+struct.pack(">I",zlib.crc32(t+b))
for i in range(int(sys.argv[2])):
    for k in range(2): open(f"{sys.argv[1]}/{i}-{k}.png","wb").write(b"\x89PNG\r\n\x1a\n"+c(b"IHDR",struct.pack(">IIBBBBB",256,256,8,2,0,0,0))+c(b"IDAT",zlib.compress(b"".join(b"\0"+os.urandom(768) for _ in range(256))))+c(b"IEND",b""))
PY
port=19000; for a in was now; do mkdir -p $W/$a/.cozy/keys; printf 'dev = true\n' > $W/$a/.cozy/config.toml
  if [ $WHAT = waits ]; then v=$(c $a --version | awk '{print $2}'); (HOURLY=1200000 setsid node $D/mock-services.mjs --ready-file $W/ready-$a --version "$v" --hub-port $port --machine-port $((port + 1)) > /dev/null 2> $W/mock-$a.log &); for t in $(seq 100); do [ -s $W/ready-$a ] && break; sleep .2; done; [ -s $W/ready-$a ] || { echo 'the pretended machine does not start:'; tail -5 $W/mock-$a.log; exit 1; }
    printf 'hub_url = "http://127.0.0.1:%s"\ndev = true\n' $port > $W/$a/.cozy/config.toml; HOME=$W/$a node -e 'const c=require("crypto"),f=require("fs"),o=process.argv[1],{privateKey}=c.generateKeyPairSync("ml-dsa-65");f.writeFileSync(process.env.HOME+"/.cozy/keys/device-"+c.createHash("sha256").update(o).digest("hex")+".json",JSON.stringify({version:2,algorithm:"ml-dsa-65",hub:o,email:"mock@example.com",device_key_id:"key-mock",private_key:privateKey.export({type:"pkcs8",format:"der"}).toString("base64url")}),{mode:0o600});const k=c.generateKeyPairSync("ml-dsa-65").privateKey;f.writeFileSync(process.env.HOME+"/.cozy/keys/owner.key",k.export({type:"pkcs8",format:"pem"}),{mode:0o600})' http://127.0.0.1:$port
    curl -s -X POST -d '{"holdRewrites":true}' http://127.0.0.1:$port/__control/config > /dev/null; fi
  c $a new $W/$a/film --passphrase-file $W/pass --recovery-out $W/recovery-$a --no-open -y > $W/new-$a 2>&1 || tail -3 $W/new-$a
  for from in $(seq 0 50 299); do for i in $(seq $from $((from + 49))); do printf 'pic_%s:\n  kind: image\n  description: "a street in the rain, number %s"\n  takes:\n    - file: %s\n    - file: %s\n' $i $i $W/pics/$i-0.png $W/pics/$i-1.png; done | in_p $a apply -f - > /dev/null; done
  printf 'words:\n  kind: text\n  text: first\nposter:\n  kind: image\n  flux.3-klein/image:\n    prompt: "a boat"\n' | in_p $a apply -f - > /dev/null; ID[$a]=$(in_p $a status --json --full | jq -r .project.id)
  [ $WHAT != waits ] || { for n in $(seq 60); do c $a machine ls --json 2> /dev/null | grep -q '"state": *"ready"' && break; sleep 1; done; in_p $a machine use mock-gpu > /dev/null; }; echo "$a: $(c $a --version), $(in_p $a get --all --json | jq '.nodes | length') boxes"; port=$((port + 10)); done
[ $WHAT != page ] || { echo off > $W/url; (cd $D && node page.cjs $W/url > $W/page.log 2>&1 &); }
reads() { while [ ! -f $W/stop ]; do ask $1 GET "" > /dev/null 2>&1; for f in $(shuf -n 6 $W/files-$1); do ask $1 GET "thumbs/$f" > /dev/null 2>&1; done; in_p $1 get --all --json > /dev/null 2>&1; done; }
for a in was now; do (cd "$(mount | grep -o "$W/$a/.cozy/run/cozy-vault-views/[^ ]*/view" | tail -1)/files" && sha256sum *) | cut -c1-64 > $W/files-$a; done; n=0; went() { curl -s http://127.0.0.1:$([ $1 = was ] && echo 19000 || echo 19010)/__control/state | jq '[.runs[]? | select(.target | test("enhance")) | select(.state == "queued")] | length'; }
for b in $(seq $BLOCKS); do for a in was now; do
  rm -f $W/stop; pids=; if [ $WHAT = page ]; then for k in 1 2 3; do reads $a & pids="$pids $!"; done; fi
  for i in $(seq $EACH); do n=$((n + 1)); [ $WHAT != page ] || { (cd $W/$a/film && HOME=$W/$a BROWSER=/usr/bin/true ${prog[$a]} open --json 2> /dev/null) | jq -r .url > $W/url.n; mv $W/url.n $W/url; }
    ask $a PATCH assets/words "{\"fields\": {\"text\": \"round $n\"}}" > /dev/null; w=
    if [ $WHAT = waits ]; then ask $a PATCH assets/poster "{\"fields\": {\"prompt\": \"a boat, number $n\"}}" > /dev/null; (ask $a POST assets/poster/enhance '{"mode":"qwen4","speculative":true}' > $W/enhance-$a 2>&1 &); for t in $(seq 60); do w=$(went $a); [ "${w:-0}" -gt 0 ] && break; sleep .1; done; w=", in line: ${w:-0}"; fi
    sleep 2; t=$(now); in_p $a lock -y > $W/lock 2>&1; r=$?; t=$(($(now) - t)); m=$(mount | grep -c "$W/$a/.cozy/run/cozy-vault-views/")
    u=$(now); until in_p $a unlock --passphrase-file $W/pass -y > $W/unlock 2>&1; do [ $(($(now) - u)) -lt 20000 ] || break; sleep .1; done; x=$(in_p $a get words --json | jq -r .nodes.words.text); [ "$x" = "round $n" ] || x="WRONG words: $x"
    echo "LOCK $WHAT $a $t ms, exit $r, mounted then $m, unlocked in $(($(now) - u)) ms$w; $x; $(tail -1 $W/lock | cut -c1-90)"; [ $r = 0 ] || tail -4 $W/$a.err | tr '\n' ' ' | cut -c1-400; done
  touch $W/stop; [ -z "$pids" ] || wait $pids; [ $WHAT != page ] || echo off > $W/url; sleep 1; done; done
[ $WHAT != page ] || echo end > $W/url; for a in was now; do kill "$(jq -r .pid "$(hold $a)")"; done; pkill -f mock-services.mjs; exit 0
