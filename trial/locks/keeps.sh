#!/bin/bash
# keeps.sh <program> <name>: what a running Cozy keeps: its memory and open files while one encrypted project is locked and unlocked 150 times, edited and read in between, and while 60 further projects are made, read and removed.
set -uo pipefail; C=$1 A=$2 W=/tmp/keeps-$2; mkdir -p $W/pics; export HOME=$W/home NO_COLOR=1; mkdir -p $HOME/.cozy; unset XDG_RUNTIME_DIR; hold=$HOME/.cozy/run/calcifer.lock.holder; printf 'dev = true\n' > $HOME/.cozy/config.toml; printf 'a long enough passphrase' > $W/pass
s() { local p; p=$(jq -r .pid $hold); echo "KEEPS $A $1: $(awk '/^VmRSS/{print int($2/1024)}' /proc/$p/status) MB, $(ls /proc/$p/fd | wc -l) files, $(ls /proc/$p/task | wc -l) threads"; }
python3 - $W/pics 100 <<'PY'
import os,sys,zlib,struct
c=lambda t,b: struct.pack(">I",len(b))+t+b+struct.pack(">I",zlib.crc32(t+b))
for i in range(int(sys.argv[2])): open(f"{sys.argv[1]}/{i}.png","wb").write(b"\x89PNG\r\n\x1a\n"+c(b"IHDR",struct.pack(">IIBBBBB",256,256,8,2,0,0,0))+c(b"IDAT",zlib.compress(b"".join(b"\0"+os.urandom(768) for _ in range(256))))+c(b"IEND",b""))
PY
P=$W/film; $C new $P --passphrase-file $W/pass --recovery-out $W/rec --no-open -y > /dev/null; (cd $P; for i in $(seq 0 99); do printf 'pic_%s:\n  kind: image\n  description: "number %s"\n  takes:\n    - file: %s\n' $i $i $W/pics/$i.png; done | $C apply -f - > /dev/null); s "locks 0"
for n in $(seq 150); do (cd $P; $C lock -y > /dev/null 2>&1; $C unlock --passphrase-file $W/pass -y > /dev/null 2>&1; printf 'n_%s:\n  kind: text\n  text: "%s"\n' $n $n | $C apply -f - > /dev/null; $C get --all --takes --json > /dev/null); [ $((n % 25)) != 0 ] || s "locks $n"; done
for n in $(seq 60); do Q=$W/p$n; $C new $Q --unencrypted --no-open -y > /dev/null; (cd $Q; printf 'a:\n  kind: image\n  takes:\n    - file: %s\nb:\n  kind: text\n  text: "%s"\n' $W/pics/$((n % 100)).png $n | $C apply -f - > /dev/null; $C get --all --json > /dev/null); rm -rf $Q; [ $((n % 15)) != 0 ] || s "projects $n"; done; sleep 90; s "90 s later"; kill $(jq -r .pid $hold)
