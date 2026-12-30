#!/bin/bash
# b5.sh <folder> <now> <was> <end>, called by go.sh B5: `--on` between real Cozys with a real engine and card (cl-1861). `desk` and `attic` are two more users of this rental, each with a Cozy that shares its
# machine (`cozy machine share`); `room` joins both. Named, a picture is made on desk, though this computer (`local`) has the same card and is free. With desk and attic stopped, the new program refuses, and nothing goes to `local`;
# the old one sent it there, which is asked for comparison and isn't a fault of the new one. The same in an encrypted project where the rental can mount one (OPEN if not): somebody else's computers are named, and only `local` could take it.
# CPU=1: a function that needs no card in place of Klein, for the trial.
set -uo pipefail; O=$1 NOW=$2 WAS=$3 END=$4; F=/opt/room H=/home/room bad=0; left() { echo $((END - $(date +%s))); }; say() { echo "$(date -u +%T) $*"; }
as() { local u=$1 s; shift; s=$(left); [ "$s" -gt 5 ] || s=5; su - "$u" -c "unset XDG_RUNTIME_DIR; export NO_COLOR=1; umask 077; cd ${AT:-/home/$u}; timeout $s $*" < /dev/null; }
stops() { pkill -TERM -u "$1"; for i in $(seq 60); do pgrep -u "$1" > /dev/null || return 0; sleep .1; done; pkill -KILL -u "$1"; sleep .3; }
trap 'stops desk; stops attic; stops room' EXIT; trap 'exit 2' INT TERM HUP
is() { if [[ $2 == $3 ]]; then say "ok     $1: ${2:0:200}"; else say "WRONG  $1: '${2:0:300}', not '$3'"; bad=1; fi; }
# called <program>: what that side calls the picture's function (names.json)
called() { if [ "${CPU:-}" = 1 ]; then ask() { echo "_/character/frames --file video=$H/given/clip.mp4 at_s:=[$1.$1]"; }; K=flux.3-klein/image T=character/frames; return; fi
  K=$(python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])); print({**n[""],**n.get(sys.argv[2],{})}["klein"])' $F/names.json "$1"); T=${K%%/*}; ask() { echo "_/$K 'prompt=a harbour crane number $1 in fog, photograph' seed:=350$1 megapixels:=1 aspect_ratio=1:1 --no-enhance"; }; }
home() { local h=/home/$1; rm -rf $h/.cozy $h/.cache/cozy; install -d -o $1 -g $1 -m 700 $h/.cozy; if [ -d $H/store/blobs ] && [ $1 != room ] && [ ! -d $h/store/blobs ]; then install -d -o $1 -g $1 $h/store; chmod -R a+rX $H/store/blobs; cp -al $H/store/blobs $h/store/; for d in refs uses format; do [ ! -e $H/store/$d ] || cp -a $H/store/$d $h/store/; done; find $h/store -type d -exec chown $1: {} +; find $h/store \( -path '*/refs/*' -o -path '*/uses/*' -o -name format \) -type f -exec chown $1: {} +; fi
  printf '[machine]\nvisible_devices = "0"\nstore = "%s/store"\nroot = "%s/.cozy/machine"\n' $h $h > $h/.cozy/config.toml; chown $1: $h/.cozy/config.toml; as $1 $C config set machine.models_budget 500GB -y > /dev/null 2>&1; }
ran() { python3 -I -c 'import json,sys
r={}
for l in open(sys.argv[1]):
    try: v=json.loads(l)
    except ValueError: continue
    r=(v.get("run") or r) if isinstance(v,dict) else r
    e=v.get("error") if isinstance(v,dict) else None
    if e and not r: print("refused:",e.get("code"),e.get("message","")[:160]); sys.exit()
f=r.get("failure") or r.get("error") or {}
print(r.get("status"),"on",r.get("machine"),f.get("code",""))' "$1"; }
where() { AT=$P as room "$C run ls --all --limit 0 --json" 2> /dev/null | python3 -I -c 'import json,sys
r=json.loads(sys.stdin.read() or "{}").get("runs"); r is None and sys.exit("the list of runs is missing"); print(" ".join(sorted("%s:%s" % (x.get("machine") or "-",x.get("status")) for x in r if sys.argv[1] in x.get("target",""))) or "none")' $T; }
for u in desk attic; do id $u > /dev/null 2>&1 || useradd -m -s /bin/bash $u; done
# side <program>: a fresh Cozy of `room` that has joined both, and a project
joined() { stops room; home room; for u in desk attic; do as $u $C machine share --tier compute --json > $O/$u.share 2> $O/$u.err; python3 -I -c 'import json,sys
print([json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")][-1]["token"])' $O/$u.share > $H/$u.token 2>> $O/$u.err; unlink $O/$u.share; chown room: $H/$u.token; chmod 600 $H/$u.token; as room $C machine join --token-file $H/$u.token --name $u --json > $O/join-$1-$u.txt 2>&1 || say "OPEN   $u can't be joined: $(tail -c 300 $O/join-$1-$u.txt)"; unlink $H/$u.token; done
  P=$H/b5-$1; rm -rf $P; as room $C new $P --unencrypted --no-open -y > $O/new-$1.txt 2>&1; as room $C machine ls > $O/machines-$1.txt 2>&1; [ "$(grep -cE '^(desk|attic) .*ready' $O/machines-$1.txt)" = 2 ] || { say "OPEN   not both machines are ready:"; cat $O/machines-$1.txt; exit 2; }; }
for p in $NOW $WAS; do C=$F/$p/bin/cozy; called $p # the whole of a side is one program, its engines too
  for u in desk attic; do stops $u; home $u; done; joined $p; say "$p: $(as room $C --version), $(left) s left"
  AT=$P as room "$C run $(ask 4) --on local --json --full -y" > $O/$p-here.txt 2>&1; g=$(ran $O/$p-here.txt); [[ $g == "completed on local"* ]] || { say "OPEN   this computer can't take it either: $g"; exit 2; }
  if [ $p = $NOW ]; then
    AT=$P as room "$C run $(ask 1) --on desk --json --full -y" > $O/$p-named.txt 2>&1; is "named, it's made there" "$(ran $O/$p-named.txt)" "completed on desk*"
    printf 'Kite:\n  kind: image\n  %s:\n    prompt: a red kite over a grey roof, photograph\n    seed: 3510\n  rewriter: "off"\n' "$K" > $P/kite.yaml; chown room: $P/kite.yaml
    AT=$P as room "$C apply -f kite.yaml" > $O/apply.txt 2>&1 || { say "OPEN   the box can't be made: $(tail -c 200 $O/apply.txt)"; exit 2; }
    [ "${CPU:-}" = 1 ] || { AT=$P as room "$C render Kite --on desk --no-enhance --json -y" > $O/$p-render.txt 2>&1; is "a render of a box too" "$(where)" "desk:completed desk:completed local:completed"; }
  fi
  before=$(where); stops desk; stops attic; sleep 2; AT=$P as room "$C run $(ask 2) --on desk,attic --json --full -y" > $O/$p-gone.txt 2>&1; g=$(ran $O/$p-gone.txt); w=$(where)
  if [ $p = $NOW ]; then is "both gone, it's refused" "$g" "refused:*"; is "and nothing went elsewhere" "$w" "$before"
    sed -i 's/seed: 3510/seed: 3511/' $P/kite.yaml; AT=$P as room "$C apply -f kite.yaml" >> $O/apply.txt 2>&1 # with the same seed the take that's there stands, and nothing is sent
    AT=$P as room "$C render Kite --on desk,attic --no-enhance --json -y" > $O/$p-render-gone.txt 2>&1; is "a render is refused as well" "$(grep -oE 'machines_unavailable' $O/$p-render-gone.txt | head -1)" machines_unavailable; is "and went nowhere" "$(where)" "$before"
  elif [ "$w" != "$before" ] && [[ $w == *local:*local:* ]]; then say "SHOWN  the old one sent it to this computer: $g"; else say "note   the old one didn't send it to this computer either ($g; $w), so this row doesn't show the difference"; fi
  if [ $p = $NOW ] && [ "$(left)" -gt 60 ]; then # somebody else's computers and an encrypted project
    printf 'a long enough passphrase' > $H/pass; chown room: $H/pass; for u in desk attic; do as $u $C machine ls > /dev/null 2>&1; done; if as room "$C new $H/b5-sealed --passphrase-file $H/pass --recovery-out $H/recovery --no-open -y" > $O/sealed.txt 2>&1 && AT=$H/b5-sealed as room "$C run ls" > /dev/null 2>&1; then P=$H/b5-sealed
      AT=$P as room "$C run $(ask 3) --on desk --json --full -y" > $O/$p-sealed.txt 2>&1; is "an encrypted project's work isn't sent to somebody else's computer" "$(ran $O/$p-sealed.txt)" "refused: encrypted_project_peer_forbidden*"; is "nor to this one, which nobody named" "$(where)" "$before"
    else say "note   no encrypted project here, the rental can't mount it: $(tail -c 200 $O/sealed.txt | tr '\n' ' ')"; fi; rm -rf $H/b5-sealed $H/pass $H/recovery; fi
done
for u in desk attic; do rm -rf /home/$u/store; done
[ $bad = 0 ] && exit 0 || exit 1
