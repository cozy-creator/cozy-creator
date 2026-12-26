#!/bin/bash
# dry.sh lone|behind: again.sh's parts on a runner without a card. `cozy machine ssh` is this computer, the card's name is made up, no model is fetched.
set -uo pipefail
[ -n "${GITHUB_ACTIONS:-}" ] || { echo "only on a runner"; exit 2; }
W=$PWD; S=/srv/card; mkdir -p t; tar -xzf card/e.tgz -C t; E=$W/t/evidence
sudo mkdir -p $S/base/bin $S/lib $S/flat; gh run download 51851891294 -R "$GITHUB_REPOSITORY" -n cozy-seed-base -D dl; sudo install -m755 "$(find dl -name cozy | head -1)" $S/base/bin/cozy; echo x | sudo tee $S/lib/libcudnn.so.9 $S/lib/libstrassen_kernels_sm89.so > /dev/null; rm -rf dl
sudo cp $E/next-card-20261225/{card.sh,running.py,opened.py,room.py} $S/; sudo sed -i 's/ -c "export PATH=/ -c "unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR; export PATH=/; s/T:-3600/T:-${T0:-400}/' $S/card.sh; grep -n '^q()' $S/card.sh; sudo sed -i 's/^models) shift;.*/models) shift; say "left out here: $*";;/' $S/card.sh; sudo chmod -R a+rX $S
mkdir -p b; printf '#!/bin/bash\n[ "$1 $2" = "machine ssh" ] || { echo "not here: $*"; exit 9; }\nshift 4; exec sudo env HOME=/root bash -c "$*"\n' > b/cozy
printf '#!/bin/bash\ncase "$*" in -L) echo "GPU 0: made up"; echo "GPU 1: made up";; *compute_cap*) echo 8.9;; *memory.used*nounits*) echo 100;; *memory.used*) echo "100 MiB";; *) echo "a runner";; esac\n' | sudo tee /usr/local/bin/nvidia-smi > /dev/null; chmod +x b/cozy; sudo chmod +x /usr/local/bin/nvidia-smi
printf 'asked-base 51851891294 cozy-seed-base 9d0a880eac00000000\nasked 51851891294 cozy-seed-head 5ce3f3b65e14851840173adfda0df7e8cbdc7403\nasked-timed 51851891294 cozy-seed-head 5ce3f3b65e14851840173adfda0df7e8cbdc7403\n' > $E/cl-1607-question-pauses-a-render-20261225/builds.txt
export PATH=$W/b:$PATH BOUND=${BOUND:-6}; A="bash $E/cl-1607-question-pauses-a-render-20261225/again.sh m"
[ $1 != new -a $1 != two ] || printf 'asked-base 51862300126 cozy-asked-base fe1fa376aae573549128e4dba0877af422e455f9\nasked 51862300126 cozy-asked a5309af1d17373e6ae8ccac92997046590673136\n' > $E/cl-1607-question-pauses-a-render-20261225/builds.txt
case $1 in
new) $A out setup core; sudo find /home/q4/room -name "*.jsonl" -exec head -c 700 {} +; $A out2 behind step;;
abc) printf 'asked-timed 51863764173 cozy-asked-timed2 9e760cefdcf415d9a6240b83208c004f9fb2f8c5\n' > $E/cl-1607-question-pauses-a-render-20261225/builds.txt; $A out setup 2>&1 | tail -3; sudo sed -i 's/T:-400/T:-60/' $S/card.sh; sudo cp $E/abc/look.py $E/abc/disk.py /srv/; sudo -u v4 mkdir -p /home/v4/.cache/x; sudo -u v4 dd if=/dev/urandom of=/home/v4/.cache/x/big bs=1M count=600 status=none; cozy machine ssh m -- "bash $E/abc/abc.sh"; echo "abc: $?"; sudo head -c 700 /srv/abc/look.txt; sudo cat /srv/abc/look.err; ls /srv/card/one;;
paused) export BUILDS=$E/cl-1707-paused-box-20261226/builds.txt BOUND=20; sed -i 's/"Paused" in face/"Waiting" in face/g' $E/cl-1607-question-pauses-a-render-20261225/card.py; $A out setup paused; sudo ls -R /home/v4/box | grep -v "^$" | head -40; sudo tail -n 4 /home/v4/box/results.jsonl | cut -c1-900;;
two) $A out setup > /dev/null 2>&1; echo "setup alone: $?"; bash $E/cr-597-idle-card-20261225/two.sh m out2 two; echo "two: $?"; ls -R out2 | head -20; tar -xzf out2/two.tgz; find two -type f | grep -v '.cozy' | head -30; head -c 1500 two/*.jsonl;;
step) export T0=900 BOUND=40; $A out setup; sudo sed -i 's/T:-400/T:-900/' $S/card.sh; $A out2 step; tar -xzf out2/home.tgz; ls v4/step | head -60; head -c 1500 v4/step/*rewrite-runs.json; for f in v4/step/*run-*.json; do echo "== $f"; head -c 600 $f; done;;
lone) $A out setup; END=$(($(date +%s) + 240)) $A out2 lone;; # the fixed end comes within the first five rounds: no second five
behind) $A out setup; echo "#### refs without a picture"; $A out0 video
    sudo apt-get install -y ffmpeg > /dev/null 2>&1; for n in man woman; do sudo -u q4 mkdir -p /home/q4/room/asked-base-core-$n; sudo -u q4 ffmpeg -v error -y -f lavfi -i testsrc=size=1024x1024 -frames:v 1 /home/q4/room/asked-base-core-$n/$n.png; done
    sudo -u v4 mkdir -p /home/v4/step/videos; sudo -u v4 ffmpeg -v error -y -f lavfi -i testsrc=size=960x544:rate=24 -t 2 /home/v4/step/videos/asked-base-1.mp4
    echo "#### as on the rental: behind, then refs"; $A out2 behind; sudo sed -i "s/T:-400/T:-60/" $S/card.sh; $A out3 video; ls -l $S/refs $S/videos; tar -xzf out2/home.tgz 2>/dev/null; ls -R /home/v4/room 2>/dev/null | head -20;;
esac
echo "#### what came home"; for o in out out2 out3; do [ ! -e $o/home.tgz ] || { echo "== $o"; tar -tzf $o/home.tgz | grep -v "/project-\|\.vault\|/logs" | head -40; }; done; ps aux | grep -c "[c]alcifer"; sudo find /home/v4/room /home/q4/lone -name "*.png" -size +0 2>/dev/null | head; mkdir -p seen; sudo cp -r /home/*/box seen/ 2>/dev/null; sudo cp -r /home/*/lone seen/ 2>/dev/null; sudo cp -r /home/*/room seen/ 2>/dev/null; sudo chmod -R a+rX seen
