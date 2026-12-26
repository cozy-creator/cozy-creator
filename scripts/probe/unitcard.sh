#!/usr/bin/env bash
# pictures.py with a stand-in for Cozy: does it say yes when all is right, and no for each fault?
set -uo pipefail
O=$RUNNER_TEMP/out; T=$RUNNER_TEMP; sudo useradd -m -s /bin/bash q4; sudo mkdir -p /srv/card/in /usr/local/lib/cozy/strassen; sudo cp $T/pictures.py $T/cudnn.sh /srv/card/in/; echo /usr/local/lib/cozy/strassen | sudo tee /etc/ld.so.conf.d/cozy-strassen.conf > /dev/null
sudo cp /usr/lib/x86_64-linux-gnu/libz.so.1 /usr/lib/x86_64-linux-gnu/libcudnn.so.9; printf '#!/bin/sh\necho "a card, 1, 2 MiB"\n' | sudo tee /usr/local/bin/nvidia-smi > /dev/null; sudo chmod +x /usr/local/bin/nvidia-smi
cat > $T/stub <<'X'
#!/bin/bash
S=$HOME/.cozy/sidecars F="libcudnn.so.9 libcudnn_ops.so.9 libcublasLt.so.13 libnvrtc.so.13"; P=$S/cuda-runtime/$(printf 'a%.0s' $(seq 64))
case "$1 $2" in --version*) echo "cozy KIND";; new*) for d; do :; done; mkdir -p ~/"$d";; "run show") echo "{\"execution_ms\": MS}";; run*)
  if [ KIND = rc ]; then mkdir -p $S/v0; for f in $F; do [ -e $S/v0/$f ] || echo x > $S/v0/$f; cat $S/v0/$f > /dev/null; done
  else if ! pgrep -u q4 -x sleep > /dev/null; then # an engine's start
    if [ -d $P ]; then [ FAULT = beside ] || rm -rf $S/v0; elif [ -d $S/v0 ]; then mkdir -p $P; for f in $F; do ln $S/v0/$f $P/$f; done; else mkdir -p $P; for f in $F; do echo x > $P/$f; done; fi; setsid sleep 500 > /dev/null 2>&1 < /dev/null & fi; sleep .3; cat $S/v0/* > /dev/null 2>&1; for f in $F; do cat $P/$f > /dev/null; done; [ FAULT != other ] || cat /usr/lib/x86_64-linux-gnu/libcudnn.so.9 > /dev/null 2>&1; fi
  mkdir -p out; s=${*##*seed=}; echo "picture $s$([ FAULT = file ] && [ KIND = new ] && echo differs)" > out/a.webp; echo '{"id":"run-0123456789abcdef01234567"}';; esac
X
sudo -u q4 mkdir -p /home/q4/.cozy; printf '[machine]\nroot = "x"\ngpu_memory_limit = "8GiB"\n' | sudo -u q4 tee /home/q4/.cozy/config.toml > /dev/null; sudo chmod 755 /usr/local/lib/cozy
left() { echo "  left: $(sudo stat -c %a /usr/local/lib/cozy), $(ls /usr/lib/x86_64-linux-gnu | grep -c libcudnn) of the system's, limit $(sudo grep -c gpu_memory_limit /home/q4/.cozy/config.toml), $(pgrep -c -u q4) of q4's run" | tee -a $O/result; }
left
for fault in none other; do sed "s/KIND/rc/g;s/MS/1000/;s/FAULT/none/g" $T/stub > $T/rc; sed "s/KIND/new/g;s/MS/$([ $fault = slow ] && echo 1100 || echo 1001)/;s/FAULT/$fault/g" $T/stub > $T/new; chmod 755 $T/rc $T/new; sudo cp $T/rc $T/new /srv/card/in/
  echo "== $fault" | tee -a $O/result; sudo python3 -I /srv/card/in/pictures.py q4 /srv/card/in/rc /srv/card/in/new > $O/$fault.txt 2>&1; echo "exit $?" | tee -a $O/result; grep -E "NO:|RULE|Trace|Error" $O/$fault.txt | cut -c1-300 | tee -a $O/result; done
cat $O/none.txt | tee -a $O/result; ls -la /home/q4 /usr/lib/x86_64-linux-gnu/libcudnn* /etc/ld.so.conf.d /usr/local/lib/cozy | tee -a $O/result; sudo ls /home/q4/.cozy | tee -a $O/result
