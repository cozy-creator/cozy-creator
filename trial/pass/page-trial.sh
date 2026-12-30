#!/bin/bash
# page.sh, in the stand-in rental, as root: B4 against the pretended Hub and machine of cl-1848 (mock-services.mjs, in /d/loop), which play Qwen4's and H3's part
F=/opt/room; pkill -u room; sleep 1; cat > /tmp/b4-trial.sh <<'X'
unset XDG_RUNTIME_DIR; export NO_COLOR=1 PATH=/opt/room/pw/node/bin:$PATH ON=mock-gpu ARM=head; cd ~; rm -rf .cozy w b4t; mkdir -p .cozy/keys w; C=/opt/room/head/bin/cozy; V=$($C --version | awk '{print $2}')
(HOURLY=1200000 setsid node /opt/room/mock-services.mjs --ready-file ~/w/ready --version "$V" --hub-port 19000 --machine-port 19001 > ~/w/mock.out 2> ~/w/mock.log &); for i in $(seq 50); do [ -s w/ready ] && break; sleep .2; done
printf 'hub_url = "http://127.0.0.1:19000"\ndev = true\n' > .cozy/config.toml
node -e 'const c=require("crypto"),f=require("fs"),o="http://127.0.0.1:19000",{privateKey}=c.generateKeyPairSync("ml-dsa-65");f.writeFileSync(process.env.HOME+"/.cozy/keys/device-"+c.createHash("sha256").update(o).digest("hex")+".json",JSON.stringify({version:2,algorithm:"ml-dsa-65",hub:o,email:"mock@example.com",device_key_id:"key-mock",private_key:privateKey.export({type:"pkcs8",format:"der"}).toString("base64url")}),{mode:0o600});const k=c.generateKeyPairSync("ml-dsa-65").privateKey;f.writeFileSync(process.env.HOME+"/.cozy/keys/owner.key",k.export({type:"pkcs8",format:"pem"}),{mode:0o600})'
curl -s -X POST -d "{\"brain\":\"${BRAIN:-good}\",\"renderMs\":15000}" http://127.0.0.1:19000/__control/config | head -c 200; echo
$C machine ls > /dev/null; for n in $(seq 40); do $C machine ls --json | grep -q '"state": *"ready"' && break; sleep 1; done; $C machine ls
END=$(($(date +%s) + ${S:-200})) timeout ${S:-200} python3 -u /opt/room/b4.py $C ~/b4t
X
cp /tmp/b4-trial.sh /home/room/b4-trial.sh; chown room: /home/room/b4-trial.sh; su - room -c "BRAIN=${BRAIN:-good} S=${S:-200} bash ~/b4-trial.sh"; pkill -u room; true
