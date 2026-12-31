#!/bin/bash
# pretended.sh <cozy>: a pretended machine, `mock-gpu`, for run.sh's user (PRETEND), as trial/page.sh of xs-300 has it for B4. It plays the models; what it answers is larger for an upscale, and another each time.
set -u; C=$(readlink -f "$1") D=$(dirname "$(readlink -f "$0")"); unset XDG_RUNTIME_DIR; export NO_COLOR=1; cd "$HOME"; mkdir -p .cozy/keys w; chmod 700 .cozy; V=$($C --version | awk '{print $2}'); echo "$V"
(HOURLY=1200000 setsid node "$D/mock.mjs" --ready-file "$HOME/w/ready" --version "$V" --hub-port 19000 --machine-port 19001 > w/mock.out 2> w/mock.log &); for i in $(seq 100); do [ -s w/ready ] && break; sleep .2; done
printf 'hub_url = "http://127.0.0.1:19000"\ndev = true\n' > .cozy/config.toml
[ "${SIDE:-}" != after ] || printf '[calcifer]\ndevelopment_web = "127.0.0.1:5173"\n' >> .cozy/config.toml
node -e 'const c=require("crypto"),f=require("fs"),o="http://127.0.0.1:19000",{privateKey}=c.generateKeyPairSync("ml-dsa-65");f.writeFileSync(process.env.HOME+"/.cozy/keys/device-"+c.createHash("sha256").update(o).digest("hex")+".json",JSON.stringify({version:2,algorithm:"ml-dsa-65",hub:o,email:"mock@example.com",device_key_id:"key-mock",private_key:privateKey.export({type:"pkcs8",format:"der"}).toString("base64url")}),{mode:0o600});const k=c.generateKeyPairSync("ml-dsa-65").privateKey;f.writeFileSync(process.env.HOME+"/.cozy/keys/owner.key",k.export({type:"pkcs8",format:"pem"}),{mode:0o600})'
curl -s -X POST -d @"$D/script.json" http://127.0.0.1:19000/__control/config | head -c 200; echo
$C machine ls > /dev/null; for n in $(seq 40); do $C machine ls --json | grep -q '"state": *"ready"' && break; sleep 1; done; $C machine ls
exit 0
