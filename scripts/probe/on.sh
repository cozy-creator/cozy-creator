#!/bin/bash
# on.sh <ssh port> <root@host>: #5646 against the RC on a rented machine whose own work is over, some 10 to 15 minutes with the copy to it. Results come to results-<time>/ beside this file.
set -euo pipefail
cd "$(dirname "$0")"; port=$1 host=$2; O=(-i "$HOME/.ssh/id_ed25519" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ServerAliveInterval=20)
[ -f card.tgz ] || { echo "card.tgz isn't there"; exit 1; }
scp -q -P "$port" "${O[@]}" card.tgz "$host:/root/card.tgz"
ssh -p "$port" "${O[@]}" "$host" 'rm -rf /root/card && mkdir /root/card && tar xzf /root/card.tgz -C /root/card && setsid nohup bash /root/card/card.sh > /root/card.log 2>&1 < /dev/null & sleep 2; tail -n +1 -F /root/card.log | sed "/^CARDDONE/q"'
to=results-$(date +%H%M); mkdir -p "$to"; scp -q -r -P "$port" "${O[@]}" "$host:/root/card-results" "$host:/root/card.log" "$to/"; ssh -p "$port" "${O[@]}" "$host" 'rm -rf /root/card /root/card.tgz /root/card-results'; echo "results: $PWD/$to"
