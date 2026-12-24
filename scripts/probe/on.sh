#!/bin/bash
# on.sh <ssh port> <root@host>: #5646 against the RC on a rented machine whose own work is over, some 10 to 15 minutes with the copy to it. Results come to results-<time>/ beside this file, also if it's ended (TERM or Ctrl-C): then the run there is ended first.
set -euo pipefail
cd "$(dirname "$0")"; port=$1 host=$2; O=(-i "$HOME/.ssh/id_ed25519" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ServerAliveInterval=20)
there() { ssh -p "$port" "${O[@]}" "$host" "$@"; }
[ -f card.tgz ] || { echo "card.tgz isn't there"; exit 1; }
scp -q -P "$port" "${O[@]}" card.tgz "$host:/root/card.tgz"
fetch() {
  trap - EXIT INT TERM; to=results-$(date +%H%M); mkdir -p "$to"
  there 'pkill -TERM -f "^bash /root/card/card.sh" && for _ in $(seq 40); do grep -q ^CARDDONE /root/card.log && break; sleep 1; done; true'
  scp -q -r -P "$port" "${O[@]}" "$host:/root/card-results" "$host:/root/card.log" "$to/" || true; there 'rm -rf /root/card /root/card.tgz /root/card-results'; echo "results: $PWD/$to"
}
trap fetch EXIT; trap 'exit 1' INT TERM
there 'rm -rf /root/card && mkdir /root/card && tar xzf /root/card.tgz -C /root/card && : > /root/card.log && { setsid nohup bash /root/card/card.sh > /root/card.log 2>&1 < /dev/null & sleep 2; tail -n +1 -F /root/card.log | sed -u "/^CARDDONE/q"; }' &
wait $!
