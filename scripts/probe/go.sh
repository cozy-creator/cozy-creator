#!/bin/bash
# go.sh <machine> <name=run>…: card.sh on a rented machine whose own work is over, over `cozy machine ssh`, with the builds of those dev-build runs (rc, records, apart). The machine fetches them and the kernels from GitHub itself. Log and results come to results-<time>/, also if it's ended here. ARGS go to card.py.
set -euo pipefail
cd "$(dirname "$0")"; m=$1 repo=cozy-creator/cozy-creator blob=eb9b3e605218 to=$PWD/results-$(date -u +%H%M) R=${R:-/root}; shift; mkdir -p "$to"
there() { if [ "$m" = here ]; then bash -c "$1"; else timeout "${T:-60}" cozy machine ssh "$m" "$1" 2> >(grep -v "^Warning" >&2); fi; }
say() { echo "$(date -u +%T) $*"; }
# A short-lived address of an artifact, which needs no account.
at() { local id; id=$(gh api "repos/$repo/actions/runs/$1/artifacts" -q '.artifacts[0].id'); curl -sS -o /dev/null -D - -H "Authorization: Bearer $(gh auth token)" "https://api.github.com/repos/$repo/actions/artifacts/$id/zip" | tr -d '\r' | sed -n 's/^[Ll]ocation: //p'; }
get="" names=""; for b in "$@"; do u=$(at "${b#*=}"); [ -n "$u" ] || { say "no build for $b"; exit 1; }; get+="curl -fsS -o ${b%%=*}.zip '$u' & "; names+="${b%%=*} "; done
small=$(tar cz card.py card.sh | base64 -w0)
say "sending the script; the machine fetches: $names"
T=300 there "set -e; rm -rf $R/card; mkdir -p $R/card/bins $R/card/kernels; cd $R/card; echo $small | base64 -d | tar xz
sm=\$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
$get curl -fsSL -o kernels/libstrassen_kernels_sm\$sm.so https://github.com/$repo/releases/download/kernel-blobs-$blob/libstrassen_kernels_sm\$sm-linux-x86_64-$blob.so & wait
for b in $names; do python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \$b.zip \$b; (cd \$b && sha256sum -c --quiet *.sha256); mv \$b/cozy-linux-x86_64 bins/\$b; chmod 755 bins/\$b; echo \$b \$(bins/\$b --version); rm -rf \$b \$b.zip; done; ls -la kernels; df -h --output=avail $R | tail -1"
fetch() { trap - EXIT INT TERM; there "pkill -TERM -f '^bash $R/card/card.sh' && for _ in \$(seq 40); do grep -q ^CARDDONE $R/card.log && break; sleep 1; done; cd $R && tar cz card.log card-results 2>/dev/null | base64 -w0" | base64 -d | tar xz -C "$to" || true; there "rm -rf $R/card $R/card.log $R/card-results; id cardcheck 2>&1; nvidia-smi --query-gpu=memory.used --format=csv,noheader" || true; say "results: $to"; }
trap fetch EXIT; trap 'exit 1' INT TERM
say "starting"; there ": > $R/card.log; setsid nohup bash $R/card/card.sh ${ARGS:-} > $R/card.log 2>&1 < /dev/null & sleep 1"
seen=0
while :; do sleep 5; l=$(there "tail -n +$((seen + 1)) $R/card.log" || true); [ -z "$l" ] || { echo "$l"; seen=$((seen + $(wc -l <<< "$l"))); }; grep -q ^CARDDONE <<< "$l" && break; done
