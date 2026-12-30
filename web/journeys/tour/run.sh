#!/bin/bash
# PARTS: which tours; WEB=1: this checkout's page by Vite, else the one built into the program.
set -uo pipefail; . "$(dirname "$0")/what.sh"; mkdir -p "$OUT"; D=$(dirname "$(readlink -f "$0")") R=$(mktemp -d)
if [ -n "${WEB:-}" ]; then pnpm --dir web/app install --frozen-lockfile --silent; (cd web/app; exec pnpm exec vite > "$OUT/vite.log" 2>&1) & for i in $(seq 60); do curl -sf http://127.0.0.1:5173/ > /dev/null && break; sleep .5; done; fi
port=${FIRST:-18818}
for p in $PARTS; do
  H=$R/$p; mkdir -p "$H/run" "$H/.cozy/keys"; chmod 700 "$H/run" "$H/.cozy"; port=$((port + 1))
  env -i PATH="$PATH" HOME="$H" XDG_RUNTIME_DIR="$H/run" PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/ms-playwright}" COZY_BIN="$COZY_BIN" OUT="$OUT/$p" PORT=$port WEB="${WEB:-}" NO_COLOR=1 timeout 600 node "$D/$p.mjs" 2>&1 | tee "$OUT/$p.log"
done
