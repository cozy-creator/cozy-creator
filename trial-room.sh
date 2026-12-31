#!/bin/bash
# trial-room.sh <cozy> <before sha>: the journeys of the Timeline's page, and the tour before and after.
set -uo pipefail; COZY=$1 OUT=$RUNNER_TEMP/small; mkdir -p "$OUT"; REAL=$HOME; export PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright"
port=18830
for w in after; do
  COZY=$RUNNER_TEMP/cozy-$w
  H=$(mktemp -d); mkdir -p "$H/run" "$H/.cozy"; chmod 700 "$H/run" "$H/.cozy"
  export HOME=$H XDG_RUNTIME_DIR=$H/run COZY_BIN=$COZY; port=$((port + 1))
  export COZY_UI_URL=$("$COZY" open --port $port --json | jq -r .url | sed 's#/*$##'); echo "$w at $COZY_UI_URL"
  one() { COZY_JOURNEY_ARTIFACTS=$RUNNER_TEMP/art-$1 pnpm --dir web/journeys exec playwright test "${@:2}" > "$OUT/$1.txt" 2>&1; echo "RESULT $1 $?"; grep -E "^ +[✓✘]|[0-9]+ (passed|failed)|Error:|^ +> +[0-9]+ \|" "$OUT/$1.txt" | cut -c1-200 | tail -40; }
  one rows specs/ui-18.spec.ts
  one specs specs/ui-11.spec.ts specs/ui-13.spec.ts specs/ui-14.spec.ts specs/ui-15.spec.ts specs/ui-16.spec.ts specs/ui-17.spec.ts specs/ui-2.spec.ts specs/ui-9.spec.ts
  one focus --config rewrite.config.ts focus-canvas.ts
  one again specs/ui-18.spec.ts --repeat-each 2
  mkdir -p "$OUT/folded-sides"; for d in "$RUNNER_TEMP"/art-rows/screenshots/* ; do cp -r "$d" "$OUT/folded-sides/"; done
  cp "$RUNNER_TEMP"/art-rows/playwright-results/*/test-failed-1.png "$OUT/folded-sides/" 2>/dev/null
  pid=$(jq -r .pid "$(find "$H" -name calcifer.lock.holder 2>/dev/null | head -1)"); kill "$pid"; sleep 3; export HOME=$REAL
done
for f in $(find "$OUT/folded-sides" -name "*.png" 2>/dev/null); do ffmpeg -v error -y -i "$f" -q:v 6 "${f%.png}.jpg" && mv "$f" "$RUNNER_TEMP/"; done; du -sh "$OUT"
