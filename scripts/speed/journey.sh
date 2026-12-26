#!/bin/bash
# journey.sh <sha> <grep> <times> <busy loops>: journeys of the page as that commit has it, with Cozy and the page built from it, each repeated.
set -euo pipefail
sha=$1; J=$RUNNER_TEMP/j; I=$RUNNER_TEMP/i; mkdir -p "$RUNNER_TEMP/keep"
git fetch -q --depth 1 origin "$sha"; git worktree add -q "$J" "$sha"; cd "$J"
# PLAIN=1: projects without encryption. SPEC=<sha>: the journeys as that commit has them.
[ -z "${SPEC:-}" ] || { git fetch -q --depth 1 origin "$SPEC"; git checkout -q "$SPEC" -- web/journeys; }
[ -z "${PLAIN:-}" ] || { sed -i 's/"--passphrase-file", passphraseFile, "--no-open"/"--unencrypted", "--no-open"/' web/journeys/harness.ts; grep -n '"--unencrypted", "--no-open"' web/journeys/harness.ts; }
quiet() { local out=$RUNNER_TEMP/$1.txt; shift; "$@" > "$out" 2>&1 || { tail -40 "$out"; exit 1; }; }
quiet pnpm npm i -g pnpm@11.0.0
quiet install pnpm --dir web/app install --frozen-lockfile; quiet web pnpm --dir web/app build
quiet build cargo build --locked -p cozy --bin cozy --features dev-unpinned-kernels
export COZY_BIN=$J/target/debug/cozy PLAYWRIGHT_BROWSERS_PATH=$RUNNER_TEMP/ms-playwright
quiet journeys pnpm --dir web/journeys install --frozen-lockfile; quiet chromium pnpm --dir web/journeys exec playwright install chromium --with-deps
mkdir -p "$I"/{run,cache,config}; chmod 700 "$I/run"; export HOME=$I XDG_RUNTIME_DIR=$I/run XDG_CACHE_HOME=$I/cache XDG_CONFIG_HOME=$I/config
export COZY_UI_URL=$("$COZY_BIN" open --port 18818 --json | tail -1 | python3 -c "import json,sys; print(json.load(sys.stdin)['url'].rstrip('/'))") COZY_JOURNEY_ARTIFACTS=$RUNNER_TEMP/art
busy=(); for _ in $(seq 1 "${4:-0}"); do (while :; do :; done) & busy+=($!); done
said=$RUNNER_TEMP/keep/said.txt; r=0; pnpm --dir web/journeys exec playwright test --grep "$2" --repeat-each="$3" --trace off --reporter=line > "$said" 2>&1 || r=$?
[ ${#busy[@]} = 0 ] || kill "${busy[@]}"
{ grep -aoE "Error: .*|Locator: .*|> *[0-9]+ \|.*" "$said" || true; } | sort | uniq -c | sort -rn | head -12
echo "RESULT $sha '$2', $3 times, load ${4:-0}: $(grep -aoE "[0-9]+ passed" "$said" | tail -1 || true), $(grep -aoE "[0-9]+ failed" "$said" | tail -1 || true)"; [ "$r" = 0 ] || tail -30 "$said"; exit "$r"
