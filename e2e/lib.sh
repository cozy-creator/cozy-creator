# e2e/lib.sh: what the e2e suites share. A suite drives `cozy` the way a person does, in the default ~/.cozy,
# on a fresh runner with an isolated Hub. Live hardware checks are explicit manual runs.
#
#   source e2e/lib.sh; parse "$@"
#   --out DIR             where records, outputs and logs go
#   --engine FILE|V      a candidate `cozy` (a dev build, or an exact release version): it becomes this computer's
#                         cozy and its machine
#   --strassen TAG|PATH   an optional Strassen sidecar bundle or signed release tag for the local machine
#   --pod-engine FILE|V  the Linux Engine a rental takes first, as a release's image carries it (release suite)
#   --packages DIR        a packages checkout: its package directories run instead of the published releases
#   --published           the imports suite loads published releases, not the packages checkout
#   --key FILE            sign in with this device key (`cozy login --key`; release suite)
#   --sku SKU             what the release suite rents (default: the catalog's cheapest GPU)
#   --max-hourly USD      the release suite rents nothing dearer an hour (default 1.00: a scarce hour may quote only an A40 at $0.99)
#   --max-usd USD         the release suite stops, ending its rental, once its GPU time would cost more (default 0.80: 48 min at --max-hourly, so a slow host's first package install finishes)
#   --quote               the release suite stops at the rental's quote: nothing is rented ($0 pre-flight)
#   --rent-wait SECONDS   the release suite gives up on a rent with no machine ready in this long (default 1200), and ends its order
#   --rent-lock FILE      the release suite holds this flock only while it orders, until its Hub accepts (by hand, beside other renters)
#   --publication-log FILE isolated publication proof to combine with live release coverage
#   --installed           this computer's cozy as it is, signed in: no installer (the release suite by hand)
#   --release DIR         a cozy release's files (cozy-publish.yaml's artifacts, a dry run's too): its own installer
#                         installs cozy from DIR, served on loopback, in place of tensorhub.com's (the candidate)
#   --shard S             one part of the suite, on its own runner (cli: a name; imports: K/N, every Nth package)
#   --model               the cli suite's real inference on the CPU too (BiRefNet's forward pass; ci/affected's `model`)
#
# Installed by the suite, cozy reaches the selected Hub through e2e/hubcheck (config.toml's hub_url and $COZY_HUB_URL),
# which holds every request and response to the API document the Hub serves; `finish` fails on any mismatch.

set -euo pipefail
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$E2E/test-hub.sh"
OUT='' CAND_COZY='' CAND_STRASSEN='' POD_ENGINE='' CAND_TFS='' CAND_RT='' PACKAGES='' PUBLISHED='' KEY='' SKU='' INSTALLED='' SHARD='' MODEL='' RELEASE='' MAX_HOURLY=1.00 MAX_USD=0.80 QUOTE='' RENT_WAIT=1200 RENT_LOCK='' PUBLICATION_LOG=''
COZY=$HOME/.local/bin/cozy
[ "${RUNNER_OS:-}" != Windows ] || COZY=$HOME/.local/bin/cozy.exe
# Whether this OS runs models on its own machine, `local` (platform::Os::local_inference): Linux. macOS and Windows
# run on rented Linux GPUs, and every verb that would use `local` refuses `local_unavailable`.
LOCAL=1
[ "${RUNNER_OS:-Linux}" = Linux ] || LOCAL=''

parse() {
  # Check before installation, sign-in or even a read through a default production profile.
  require_ci_test_hub || return $?
  while [ $# -gt 0 ]; do
    case $1 in
      --out) OUT=$2 ;;
      --engine) CAND_COZY=$2 ;;
      --strassen) CAND_STRASSEN=$2 ;;
      --pod-engine) POD_ENGINE=$2 ;;
      --tensorfs|--runtime)
        echo "error: $1 is retired (Python runtime/tensorfs flags removed in #4730); use --engine or --strassen instead" >&2
        exit 2 ;;
      --packages) PACKAGES=$2 ;;
      --published) PUBLISHED=1; shift; continue ;;
      --key) KEY=$2 ;;
      --sku) SKU=$2 ;;
      --max-hourly) MAX_HOURLY=$2 ;;
      --max-usd) MAX_USD=$2 ;;
      --quote) QUOTE=1; shift; continue ;;
      --rent-wait) RENT_WAIT=$2 ;;
      --rent-lock) RENT_LOCK=$2 ;;
      --publication-log) PUBLICATION_LOG=$2 ;;
      --installed) INSTALLED=1; shift; continue ;;
      # `<shard>@<n>`: a dispatch's nth repeat of a shard, its own job and artifact (a race's cell run again).
      --shard) SHARD=${2%@*} ;;
      --model) MODEL=1; shift; continue ;;
      --release) RELEASE=$(cd "$2" && pwd) ;;
      *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift 2
  done
  [ -n "$OUT" ] || { echo "--out is required" >&2; exit 2; }
  # By hand (--installed), a --engine file is the CLI as it is: nothing is installed over this computer's cozy.
  [ -z "$INSTALLED" ] || [ ! -f "$CAND_COZY" ] || { COZY=$CAND_COZY; CAND_COZY=''; }
  mkdir -p "$OUT"
  OUT=$(cd "$OUT" && pwd)
  # Made up, and here so each published run watchs its scrub ran (e2e/publish): in its log and this file it reads `Bearer [scrubbed]`.
  echo 'scrub canary: authorization: Bearer 0000-made-up-0000' | tee "$OUT/canary.err"
}

step() { echo "::endgroup::"; echo "::group::$*"; }
# fail: the suite cannot go on. check: a failure the suite records and goes past, so one run reports
# every broken step; `finish` exits non-zero when any was recorded.
fail() { check "$@"; exit 1; }
# A failure can span lines, and a check can run in a subshell: failures.count has one line per check.
check() { echo "::error::$*"; echo "$*" >> "$OUT/failures.txt"; echo >> "$OUT/failures.count"; }
# run_parts PART...: a suite's parts in turn. A shell error in a part (an arithmetic or substitution error, `$(( 0 0 ))`) makes bash
# drop the rest of the top-level command that called this and go on at the next line, past `set -e`, so that part's later checks and
# every part after it never run: `running` keeps the part's name, and `finish` fails the run rather than passing it (cl-1079).
running=''
run_parts() { local part; for part in "$@"; do running=$part; "$part"; done; running=''; }
finish() {
  [ -z "$running" ] || check "$running ended on a shell error (the line above names it): its later checks and every part after it didn't run"
  hub_checked
  echo "::endgroup::"
  [ -s "$OUT/failures.txt" ] || { echo "$1: passed"; return 0; }
  echo "$1: $(wc -l < "$OUT/failures.count") failure(s):"; cat "$OUT/failures.txt"; exit 1
}
# Every call is logged for e2e/coverage.py: its words \x1f-separated, each call ended by \x1e.
cozy() { printf '%s\x1f' "$@" >> "$OUT/argv.log"; printf '\x1e' >> "$OUT/argv.log"; "$COZY" "$@"; }
# The coverage guard (e2e/coverage.py check) over this run's calls, for the tiers it ran.
# A failure is coverage.py's own line, naming each command and flag at fault.
coverage() {
  local extra=() said why
  [ -z "${PUBLICATION_LOG:-}" ] || extra=(--log "$PUBLICATION_LOG")
  said=$(uv run -q --no-project python -I "$E2E/coverage.py" check "$1" "$E2E/coverage.toml" --tiers "$2" --log "$OUT/argv.log" "${extra[@]}" \
    --source "$E2E/../crates/cli/src" 2>&1) && { printf '%s\n' "$said"; return 0; }
  printf '%s\n' "$said" | grep -v '^::error::' || true
  why=$(printf '%s\n' "$said" | sed -n 's/^::error:://p' | tail -1)
  check "${why:-coverage: e2e/coverage.py failed: $(printf '%s' "$said" | tail -c 300)}"
}

# The install line from the README, as a person pastes it. With --release, that release's own installer then installs
# over it while its Calcifer runs, reading the archives from a loopback server (COZY_DOWNLOAD_URL, which `cozy update`
# reads too), and `cozy doctor` restarts Calcifer on it.
install_cozy() {
  local want ps=powershell ci=${CI:-}${GITHUB_ACTIONS:-}
  if [ -n "$ci" ] && [ -z "$RELEASE" ] && [ ! -f "$CAND_COZY" ]; then
    echo "CI installation requires local --release archives or a --engine file." >&2
    return 2
  fi
  hub_check
  # Windows PowerShell under the runner's x64 shell says X64 on an Arm64 runner; PowerShell 7 says Arm64, as Windows
  # PowerShell does in a person's own terminal on Windows 11.
  [ "${RUNNER_ARCH:-}" != ARM64 ] || ps=pwsh
  if [ -n "$ci" ]; then
    echo "Installing the supplied local candidate for isolated CI."
    export PATH="$(dirname "$COZY"):$PATH"
  elif [ "$RUNNER_OS" = Windows ]; then
    $ps -NoProfile -ExecutionPolicy Bypass -c 'irm https://tensorhub.com/install.ps1 | iex' || fail "the installer failed"
    [ -x "$COZY" ] || [ ! -x "$HOME/.cozy/bin/cozy.exe" ] || COZY=$HOME/.cozy/bin/cozy.exe
    found=$(powershell -NoProfile -c '[Environment]::GetEnvironmentVariable("Path", "User")' | tr ';' '\n' | tr -d '\r' | grep -Fix "$(cygpath -w "$(dirname "$COZY")")" || true)
    [ -n "$found" ] || fail "the user's PATH does not hold $(dirname "$COZY")"
  else
    curl -LsSf --retry 3 --retry-all-errors https://tensorhub.com/install.sh | sh || fail "the installer failed"
    found=$(env -i HOME="$HOME" PATH=/usr/bin:/bin sh -lc 'command -v cozy' || true)
    if [ "$found" = "$HOME/.local/bin/cozy" ] || [ "$found" = "$HOME/.cozy/bin/cozy" ]; then
      COZY=$found
    else
      fail "a login shell finds '$found', not $COZY"
    fi
  fi
  [ -n "$ci" ] || cozy --version
  # A source candidate's cozy goes in place of the released one.
  if [ -f "$CAND_COZY" ]; then
    install_candidate_binary
    want=$("$CAND_COZY" --version) || fail "the candidate cozy does not start"
    [ "$(cozy --version)" = "$want" ] || fail "the native candidate install reports the wrong version"
  fi
  [ -n "$RELEASE" ] || return 0
  serve_release
  if [ -x "$COZY" ]; then
    cozy --json machine ls > /dev/null || check "the installed cozy's Calcifer did not start"
  fi
  want="cozy $(sed -n 's/^APP_VERSION="\(.*\)"$/\1/p' "$RELEASE/cozy-installer.sh")"
  if [ "$RUNNER_OS" = Windows ]; then
    $ps -NoProfile -ExecutionPolicy Bypass -c "& '$(cygpath -w "$RELEASE")\cozy-installer.ps1'" || fail "the release's installer failed over a running cozy"
    [ ! -x "$HOME/.local/bin/cozy.exe" ] || COZY=$HOME/.local/bin/cozy.exe
  else
    sh "$RELEASE/cozy-installer.sh" || fail "the release's installer failed over a running cozy"
    [ ! -x "$HOME/.local/bin/cozy" ] || COZY=$HOME/.local/bin/cozy
  fi
  export PATH="$(dirname "$COZY"):$PATH"
  [ "$(cozy --version)" = "$want" ] || fail "cozy is $(cozy --version) after the release's installer, not $want"
  native
  cozy --json doctor > "$OUT/doctor-release.json" || check "cozy doctor is not healthy after the release's installer"
  grep -q "cozy ${want#cozy }," "$OUT/doctor-release.json" || check "Calcifer is not the release's ${want#cozy } after cozy doctor"
}

# hubcheck between cozy and tensorhub.com, before the installer starts Calcifer: every cozy process (the CLI, Calcifer,
# the machine) reads config.toml's hub_url, and scripts that call the Hub themselves read $COZY_HUB_URL.
HUB_CHECK='' HUB_CHECK_UPSTREAM=''
# hubcheck_on <listen>: hubcheck in the background ($HUB_CHECK), printing its address; each start adds to $OUT's record.
hubcheck_on() {
  local exe=''
  [ "${RUNNER_OS:-}" != Windows ] || exe=.exe
  "${RUNNER_TEMP:-$OUT}/hubcheck$exe" --hub "${HUB_CHECK_UPSTREAM:?}" --out "$OUT" --listen "$1" \
    --keep 'POST /v1/run-reports,POST /v1/rental-quotes' 2>> "$OUT/hubcheck.log" &
  HUB_CHECK=$!
}
# hub_check_again <addr>: hubcheck at the address cozy knows again, after a cell stopped it: what follows is checked and kept as before.
hub_check_again() {
  hubcheck_on "$1" > /dev/null
  for _ in $(seq 30); do curl -sS -m 5 -o /dev/null "http://$1/openapi.yaml" 2> /dev/null && break; sleep 1; done
}
# A free loopback port below Linux's default ephemeral range (32768..60999), so an origin declared before
# its server starts (E2E_REDIRECT) isn't taken later by a kernel-assigned client or listener port.
free_local_port() {
  local py=python3
  command -v python3 > /dev/null || py=python
  if command -v "$py" > /dev/null; then
    "$py" -I - <<'PY' && return 0
import random, socket, sys
hi = 32000
try:
    lo = int(open("/proc/sys/net/ipv4/ip_local_port_range").read().split()[0])
    if 20001 < lo < hi:
        hi = lo
except OSError:
    pass
for port in random.sample(range(20000, hi), min(64, hi - 20000)):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            continue
        sys.stdout.buffer.write(f"{port}\n".encode())
        sys.exit(0)
sys.exit(1)
PY
  fi
  echo $((20000 + RANDOM % 12000))
}

hub_check() {
  local exe='' addr='' hub=${COZY_HUB_URL:-https://tensorhub.com}
  require_ci_test_hub "$hub" || return $?
  HUB_CHECK_UPSTREAM=$hub
  [ "${RUNNER_OS:-}" != Windows ] || exe=.exe
  go build -C "$E2E/hubcheck" -o "${RUNNER_TEMP:-$OUT}/hubcheck$exe" . || fail "e2e/hubcheck does not build"
  hubcheck_on 127.0.0.1:0 > "$OUT/hubcheck.addr"
  for _ in $(seq 60); do
    addr=$(head -1 "$OUT/hubcheck.addr" 2> /dev/null) && [ -n "$addr" ] && break
    kill -0 "$HUB_CHECK" 2> /dev/null || break
    sleep 1
  done
  [ -n "$addr" ] || fail "hubcheck did not start: $(cat "$OUT/hubcheck.log")"
  # The Hub behind it, its ingress and store, the egress cell's redirector (E2E_REDIRECT) and the commands cell's other Hub
  # (http://127.0.0.1:9, where none listens) are declared local: no other loopback or private address is fetched.
  E2E_REDIRECT=http://127.0.0.1:$(free_local_port)
  export E2E_REDIRECT COZY_LOCAL_ORIGINS=$hub${COZY_LOCAL_ORIGINS:+,$COZY_LOCAL_ORIGINS},$E2E_REDIRECT,http://127.0.0.1:9
  mkdir -p ~/.cozy && printf 'hub_url = "http://%s"\nlocal_origins = "%s"\n' "$addr" "$COZY_LOCAL_ORIGINS" >> ~/.cozy/config.toml
  export COZY_HUB_URL=http://$addr
  echo "cozy reaches $hub through hubcheck at $addr"
}
# sign_in <key>: `cozy login --key`. A key names the Hub it was made for (tensorhub.com) and cozy refuses it for any
# other: through hubcheck, a copy naming hubcheck's address (outside $OUT, which is uploaded) signs in, then goes.
sign_in() {
  local copy code=0
  [ -n "$HUB_CHECK" ] || { cozy --json login --key "$1"; return; }
  copy=${RUNNER_TEMP:-$(dirname "$OUT")}/key-hubcheck.json
  (umask 077; jq --arg hub "$COZY_HUB_URL" '.hub = $hub' "$1" > "$copy") && cozy --json login --key "$copy" || code=$?
  rm -f "$copy"
  return $code
}
# Each mismatch hubcheck recorded is a failure (one line per kind, with its count).
hub_checked() {
  [ -n "$HUB_CHECK" ] || return 0
  kill "$HUB_CHECK" 2> /dev/null || true
  HUB_CHECK=''
  echo "the Hub's operations called: $(jq -c . "$OUT/hub-calls.json" 2> /dev/null)"
  local found
  found=$(cat "$OUT/hub-mismatches.jsonl" 2> /dev/null || true)
  [ -n "$found" ] || return 0
  jq -r '"\(.side) \(.method) \(.route // .path) \(.status // "") \(.field // ""): \(.message)"' <<< "$found" \
    | sort | uniq -c | while read -r n what; do check "the Hub's API document, ${n}x: $what"; done
}

# The installed cozy is this runner's own architecture, never one it emulates: on Windows its PE machine field.
native() {
  local pe machine want=8664 arch='x86[-_]64'
  if [ "$RUNNER_OS" != Windows ]; then
    [ "${RUNNER_ARCH:-}" != ARM64 ] || arch='arm64|aarch64'
    file "$COZY" | tee "$OUT/cozy-file.txt" | grep -Eqi "$arch" || check "the installed cozy is not this runner's $RUNNER_ARCH: $(cat "$OUT/cozy-file.txt")"
    return
  fi
  pe=$(od -An -tu4 -j60 -N4 "$COZY" | tr -d ' ')
  machine=$(od -An -tx2 -j$((pe + 4)) -N2 "$COZY" | tr -d ' ')
  [ "${RUNNER_ARCH:-}" != ARM64 ] || want=aa64
  echo "cozy.exe: PE machine $machine"
  [ "$machine" = "$want" ] || check "the installed cozy.exe is PE machine $machine, not this runner's $want ($RUNNER_ARCH)"
}

# --release's files on a loopback port for the suite's life, as COZY_DOWNLOAD_URL.
serve_release() {
  local port=$(free_local_port) py=python3
  command -v python3 > /dev/null || py=python
  (cd "$RELEASE" && exec "$py" -m http.server "$port" --bind 127.0.0.1 > "$OUT/release-server.log" 2>&1) &
  export COZY_DOWNLOAD_URL=http://127.0.0.1:$port
  for _ in $(seq 30); do curl -fsS -o /dev/null "$COZY_DOWNLOAD_URL/cozy-installer.sh" && return 0; sleep 1; done
  fail "the release's files are not served at $COZY_DOWNLOAD_URL"
}

# A user service manager, as a desktop login has: the runner's user lingers, with its bus.
user_services() {
  [ "$RUNNER_OS" = Linux ] || return 0
  sudo loginctl enable-linger "$(id -un)"
  export XDG_RUNTIME_DIR=/run/user/$(id -u)
  until [ -S "$XDG_RUNTIME_DIR/bus" ]; do sleep 1; done
  export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
}

# Candidates go on through `cozy machine update local`, the path a person takes: a dev build's file, or an exact
# release version (a prerelease's too) the machine fetches and verifies. For local candidate paths, temporarily enable
# top-level `dev = true` in `~/.cozy/config.toml` (xs-248 / cl-1393) and restore the prior config immediately afterward
# so containment and web shards still observe a non-dev user home.
CAND_RUNTIME=''
candidates() {
  local want cfg had_cfg='' added_dev=''
  [ -n "$LOCAL" ] || { candidate_cozy; return; }
  [ -n "$CAND_COZY$CAND_STRASSEN" ] || return 0
  cfg="${COZY_HOME:-$HOME/.cozy}/config.toml"
  if { [ -n "$CAND_COZY" ] && [ -f "$CAND_COZY" ]; } || { [ -n "$CAND_STRASSEN" ] && [ -e "$CAND_STRASSEN" ]; }; then
    if ! grep -qxE '[[:space:]]*dev[[:space:]]*=[[:space:]]*true[[:space:]]*' "$cfg" 2>/dev/null; then
      [ ! -f "$cfg" ] || had_cfg=$(cat "$cfg")
      mkdir -p "${cfg%/*}" && { echo 'dev = true'; [ -z "$had_cfg" ] || grep -vE '^[[:space:]]*dev[[:space:]]*=' <<< "$had_cfg" || true; } > "$cfg.new" && mv "$cfg.new" "$cfg"
      added_dev=1
    fi
  fi
  if [ -n "$CAND_COZY" ]; then
    cozy --json machine update local --engine "$CAND_COZY" -y | tee "$OUT/update-engine.json" || {
      [ -z "$added_dev" ] || { [ -n "$had_cfg" ] && printf '%s\n' "$had_cfg" > "$cfg" || rm -f "$cfg"; }
      fail "cozy machine update local refused Engine $CAND_COZY"
    }
    if [ -f "$CAND_COZY" ]; then want=$("$CAND_COZY" --version); else want="cozy ${CAND_COZY#v}"; fi
    [ "$(cozy --version)" = "$want" ] || fail "cozy is $(cozy --version), not the candidate $want"
    # The installer's Calcifer keeps running an older cozy until restarted (`cozy update` does that for
    # a person): `cozy doctor` finds it and restarts it on the candidate.
    cozy --json doctor > "$OUT/doctor-candidate.json" || check "cozy doctor is not healthy after the candidates"
    grep -q "cozy ${want#cozy }," "$OUT/doctor-candidate.json" || check "Calcifer is not the candidate ${want#cozy }"
  fi
  if [ -n "$CAND_STRASSEN" ]; then
    cozy --json machine update local --strassen "$CAND_STRASSEN" -y | tee "$OUT/update.json" || {
      [ -z "$added_dev" ] || { [ -n "$had_cfg" ] && printf '%s\n' "$had_cfg" > "$cfg" || rm -f "$cfg"; }
      fail "cozy machine update local refused Strassen $CAND_STRASSEN"
    }
  fi
  if [ -n "$added_dev" ]; then
    if [ -n "$had_cfg" ]; then printf '%s\n' "$had_cfg" > "$cfg"; else rm -f "$cfg"; fi
  fi
  machine_ready
}

install_candidate_binary() {
  local dir
  dir=$(dirname "$COZY")
  mkdir -p "$dir"
  if [ "${RUNNER_OS:-}" = Windows ] && [ -f "$COZY" ]; then
    mv -f "$COZY" "$dir/.cozy-replaced-$RANDOM.exe"
  fi
  cp "$CAND_COZY" "$COZY.new" && chmod +x "$COZY.new" && mv -f "$COZY.new" "$COZY" || fail "installing the candidate cozy failed"
}

# Where this OS runs no models itself there is no machine to take candidates: a candidate cozy is this computer's, as
# `cozy update` puts one in place (an exact release version is that verb itself), a dev build's file swapped in as it
# swaps (renamed over; a running cozy.exe is set aside), and `cozy doctor` restarts Calcifer on it.
candidate_cozy() {
  local want
  [ -n "$CAND_COZY" ] || return 0
  if [ -f "$CAND_COZY" ]; then
    install_candidate_binary
    want=$("$CAND_COZY" --version) || fail "the candidate cozy does not start"
  else
    want="cozy ${CAND_COZY#v}"
    cozy --json update "${CAND_COZY#v}" > "$OUT/update-candidate.json" || fail "cozy update ${CAND_COZY#v} failed: $(head -c 300 "$OUT/update-candidate.json")"
  fi
  [ "$(cozy --version)" = "$want" ] || fail "cozy is $(cozy --version), not the candidate $want"
  cozy --json doctor > "$OUT/doctor-candidate.json" || check "cozy doctor is not healthy after the candidate"
  grep -q "cozy ${want#cozy }," "$OUT/doctor-candidate.json" || check "Calcifer is not the candidate ${want#cozy }"
}

# Calcifer's active holder record ($XDG_RUNTIME_DIR/cozy, ~/.cozy/run, or legacy ~/.cozy/calcifer).
calcifer_holder_path() {
  local p
  if [ -n "${COZY_HOME:-}" ]; then
    for p in "$COZY_HOME/run/calcifer.lock.holder" "$COZY_HOME/calcifer/calcifer.lock.holder"; do
      [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
    done
    printf '%s\n' "$COZY_HOME/run/calcifer.lock.holder"
    return 0
  fi
  for p in \
    "${XDG_RUNTIME_DIR:+$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder}" \
    "$HOME/.cozy/run/calcifer.lock.holder" \
    "$HOME/.cozy/calcifer/calcifer.lock.holder"; do
    [ -n "$p" ] && [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
  done
  if [ -n "${XDG_RUNTIME_DIR:-}" ] && [ -d "$XDG_RUNTIME_DIR" ]; then
    printf '%s\n' "$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder"
  else
    printf '%s\n' "$HOME/.cozy/run/calcifer.lock.holder"
  fi
}

# Calcifer's closed health log ($XDG_CACHE_HOME/cozy/logs/health.log, ~/.cache/cozy/logs/health.log,
# ~/Library/Caches/cozy/logs/health.log, ~/.cozy/cache/logs/health.log, or legacy ~/.cozy/calcifer/health.log).
calcifer_health_path() {
  local p
  if [ -n "${COZY_HOME:-}" ]; then
    for p in "$COZY_HOME/cache/logs/health.log" "$COZY_HOME/calcifer/health.log"; do
      [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
    done
    printf '%s\n' "$COZY_HOME/cache/logs/health.log"
    return 0
  fi
  for p in \
    "${XDG_CACHE_HOME:+$XDG_CACHE_HOME/cozy/logs/health.log}" \
    "$HOME/.cache/cozy/logs/health.log" \
    "$HOME/Library/Caches/cozy/logs/health.log" \
    "$HOME/.cozy/cache/logs/health.log" \
    "$HOME/.cozy/calcifer/health.log"; do
    [ -n "$p" ] && [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
  done
  printf '%s\n' "${XDG_CACHE_HOME:-$HOME/.cache}/cozy/logs/health.log"
}

# Calcifer's test diagnostics log ($XDG_CACHE_HOME/cozy/logs/diagnostics.log, ~/.cache/cozy/logs/diagnostics.log,
# ~/Library/Caches/cozy/logs/diagnostics.log, ~/.cozy/cache/logs/diagnostics.log, or legacy ~/.cozy/calcifer/diagnostics.log).
calcifer_diagnostics_path() {
  local p
  if [ -n "${COZY_HOME:-}" ]; then
    for p in "$COZY_HOME/cache/logs/diagnostics.log" "$COZY_HOME/calcifer/diagnostics.log"; do
      [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
    done
    printf '%s\n' "$COZY_HOME/cache/logs/diagnostics.log"
    return 0
  fi
  for p in \
    "${XDG_CACHE_HOME:+$XDG_CACHE_HOME/cozy/logs/diagnostics.log}" \
    "$HOME/.cache/cozy/logs/diagnostics.log" \
    "$HOME/Library/Caches/cozy/logs/diagnostics.log" \
    "$HOME/.cozy/cache/logs/diagnostics.log" \
    "$HOME/.cozy/calcifer/diagnostics.log"; do
    [ -n "$p" ] && [ -e "$p" ] && { printf '%s\n' "$p"; return 0; }
  done
  printf '%s\n' "${XDG_CACHE_HOME:-$HOME/.cache}/cozy/logs/diagnostics.log"
}

# The controller's process belongs to its holder record; project status reports assets.
calcifer_pid() {
  cozy --json machine ls > /dev/null || return
  jq -er .pid "$(calcifer_holder_path)"
}

# Calcifer stuck: its process stopped (SIGSTOP), so it answers nothing and makes no progress. `cozy doctor`
# must say so, end it and start another, and the next run must go. Windows cannot stop a process this way.
calcifer_stuck() {
  [ "$RUNNER_OS" != Windows ] || return 0
  local pid
  pid=$(grep -o '"pid": *[0-9]*' "$(calcifer_holder_path)" 2> /dev/null | grep -o '[0-9]*$')
  [ -n "$pid" ] || pid=$(calcifer_pid)
  [ -n "$pid" ] || { check "no Calcifer pid to stop"; return 1; }
  kill -STOP "$pid" || { check "SIGSTOP $pid failed"; return 1; }
  cozy --json doctor > "$OUT/doctor-stuck.json" || check "cozy doctor did not fix a stuck Calcifer"
  [ "$RUNNER_OS" != Linux ] || journalctl --user -u cozy-calcifer.service -n 120 --no-pager > "$OUT/calcifer-journal.txt" 2>&1 || true
  grep -q '"fixed": *"restarted' "$OUT/doctor-stuck.json" || check "cozy doctor did not restart the stuck Calcifer"
  local stat; stat=$(ps -o stat= -p "$pid" 2> /dev/null || true)
  # Gone, or a zombie its service manager has yet to reap.
  [ -z "$stat" ] || [ "${stat#Z}" != "$stat" ] || check "the stuck Calcifer $pid still runs ($stat)"
}

# Calcifer stopped while the machine it started runs on (run 40071937261: the next Calcifer could not take
# the home until that machine idled out, 15 min). `cozy doctor` must recover at once: name what holds
# Calcifer's lock, end it, start Calcifer, and the next run must go.
calcifer_orphaned() {
  [ "$RUNNER_OS" != Windows ] || return 0
  local pid began
  machine_ready
  pid=$(grep -o '"pid": *[0-9]*' "$(calcifer_holder_path)" 2> /dev/null | grep -o '[0-9]*$')
  [ -n "$pid" ] || { check "no Calcifer pid to stop"; return 1; }
  kill -TERM "$pid" || { check "SIGTERM $pid failed"; return 1; }
  for _ in $(seq 60); do kill -0 "$pid" 2> /dev/null || break; sleep 1; done
  ls -l /proc/*/fd 2> /dev/null | grep -c calcifer.lock > "$OUT/orphan-fds.txt" || true
  began=$(date +%s)
  "$COZY" --json doctor > "$OUT/doctor-orphaned.json" || check "cozy doctor did not recover Calcifer after an orphaned machine ($(( $(date +%s) - began )) s)"
  [ $(( $(date +%s) - began )) -lt 120 ] || check "cozy doctor took $(( $(date +%s) - began )) s to recover Calcifer"
  grep -o '"fixed": *"[^"]*"' "$OUT/doctor-orphaned.json" || true
}

# Removing cozy as the README's "Remove cozy" says, for this OS: nothing of cozy is left.
remove_cozy() {
  # The executable must start argv; a parent fixture names it as an argument.
  local process_pattern="^$COZY([[:space:]]|$)"
  case $RUNNER_OS in
    Linux)
      systemctl --user disable --now cozy-calcifer > "$OUT/remove.log" 2>&1 || true
      pkill -f "$process_pattern" || true; sleep 2
      rm -rf ~/.local/bin/cozy ~/.cozy ~/.cache/cozy "${XDG_RUNTIME_DIR:+$XDG_RUNTIME_DIR/cozy}" ~/.config/cozy ~/.local/share/bash-completion/completions/cozy ~/.config/fish/completions/cozy.fish ;;
    macOS)
      launchctl bootout "gui/$(id -u)/com.cozy-creator.calcifer" > "$OUT/remove.log" 2>&1 || true
      pkill -f "$process_pattern" || true; sleep 2
      rm -rf ~/.local/bin/cozy ~/.cozy ~/Library/Caches/cozy ~/.config/cozy ~/Library/LaunchAgents/com.cozy-creator.*.plist ;;
    Windows)
      powershell -NoProfile -c 'Remove-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\Run cozy-calcifer -ErrorAction SilentlyContinue; Get-Process cozy -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 2; Remove-Item -Recurse -Force ~\.local\bin\cozy.exe, ~\.cozy, $env:LOCALAPPDATA\cozy -ErrorAction SilentlyContinue; $path = ([Environment]::GetEnvironmentVariable("Path", "User") -split ";") -ne "$HOME\.local\bin" -ne "$HOME\.cozy\bin"; [Environment]::SetEnvironmentVariable("Path", $path -join ";", "User")' > "$OUT/remove.log" 2>&1 || true ;;
  esac
  [ ! -e "$COZY" ] || check "removing cozy left $COZY"
  [ ! -e "$HOME/.cozy" ] || check "removing cozy left ~/.cozy"
  ! pgrep -f "$process_pattern" > /dev/null 2>&1 || check "a cozy process still runs after removal"
}

# The local machine ends, as its idle exit ends it: the holder of its root's lock. The next use starts it.
machine_stop() {
  local holder pid
  holder=$(find "$HOME/.cozy/machine" -name agent.lock.holder 2> /dev/null | head -1)
  find "$HOME/.cozy/machine" -name 'agent.lock*' > "$OUT/locks.txt" 2>&1 || true
  [ -n "$holder" ] || return 1
  cp "$holder" "$OUT/agent.lock.holder"
  pid=$(grep -o '"pid": *[0-9]*' "$holder" | grep -o '[0-9]*$') || return 1
  if [ "$RUNNER_OS" = Windows ]; then taskkill //F //T //PID "$pid"; else kill "$pid"; fi
  # Gone, or a zombie its parent has not reaped yet (kill -0 still finds one).
  for _ in $(seq 60); do
    if [ "$RUNNER_OS" = Windows ]; then kill -0 "$pid" 2> /dev/null || return 0
    else case $(ps -o stat= -p "$pid" 2> /dev/null || true) in '' | Z*) return 0 ;; esac; fi
    sleep 1
  done
  ps -o pid,stat,args -p "$pid" > "$OUT/stop.txt" 2>&1 || true
  return 1
}

# The process holding the local machine's root (on Windows its service, whose parent is Engine's own).
machine_pid() { grep -o '"pid": *[0-9]*' "$HOME/.cozy/machine/var/lib/cozy/machine/agent.lock.holder" | grep -o '[0-9]*$'; }
parent_of() {
  if [ "$RUNNER_OS" = Windows ]; then
    powershell -NoProfile -c "(Get-CimInstance Win32_Process -Filter 'ProcessId=$1').ParentProcessId" | tr -d '\r '
  else
    ps -o ppid= -p "$1" | tr -d ' '
  fi
}
# Whether process $1 is gone, a zombie not: one answers kill -0 until its parent reaps it.
gone() {
  if [ "$RUNNER_OS" = Windows ]; then ! tasklist //FI "PID eq $1" | grep -q " $1 "; else ! kill -0 "$1" 2>/dev/null; fi
}

# cl-646 / xs-229: local runs in-process inside Calcifer (`machine_pid == calcifer_pid`). Stopping Calcifer
# cleanly tears down the in-process engine and releases `agent.lock` with no zombie left behind, and the next
# `machine show local` boots a fresh Calcifer + in-process engine. If a standalone engine was holding the root,
# it is ended first so Calcifer hosts local in-process.
machine_reaped() {
  local calcifer pid top='' i
  calcifer=$(calcifer_pid)
  for i in 1 2 3; do
    machine_ready
    pid=$(machine_pid) || { check "no process holds the local machine's root"; return; }
    [ "$pid" = "$calcifer" ] && break
    top=$pid
    [ "$RUNNER_OS" != Windows ] || top=$(parent_of "$pid")
    echo "the local machine (pid $top) is standalone, not in-process Calcifer ($calcifer): ending it"
    machine_stop || true
    calcifer=$(calcifer_pid)
  done
  [ "$pid" = "$calcifer" ] || { check "Calcifer (pid $calcifer) did not host the local machine in-process (holder pid $pid)"; return; }
  if [ "$RUNNER_OS" = Windows ]; then taskkill //F //T //PID "$calcifer"; else kill "$calcifer"; fi
  for i in $(seq 30); do gone "$calcifer" && break; sleep 1; done
  gone "$calcifer" || check "Calcifer + in-process local engine (pid $calcifer) stayed alive after stop: state $(ps -o stat= -p "$calcifer" 2>/dev/null)"
  machine_ready
  [ "$(machine_pid)" != "$pid" ] || check "the next machine show local did not start a fresh Calcifer + in-process engine"
  echo "Calcifer + in-process local engine (pid $pid) stopped cleanly; the next one is pid $(machine_pid)"
}

# cl-646: when a standalone `cozy machine serve` holds the local root, a Calcifer that stops (SIGTERM or SIGKILL)
# leaves that standalone machine running and the next Calcifer adopts it at once with the same PID.
calcifer_restart_adopts() {
  local pid how calcifer began took standalone='' ready="$HOME/.cozy/machine/var/lib/cozy/engine/api-ready.json"
  machine_stop || true
  rm -f "$ready"
  cozy machine serve > "$OUT/adopts-standalone.log" 2>&1 < /dev/null &
  standalone=$!
  for _ in $(seq 60); do
    [ -f "$ready" ] && break
    kill -0 "$standalone" 2>/dev/null || break
    sleep 0.5
  done
  machine_ready
  pid=$(machine_pid) || { kill "$standalone" 2>/dev/null || true; rm -f "$ready"; check "no process holds the local machine's root"; return; }
  for how in term kill; do
    [ $how = kill ] || [ "$RUNNER_OS" != Windows ] || continue
    calcifer=$(calcifer_pid)
    case $how in
      term) kill -TERM "$calcifer" ;;
      kill) if [ "$RUNNER_OS" = Windows ]; then taskkill //F //PID "$calcifer"; else kill -9 "$calcifer"; fi ;;
    esac
    for _ in $(seq 30); do gone "$calcifer" && break; sleep 1; done
    began=$(date +%s)
    cozy --json machine show local > "$OUT/adopted-$how.json" 2>&1 || check "after $how: cozy machine show local failed"
    took=$(($(date +%s) - began))
    [ "$took" -le 30 ] || check "after $how: the next cozy command took ${took}s"
    [ "$(machine_pid)" = "$pid" ] || check "after $how: Calcifer started another machine, not adopting pid $pid"
    echo "after $how: the next Calcifer answered in ${took}s with the same standalone machine (pid $pid)"
  done
  # Return to Calcifer's default in-process local engine for subsequent steps.
  machine_stop || true
  kill "$standalone" 2>/dev/null || true
  wait "$standalone" 2>/dev/null || true
  rm -f "$ready"
}

# cl-646: an idle executor that is killed leaves Engine's pool and is reaped at once: gone from ps within a
# second, never left a zombie until the next call. Linux and macOS (Windows has no zombies).
executor_reaped() {
  [ "$RUNNER_OS" != Windows ] || return 0
  local executor
  executor=$(pgrep -n -f "__cozy_runtime" || true)
  [ -n "$executor" ] || { echo "no idle native executor running; skipping reap check"; return 0; }
  kill -9 "$executor" || { check "SIGKILL $executor failed"; return 1; }
  sleep 1
  if ps -o stat= -p "$executor" > /dev/null 2>&1; then
    check "the killed idle executor (pid $executor) is still in ps a second later: $(ps -o stat= -p "$executor")"
    return 1
  fi
  echo "the killed idle executor (pid $executor) was gone from ps within a second"
}

# The local machine is up and reports itself (`machine show local` starts it); its record lands in
# $OUT/machine.json.
machine_ready() {
  # It starts on `machine show local`, which says its boot; a start that fails is the machine's typed error.
  while cozy --json machine show local > "$OUT/machine.json" 2> "$OUT/machine.err"; do
    grep -q '"state": *"ready"' "$OUT/machine.json" && return 0
    grep -qE '"state": *"(ending|ended)"' "$OUT/machine.json" && break
    sleep 5
  done
  cat "$OUT/machine.json" "$OUT/machine.err" || true
  fail "the local machine did not start: $(grep -o '"message": *"[^"]*"' "$OUT/machine.json" "$OUT/machine.err" | head -1)"
}

# cell <name> <target> [inputs...]: one `cozy run` on local (e2e/run.sh's run_cell), followed to its end. Its
# events go to $OUT/<name>.ndjson, its record (`cozy run watch`) to $OUT/<name>.json, its number to
# $OUT/<name>.number, its outputs in the script's project. A run that does not complete is a recorded failure
# (`check`), unless ALLOW names a code its refusal carries: then $OUT/<name>.refused holds that code. Returns 1
# when the run neither completed nor was refused as allowed.
RUN_CLI=cozy; . "$E2E/run.sh"
cell() {
  local name=$1 target=$2 code=0 n
  shift 2
  run_cell "$OUT" "$name" "$target" "$@" --on local || code=$?
  n=$(cat "$OUT/$name.number")
  if [ "$code" = 0 ]; then
    echo "$name: run $n completed"
    return 0
  fi
  tail -c 3000 "$OUT/$name.ndjson" || true
  tail -c 3000 "$OUT/$name.err" || true
  if [ -n "${ALLOW:-}" ] && grep -q "$ALLOW" "$OUT/$name.ndjson" "$OUT/$name.err"; then
    echo "$ALLOW" > "$OUT/$name.refused"
    echo "$name: run ${n:-none} refused with $ALLOW"
    return 0
  fi
  check "$name: cozy run $target did not complete (run $n $(run_get "$OUT" "$name" .status)): $(run_get "$OUT" "$name" '.reason.message' | head -c 300)$(grep -o '"message": *"[^"]*"' "$OUT/$name.ndjson" | head -1 || true)"
  return 1
}

# The first output file of a cell with this extension (its record's output[].path).
output() { run_output "$OUT" "$1" "$2"; }

# A background removal: the input's geometry, its background white, and its subject kept (a small subject is
# mostly white; an all-white image lost it).
white_background() {
  uv run -q --no-project --with pillow python - "$1" "$2" <<'PY'
import sys
from PIL import Image
image, source = Image.open(sys.argv[1]).convert("RGB"), Image.open(sys.argv[2])
assert image.size == source.size, (image.size, source.size)
white = sum(1 for p in image.getdata() if min(p) > 245) / (image.width * image.height)
print(f"white background {white:.2f}")
assert 0.1 < white < 0.98, white
PY
}

# Every input image the suites send: real photos, each run its own (BiRefNet memoizes a repeated input).
picture() {
  local file=$OUT/inputs/$1
  mkdir -p "$OUT/inputs"
  [ -f "$file" ] || curl -fsSL -o "$file" "https://raw.githubusercontent.com/pytorch/vision/v0.24.0/gallery/assets/$1" \
    || { check "picture $1: not downloaded"; return 1; }
  echo "$file"
}

# The BiRefNet target: the packages checkout's directory, or the published release.
birefnet() {
  if [ -z "$PACKAGES" ]; then echo birefnet/remove_background
  else (cd "$PACKAGES" && printf '%s/birefnet/remove_background\n' "$PWD"); fi
}

echo "::group::start"
