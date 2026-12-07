#!/bin/bash
# Release regression gate (tracker design ci-v2 §3): before every publish of cozy, the Runtime, TensorFS or a
# first-party package. Any FAIL blocks the publish. Runs by hand through the default ~/.cozy, and from
# .github/workflows/release-gate.yaml on a runner signed in with `cozy login --key`.
#   gate.sh <SKU> --suite name,... [--gpus N] [--out DIR] [--establish] [--publish] [--runtime F|URL] [--tensorfs F|URL]
#           [--tensord BIN|URL] [--packages DIR] [--models org/name@version,...] [--only cell,cell] [--before FILE]...
#           [--cells FILE]... [--first pkg,...] [--cli BIN] [--disk GB] [--on MACHINE] [--stall MIN]
#           [--cap MIN] [--group NAME] [--corpus RUN] [--hub prod|isolated] [--skip-unchanged] [--preflight]
# --preflight: the $0 checks alone (the candidates fetch, and the set resolves on the machine it would rent: resolve.py); nothing is
# built or rented.
# --skip-unchanged: a cell whose last PASS on <SKU> in the benchmark ledger asked the same (ledger.py ask: its arguments, files
# by content) of the same cozy, Runtime, TensorFS, attention table, held models and package code is not run; the log and the
# verdict name the row it stands on (ledger.py skip; tracker design/benchmark-ledger.md §4). It pins the scenario, seeds and
# reference picture a gate otherwise draws. The kernels and execution suites always run.
# --hub: in CI, the Hub this gate rents on (e2e/test-hub.sh require_ci_rental_hub): prod, tensorhub.com, or a verified isolated one.
# --on runs on that machine as it is (a dev proof on `local`): no rental, no --before, nothing ended.
# --group: suite bench's group (suites/bench/skus) when it is not <SKU>x<GPUS>: two pods of one SKU split its cells.
# --corpus: suite attention's captured Q/K/V, the release-gate run whose attention-corpus gate made them (its artifact).
# --stall: how long no run on the machine may stand still before the gate calls its cell hung (`hold`; default 15 minutes).
# --cap: the job's hard stop in minutes from the gate's start (the workflow's cap_minutes; 300). A download that can't land
# before it, at the rate it has kept, fails the host as too slow (`hold`), and another host is rented (th-364).
# --suite runs those suites (suites/<name>/: README.md says what each proves and costs); there is no default, the
# release agent chooses. A suite's cells.sh runs once the candidate is on, and its check.py in analyze.py; the baseline
# is gate-<SKU>-<suites>.json.
# A candidate is a release by number (0.43.1: the machine fetches it, as on a pod booted from an older worker image), or a
# URL https://…#sha256=<hex>: fetched here, held by its digest, and sent as a file
# (`cozy machine update --runtime/--tensorfs/--tensord <path>`).
# One FRESH rental. The candidate goes on with $CLI's `machine update`, never the candidate binary's: a cozy of another
# version talking to a shared Calcifer restarts it on a route it lacks. The update fails unless the
# machine then runs it; the set the machine reports is the gate's label. Then each cell runs ONCE (e2e/run.sh)
# with a scenario prompt from scenarios.tsv and fresh seeds. A cell runs the root (first-party) package users get, or
# from source the --packages checkout's dir of it, with the Triton sets its release would ship (that checkout's
# scripts/triton.sh, built while the rental boots): nothing untested is published (Paul 11-13). --models names the held
# private model releases the set uses, which the promotion makes public (candidate.json). A cell another suite ran, or one known-failing.json parks on the SKU (its "cells"), does not run.
# candidate.json records the set the verdict is for (release-gate/verify.sh reads it before a promotion).
# analyze.py holds each cell against the SKU's baseline, gate-<SKU>.json on the `release-gate-baselines`
# release; a SKU with none needs --establish. --publish uploads a PASS as the SKU's new baseline.
set -uo pipefail
# Run from a private copy: editing this file while a gate runs must never change the running gate. It carries when the
# gate began and which host this is: a host too slow for the cap is ended and the copy runs again on the next (`again`).
if [ "${1:-}" != --copy ]; then
  c=$(mktemp "${TMPDIR:-/tmp}/release-gate.XXXXXX.sh"); cp "$0" "$c"
  exec bash "$c" --copy "$(cd "$(dirname "$0")" && pwd)" "$(date +%s)" 1 "$@"
fi
HERE=$2 BEGAN=$3 HOST=$4 BEGUN_IN=$PWD; shift 4; ARGS=("$@")
. "$HERE/machines.sh"
REPO=cozy-creator/cozy-creator TAG=release-gate-baselines
SKU=$1; shift; CAND=() ONLY= EXTRA=() BEFORE=() CLI=cozy DISK=400 OUT= PKGS= ESTABLISH= PUBLISH= MODELS= SUITES= K= CLIP= GPUS= FIRST= ON= STALL=15 STALL_STAGE=30 SEEDS= SCENARIO=
BIN= RW= TW= TD= CAP=300 HOSTS=5 GROUP= CORPUS= HUB_TARGET=isolated SKIP_UNCHANGED= PREFLIGHT=
while [ $# -gt 0 ]; do
  case $1 in
    --establish) ESTABLISH=1; shift; continue;;
    --publish) PUBLISH=1; shift; continue;;
    --skip-unchanged) SKIP_UNCHANGED=1; shift; continue;;
    --preflight) PREFLIGHT=1; shift; continue;;
    --out) OUT=$2;;
    --only) ONLY=",$2,";;
    --cells) EXTRA+=("$2");;
    --before) BEFORE+=("$2");;
    --suite) SUITES=$2;;
    --gpus) GPUS=$2;;
    --first) FIRST=$2;;
    --cli) CLI=$2;;
    --disk) DISK=$2;;
    --on) ON=$2;;
    --group) GROUP=$2;;
    --corpus) CORPUS=$2;;
    --stall) STALL=$2;;
    --cap) CAP=$2;;
    --hub) HUB_TARGET=$2;;
    --packages) PKGS=$(cd "$2" && pwd);;
    --models) MODELS=$2;;
    --runtime|--runtime-wheel) RW=$2;;
    --tensorfs|--tensorfs-wheel) TW=$2;;
    --tensord) TD=$2;;
    --seeds) SEEDS=$2;;
    --scenario) SCENARIO=$2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac; shift 2
done
. "$HERE/../e2e/test-hub.sh"
require_ci_rental_hub "$HUB_TARGET" || exit 2
[ -n "$SUITES" ] || { echo "gate.sh needs --suite: $(ls "$HERE/suites" | paste -sd, -) (release-gate/README.md)" >&2; exit 2; }
for s in ${SUITES//,/ }; do
  [ -f "$HERE/suites/$s/cells.sh" ] || { echo "no suite $s: $(ls "$HERE/suites" | paste -sd, -)" >&2; exit 2; }
done
OUT=${OUT:-$PWD/gate-$SKU-$(date -u +%Y%m%dT%H%MZ)}
B=$OUT/baseline
mkdir -p "$B"; cd "$OUT"; : > cells.tsv
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a gate.log; }
# The chosen suites' own packages: described on the machine's Runtime once it reports one (`gate-packages`, below).
mapfile -t GATE_PKGS < <(for s in ${SUITES//,/ }; do find "$HERE/suites/$s" -name pyproject.toml -not -path '*/.venv/*' -printf '%h\n'; done | sort -u)
# fetch <file|URL#sha256=hex>: the candidate as a file here, its digest checked.
fetch() {
  local f
  case $1 in
    '') return 0;;
    *://*#sha256=*) mkdir -p "$OUT/candidate"; n=$(basename "${1%%#*}")
      f=$OUT/candidate/$(printf '%b' "${n//%/\\x}")  # the file's own name: a URL's %2B is a local version's +
      [ -f "$f" ] || curl -fsSL --retry 5 --retry-all-errors "${1%%#*}" -o "$f" || { log "cannot fetch ${1%%#*}"; return 1; }
      [ "$(sha256sum "$f" | cut -d' ' -f1)" = "${1##*#sha256=}" ] || { log "$f does not hash to ${1##*#sha256=}"; return 1; };;
    *://*) log "$1 names no #sha256="; return 1;;
    *) f=$1; [ -f "$f" ] || [[ $f =~ ^[0-9]+\.[0-9]+\.[0-9]+([+.-][0-9A-Za-z.+-]*)?$ ]] || { log "no file or release $f"; return 1; };;
  esac
  echo "$f"
}
RWF=$(fetch "$RW") && TWF=$(fetch "$TW") && TDF=$(fetch "$TD") || exit 1
# A Runtime or TensorFS asked by version is the build of its own tag (tag_built, machines.sh): refused here, before a rental.
for c in "cozy_runtime:$RWF" "tensorfs:$TWF"; do
  v=${c#*:}; [ -n "$v" ] && [ ! -f "$v" ] || continue
  why=$(tag_built "${c%%:*}" "$v") || { log "$why"; exit 1; }
done
# The candidate set resolves before any rental, and before anything is built here (resolve.py; 44195951427 rented a 4090 for
# 10 min to learn that its Runtime refused its TensorFS; 44238862903 ran an RC Runtime on the Hub's TensorFS, xs-216): the
# Runtime takes the TensorFS the machine will run, a candidate's or its Hub's target, and every package of the checkout and
# the suites the Runtime. An RC Runtime build given with no TensorFS takes the RC's TensorFS build beside it: the RC is its
# URL's (`…/rc-<x.y.z>/…`), else this checkout's (`<x.y.z>-dev`). A conflict ends the gate here, at $0. --on: the machine as
# it is, so only what was given is held together.
RESOLVE=("${GATE_PKGS[@]}")
[ -z "$PKGS" ] || for d in "$PKGS"/*/; do grep -qs cozy.application "$d/pyproject.toml" && RESOLVE+=("${d%/}"); done
RC=$(sed -n 's|.*/releases/download/rc-\([0-9][0-9.]*\)/.*|\1|p' <<< "$RW")
[ -n "$RC" ] || RC=$(sed -n 's/^version = "\([0-9.]*\)-dev"$/\1/p' "$HERE/../Cargo.toml" | head -1)
HUB_URL=https://tensorhub.com
[ "$HUB_TARGET" = prod ] || HUB_URL=${COZY_HUB_URL:-}
[ -z "$ON" ] || HUB_URL=
if ! said=$(uv run -q --no-project --with packaging python -I "$HERE/resolve.py" --hub "$HUB_URL" --rc "$RC" "${RWF:-}" "${TWF:-}" "${RESOLVE[@]}" 2>&1); then
  log "the candidate set does not resolve: $(paste -sd';' <<< "$said")"
  printf 'FAIL candidate set: %s\nVERDICT FAIL (candidate set does not resolve)\n' "$(paste -sd';' <<< "$said")" | tee verdict.txt
  exit 1
fi
if [[ $said == tensorfs=* ]]; then
  # Named from here on: a gate started again on another host takes the same build (`again`).
  TW=${said#tensorfs=}; TWF=$(fetch "$TW") || exit 1; ARGS+=(--tensorfs "$TW")
  log "TensorFS $(basename "$TWF" | cut -d- -f2): rc-$RC's build, beside the RC Runtime $(basename "$RWF" | cut -d- -f2)"
fi
# --preflight (release-gate.yml's rent=false): the $0 checks alone.
if [ -n "$PREFLIGHT" ]; then
  log "pre-flight: the candidate set resolves${RWF:+, Runtime $(basename "$RWF" | cut -d- -f2)}${TWF:+, TensorFS $(basename "$TWF" | cut -d- -f2)}; nothing rented"
  echo "VERDICT PASS (pre-flight: the candidate set resolves; nothing rented)" | tee verdict.txt
  exit 0
fi
# Local code, a --packages checkout's or the suites' own, warms through this helper (e2e/warm.py --stage-code).
if [ -n "$PKGS" ] || [ ${#GATE_PKGS[@]} -gt 0 ]; then
  # With the checkout's toolchain (rust-toolchain.toml, as e2e.yaml builds): cargo runs here, outside the checkout, where
  # rustup would take this computer's default (1.91 failed the workspace's 1.99).
  toolchain=$(sed -n 's/^channel = "\(.*\)"$/\1/p' "$HERE/../rust-toolchain.toml")
  { rustup toolchain install "$toolchain" --profile minimal &&
    cargo "+$toolchain" build --quiet --locked --manifest-path "$HERE/../Cargo.toml" -p api --example stage-code; } > stage-code-build.log 2>&1 \
    || { log "could not build local-source staging helper: $(tail -c 500 stage-code-build.log)"; exit 1; }
  # Built in cargo's own target directory for the checkout, never in this gate's output: there its 0.9 GB went up with
  # every artifact (889 MB of gate 44384060967's 911).
  RUN_CODE_STAGE=$(cargo "+$toolchain" metadata --no-deps --format-version 1 --manifest-path "$HERE/../Cargo.toml" 2>> stage-code-build.log |
    jq -r .target_directory)/debug/examples/stage-code
  [ -x "$RUN_CODE_STAGE" ] || { log "no staging helper at $RUN_CODE_STAGE: $(tail -c 300 stage-code-build.log)"; exit 1; }
fi
# The --packages checkout's packages that declare Triton sets: built into it while the rental boots (`pkg` waits for one).
if [ -n "$PKGS" ] && [ -x "$PKGS/scripts/triton.sh" ]; then
  for d in "$PKGS"/*/; do
    d=${d%/}
    [ -f "$d/pyproject.toml" ] && grep -rqs --include='*.py' 'TritonKernels(' "$d" || continue
    # Building or built already (a gate started again on another host): left to it.
    st=$(cat "kernels-${d##*/}.status" 2>/dev/null) || st=
    if [ -f "kernels-${d##*/}.log" ] && { [ -z "$st" ] || [ "$st" = 0 ]; }; then continue; fi
    rm -f "kernels-${d##*/}.status"
    ( "$PKGS/scripts/triton.sh" "$d" > "kernels-${d##*/}.log" 2>&1; echo $? > "kernels-${d##*/}.status" ) &
  done
fi
# expect <check> PASS|FAIL|SKIP <what happened>: a CLI-behaviour check (cells/*.sh); analyze.py fails the gate on a FAIL.
expect() { printf '%s\t%s\t%s\n' "$1" "$2" "$(tr '\n\t\r' '   ' <<< "$3" | cut -c1-400)" >> expect.tsv; log "$1: $2 $3"; }
if [ -f "$TDF" ]; then
  chmod +x "$TDF"; BIN=$("$TDF" --version | awk '{print $2}')
  [ -n "$BIN" ] || { log "$TD is not a cozy binary"; exit 1; }
elif [ -n "$TDF" ]; then
  BIN=$TDF  # a release by number: the machine fetches it (cozy machine update --tensord 0.22.1)
fi
[ -z "$RWF" ] || CAND+=(--runtime "$RWF"); [ -z "$TWF" ] || CAND+=(--tensorfs "$TWF"); [ -z "$TDF" ] || CAND+=(--tensord "$TDF")
BK=$SKU${SUITES:+-${SUITES//,/-}}  # the baseline's name
echo "$BK" > "$OUT/baseline-key"  # release-gate.yml's baseline job publishes under it
gh release download "$TAG" -R "$REPO" -D "$B" -p "gate-$BK.json" -p "ref-$SKU.*" -p "ref-$SKU-clip.mp4" 2>/dev/null
if [[ ,$SUITES, == *,bench,* ]]; then
  # Suite bench baselines: fetch bench-*.json from release-gate-baselines into $B, or fall back to
  # tracker/benchmarks/<sku>/*.jsonl so bench.py compares against a real baseline in CI.
  gh release download "$TAG" -R "$REPO" -D "$B" -p 'bench-*.json' 2>/dev/null || true
  if ! compgen -G "$B/bench-*.json" >/dev/null && ! compgen -G "$HERE/baselines/*.json" >/dev/null; then
    timeout 120 python3 -I "$HERE/ledger.py" query --sku "$SKU" > "$B/ledger-$SKU.jsonl" 2>/dev/null || rm -f "$B/ledger-$SKU.jsonl"
    [ -s "$B/ledger-$SKU.jsonl" ] || rm -f "$B/ledger-$SKU.jsonl"
  fi
fi
if [ -f "$B/gate-$BK.json" ]; then
  [ -z "$ESTABLISH" ] || { log "$BK already has a baseline; --establish is only for a SKU without one"; exit 1; }
else  # suite bench's baseline is fetched above (bench-*.json or ledger-<SKU>.jsonl)
  [ -n "$ESTABLISH" ] || [ "$SUITES" = bench ] || { log "no baseline for $BK on $REPO@$TAG: --establish starts one"; exit 1; }
fi
REF=$(ls "$B/ref-$SKU".* 2>/dev/null | grep -v -- -clip | head -1); REF=${REF:-$HERE/ref/seed.jpg}
mapfile -t ROWS < <(grep -v '^#' "$HERE/scenarios.tsv")
# --skip-unchanged pins what a gate otherwise draws per run (the scenario, the seeds, the last PASS's reference picture and
# clip), so an unchanged cell asks what it asked before; --scenario and --seeds still choose.
if [ -n "$SKIP_UNCHANGED" ]; then
  SCENARIO=${SCENARIO:-${ROWS[0]%%$'\t'*}} SEEDS=${SEEDS:-1000000000} REF=$HERE/ref/seed.jpg; rm -f "$B/ref-$SKU-clip.mp4"
fi
# --scenario and --seeds replay a logged gate ("scenario <name>, seeds from <n>") exactly.
I=$(( $(date +%s) / 60 + $(cksum <<< "$SKU" | cut -d' ' -f1) ))
[ -z "$SCENARIO" ] || for I in "${!ROWS[@]}"; do [ "${ROWS[$I]%%$'\t'*}" = "$SCENARIO" ] && break; done
IFS=$'\t' read -r NAME CHAR MOTION OBJECT SCENE <<< "${ROWS[$((I % ${#ROWS[@]}))]}"
[ -z "$SCENARIO" ] || [ "$NAME" = "$SCENARIO" ] || { echo "no scenario $SCENARIO in scenarios.tsv" >&2; exit 2; }
R=${SEEDS:-$(( $(date +%s%N) / 1000 % 4000000000 ))}
M= RID= RP= KEEP= AQ= WARMER=
# The machine's own logs as they stand. A pod that's gone can't answer, so what was last saved stays.
save_machine_logs() {
  local log
  for log in memory tensord; do
    if timeout 60 "$CLI" machine logs "$M" "$log" -n 0 >"machine-$log.log.new" 2>&1; then mv -f "machine-$log.log.new" "machine-$log.log"; else rm -f "machine-$log.log.new"; fi
  done
}
end_it() {
  [ -z "$KEEP" ] || kill "$KEEP" 2>/dev/null
  [ -z "$AQ" ] || kill "$AQ" 2>/dev/null
  [ -z "$RP" ] || kill "$RP" 2>/dev/null  # the boot's follower only: the order is ended below
  [ -z "$WARMER" ] || kill "$WARMER" 2>/dev/null
  if [ -n "$M" ]; then
    # The machine's own logs leave with it: keep them for every gate (a poisoned executor is diagnosed from them).
    save_machine_logs
    "$CLI" --json machine show "$M" >machine-end.json 2>/dev/null
    if "$CLI" logs --help >/dev/null 2>&1; then "$CLI" logs calcifer; else "$CLI" machine logs local calcifer -n 0; fi >calcifer.log 2>&1
    # Every run this gate's Calcifer made, by id (its health log names none); its jobs (updates, downloads) are its machine's (cl-1028).
    "$CLI" --json run ls --all --limit 0 >runs.json 2>/dev/null || rm -f runs.json
  fi
  [ -z "$ON" ] || { M=; return; }
  [ -n "$RID" ] || return
  # `machine end` returns once the Hub affirms the pod gone.
  "$CLI" machine end "$RID" -y >end.log 2>&1 && ! listed "$RID" "$CLI" && { log "ended $RID${M:+ ($M)}, gone"; M= RID=; return; }
  log "WARNING $RID${M:+ ($M)} still listed: $(tail -c 300 end.log)"
}
# again: a host found too slow (`hold`, `host-slow`) whose rental is gone: its files go to slow-<machine>/ and the gate starts
# over on another host, at most HOSTS, as an order under the market is ordered again. Under --on the verdict stands.
again() {
  [ -s host-slow ] && [ -z "$ON" ] && [ -z "$RID" ] && (( HOST < HOSTS )) || return 0
  local aside; aside=slow-$(cat machine 2>/dev/null || echo "$HOST")
  mkdir -p "$aside" && find . -mindepth 1 -maxdepth 1 ! -name 'slow-*' -exec mv -t "$aside" {} +
  cd "$BEGUN_IN" && exec bash "$0" --copy "$HERE" "$BEGAN" $((HOST + 1)) "${ARGS[@]}" --out "$OUT"
}
trap 'end_it; again' EXIT
trap 'exit 143' TERM INT
# A `machine update` that names no TensorD also moves the pod to this computer's own cozy when that differs from the pod's (a
# dev Calcifer's build: calcifer/src/update.rs `placed`), so hand gates from the development laptop ran the RC's TensorD
# (0.24.0+dev.gebaccba3 on the 0.45.1 gate, xs-182). Every update the gate and its suites make names one: the candidate's,
# else the one the pod booted with (gate-tensord, written once the pod is up).
REAL_CLI=$(type -P "$CLI" || echo "$CLI")
cat > "$OUT/cozy-gate" <<EOF
#!/bin/bash
args=("\$@") up= td=
for ((i = 0; i < \${#args[@]}; i++)); do
  [ "\${args[i]}" = machine ] && [ "\${args[i+1]:-}" = update ] && up=1
  [[ \${args[i]} != --tensord* ]] || td=1
done
[ -z "\$up" ] || [ -n "\$td" ] || [ ! -s "$OUT/gate-tensord" ] || args+=(--tensord "\$(cat "$OUT/gate-tensord")")
exec "$REAL_CLI" "\${args[@]}"
EOF
chmod +x "$OUT/cozy-gate"; CLI=$OUT/cozy-gate
RUN_CLI=$CLI; . "$HERE/../e2e/run.sh"
# The gate's own throwaway project (Paul 11-11: from 0.24 the current folder is the project; never one in a checkout or
# ~/cozy_v2): under ~/cozy-scratch, linked here as project/ for the cells that read its files.
P=$HOME/cozy-scratch/release-gate/$(basename "$(dirname "$OUT")")-$(basename "$OUT")-$BEGAN-$HOST
mkdir -p "$P" && ln -sfn "$P" "$OUT/project" || { log "no project folder $P"; exit 1; }
run_project "$P" || { log "cozy new $P failed"; exit 1; }
# one_beat [args...]: H3's call in $BEAT: without `beats`, a text and its length are one beat, which goes to the model as
# written, and a reference's `kind` is its `asset_type`, or nothing for a clip or a sound, which say what they are by their
# file. What is already in H3's form passes through.
one_beat() {
  local text='' seconds='' arg beats=''
  BEAT=()
  for arg in "$@"; do [[ $arg != beats:=* ]] || beats=1; done
  for arg in "$@"; do
    case $arg in
      prompt=*) [ -n "$beats" ] && BEAT+=("$arg") || text=${arg#prompt=} ;;
      duration_s:=*) [ -n "$beats" ] && BEAT+=("$arg") || seconds=${arg#duration_s:=} ;;
      references:=*) BEAT+=("references:=$(jq -c 'map(if has("kind") | not then . elif .kind == "video" or .kind == "audio" then del(.kind) else (.asset_type = .kind | del(.kind)) end)' <<< "${arg#references:=}")") ;;
      *) BEAT+=("$arg") ;;
    esac
  done
  [ -z "$seconds" ] || BEAT+=("beats:=$(jq -cn --arg d "$text" --argjson s "$seconds" '[{description: $d, duration: $s}]')")
}
# ahead <name> <target> [args...]: the function's weights on $M's disk before its first timed call, its on-demand models'
# too (cl-790), as a user who has used it has them: TensorD admits a call on its up-front models and fetches on-demand ones
# behind it, so a cold upsampler's download was timed as Klein's execution. API warming to `downloaded` ends once they're here, and
# `off` takes the function out of the warm set, so nothing stays held from eviction. Once per function and the
# arguments that choose its weights.
declare -A AHEAD
ahead() {
  local name=$1 target=$2 want=() key; shift 2
  # Suite progress (`COLD`) times a first use as a user meets it: its install and download are the cell.
  [ -z "${COLD:-}" ] || return 0
  while [ $# -gt 0 ]; do
    case $1 in model.*=*|--lane=*|--lora=*) want+=("$1") ;; --lane|--lora) want+=("$1" "${2:-}"); shift ;; esac
    shift
  done
  key="$target ${want[*]}"
  [ -z "${AHEAD[$key]:-}" ] || return 0
  AHEAD[$key]=1
  # Warmed in the background already (warm_ahead): its turn waited for.
  local k; k=$(printf '%s' "$key" | sha1sum | cut -c1-16)
  if [ -e "ahead/$k.queued" ]; then
    until [ -e "ahead/$k.done" ] || ! kill -0 "$WARMER" 2> /dev/null; do sleep 2; done
    [ "$(cat "ahead/$k.code" 2> /dev/null)" = 0 ] ||
      expect "$name-weights" FAIL "warmed ahead as ahead-$k: $(s=$(run_get "$OUT" "ahead-$k" .status) w=$(run_get "$OUT" "ahead-$k" .reason.message)
        [ -n "$s$w" ] && echo "$s $w" || echo "no run: $(tail -c 200 "ahead-$k.err" | tr '\n' ' ')")"
    return 0
  fi
  # Local code warms through the staging helper, built only for --packages; without it (suite bench's calibrate) the
  # cell's first run installs it, as the run of any untimed cell would.
  [[ $target != .* && $target != /* ]] || [ -n "${RUN_CODE_STAGE:-}" ] || return 0
  run_warm_cell "$OUT" "$name-weights" "$target" downloaded --on "$M" "${want[@]}" ||
    expect "$name-weights" FAIL "run $(cat "$name-weights.number") $(run_get "$OUT" "$name-weights" .status): $(run_get "$OUT" "$name-weights" '.reason.message')"
  run_warm_cell "$OUT" "$name-weights-off" "$target" off --on "$M" > "$name-weights-off.log" 2>&1 || log "$name: API warming off: $(tail -c 300 "$name-weights-off.log")"
}
# warm_ahead <product>...: the functions those products' cells call (products.sh), each warmed to `downloaded` and taken
# out of the warm set again, one after another in the background, in the order their cells run, from the moment a suite
# calls it (xs-208). The pod's link works while cells render, and a cell's `ahead` waits only for its own. The 0.26.0 gate
# spent 46 of its 146 minutes on downloads made one at a time between cells (44006460875). A suite whose cells are timed
# against the last pass leaves it out: a download beside a run moves its load times.
warm_ahead() {
  # An --only gate is a narrow proof, warmed cell by cell; HunyuanImage 3.0 runs only by --only.
  [ -z "${COLD:-}" ] && [ -z "$ONLY" ] || return 0
  local p f pk fn t k queue=()
  mkdir -p ahead
  for p in "$@"; do
    f=product_${p//[-.]/_}
    [ "$p" != hunyuan-image-3 ] && declare -F "$f" > /dev/null || continue
    while read -r pk fn; do
      t=$(pkg "$pk" "$fn")
      [[ $t != .* && $t != /* ]] || [ -n "${RUN_CODE_STAGE:-}" ] || continue
      k=$(printf '%s' "$t " | sha1sum | cut -c1-16)
      [ ! -e "ahead/$k.queued" ] || continue
      : > "ahead/$k.queued"; queue+=("$k" "$t")
    done < <(declare -f "$f" | grep -oE '(pkg|refs [a-z0-9-]+) [a-z0-9.-]+ [a-z_]+' | awk '{print $(NF-1), $NF}' | awk '!seen[$0]++')
  done
  [ ${#queue[@]} -gt 0 ] || return 0
  log "warming ahead: $(( ${#queue[@]} / 2 )) functions of $*"
  (
    set -- "${queue[@]}"
    while [ $# -gt 0 ]; do
      run_warm_cell "$OUT" "ahead-$1" "$2" downloaded --on "$M" > /dev/null 2>&1; echo $? > "ahead/$1.code"
      run_warm_cell "$OUT" "ahead-$1-off" "$2" off --on "$M" > /dev/null 2>&1
      : > "ahead/$1.done"; shift 2
    done
  ) & WARMER=$!
}
# cell <name> <target> [args...]: one run on $M (e2e/run.sh's run_cell): its record <name>.json; its files land in project/.
# --only names cells or packages. $TWIN, when a suite sets it, names a second run (<name>$TWIN) of the cells $TWINS lists.
# $STOP, when set (`STOP=3 cell ...`), stops the run after that many sampler steps (stop_cell). A cell another suite already
# ran, or one known-failing.json parks on this SKU ("cells"; sku "*" is every SKU), does not run.
# stepped <ndjson> <n>: the run's sampler said step n: a progress event whose stage ends in a sampler's stage (runs.py
# STEP_STAGES; an LM's decode and a stage's loading say none) with a step total.
stepped() {
  grep '"type":"run.progress"' "$1" 2> /dev/null | jq -sre --argjson n "$2" 'any(.[].progress;
    (.stage | split(" / ") | last) as $s | ($s | IN("denoise", "generating image", "refine", "step", "generate"))
    and .total > 0 and .completed >= $n)' > /dev/null 2>&1
}
# stop_cell <name> <target> [args...]: run_cell's run, canceled by name once its sampler reports step $STOP (Paul 11-17:
# "don't complete an entire test if half a test will be sufficient"). `ctx.progress` is a cancellation point, so it ends at
# that step's boundary, its record keeping the peak, kernels and step times; nothing new runs on the machine. stopped.tsv
# names it for analyze.py, which takes it as passed when it ended canceled after at least $STOP steps with nothing failed.
# One that completes first is a plain cell. Every stop is also a cancel mid-step, and the next cell its successor.
stop_cell() {
  local name=$1 n pid; shift
  [ -n "$(run_submit "$OUT" "$name" run "$@")" ] || return 1
  n=$(cat "$name.number") pid=$(cat "$name.pid")
  until stepped "$name.ndjson" "$STOP" || run_ended "$name.ndjson" || ! run_alive "$pid"; do sleep 0.2; done
  if ! run_ended "$name.ndjson" && stepped "$name.ndjson" "$STOP"; then
    "$CLI" --json run cancel "$(run_ref "$OUT" "$name" "$n")" > "$name.stop.json" 2>&1 || log "$name: cancel at step $STOP: $(tail -c 300 "$name.stop.json")"
    printf '%s\t%s\n' "$name" "$STOP" >> stopped.tsv
  fi
  run_wait "$OUT" "$name" || return 1
  case $(run_get "$OUT" "$name" .status) in completed) return 0 ;; canceled) grep -q "^$name"$'\t' stopped.tsv ;; *) return 1 ;; esac
}
# whole <cell>: it ran to its end, not stopped after $STOP steps (stop_cell): checks of its output read only such a cell.
whole() { ! grep -q "^$1"$'\t' stopped.tsv 2> /dev/null; }
# --skip-unchanged: SKIPPED holds each skipped cell's group (its product, else its suite), call and the row it stands on, by
# name, in SKIP_ORDER. A cell that runs runs its group's skipped cells first, so it starts from the state it always did.
declare -A SKIPPED=()
SKIP_ORDER=()
# `caption=<text>` among a cell's inputs is quality.py's, never the run's: what the output should show, judged in place of the
# prompt. An empty one says the prompt is an instruction (an edit, a question) and nothing here describes the output.
cell() {
  local base=$1 name=$1${TWIN:-} target=$2 p issue n code=0 asked said s call caption='' captioned='' inputs=(); shift 2
  p=${target%/*}; p=${p##*/}
  [ -z "${TWIN:-}" ] || [[ ,${TWINS:-}, == *",$base,"* ]] || return 0
  [ -z "$ONLY" ] || [[ $ONLY == *",$base,"* || $ONLY == *",$p,"* ]] || return 0
  ! cut -f1 cells.tsv | grep -qx -- "$name" || return 0
  [ -z "${SKIPPED[$name]:-}" ] || return 0
  issue=$(jq -r --arg s "$SKU" --arg c "$base" '.[] | select((.sku == $s or .sku == "*") and ((.cells // []) | index($c))) | .issue' \
    "$HERE/known-failing.json" | head -1)
  [ -z "$issue" ] || { log "$name: pending fix $issue, not run on $SKU"; return 0; }
  for s in "$@"; do case $s in caption=*) caption=${s#caption=} captioned=1 ;; *) inputs+=("$s") ;; esac; done
  asked=$(python3 -I "$HERE/ledger.py" ask ${STOP:+--stop "$STOP"} --harness "${HARNESS:-}" "$target" "${inputs[@]}")
  if [ -n "$SKIP_UNCHANGED" ] && [ -z "${REPLAY:-}" ] && [[ " kernels execution " != *" ${SUITE:-} "* ]]; then
    said=$(python3 -I "$HERE/ledger.py" skip "$OUT" ledger-recorded.jsonl "$name" "$target" "$asked" ${PKGS:+--packages "$PKGS"}) && s=1 || s=
    log "$said"
    if [ -n "$s" ]; then
      SKIPPED[$name]=${CELL_GROUP:-${SUITE:-}}$'\x1f'$(printf '%q ' STOP="${STOP:-}" TWIN="${TWIN:-}" HARNESS="${HARNESS:-}" \
        CELL_GROUP="${CELL_GROUP:-}" cell "$base" "$target" "$@")$'\x1f'${said#*unchanged since }
      SKIP_ORDER+=("$name")
      return 0
    fi
  fi
  [ -n "${REPLAY:-}" ] || for s in "${SKIP_ORDER[@]}"; do
    [ "${SKIPPED[$s]:-}" ] && [ "${SKIPPED[$s]%%$'\x1f'*}" = "${CELL_GROUP:-${SUITE:-}}" ] || continue
    call=${SKIPPED[$s]#*$'\x1f'}; call=${call%%$'\x1f'*}
    unset "SKIPPED[$s]"
    log "$s: runs after all, before $name of its group"
    eval "REPLAY=1 $call"
  done
  set -- "${inputs[@]}"
  for p in "$@"; do  # quality.py
    case $p in prompt=*) printf '%s\t%s\n' "$name" "${p#prompt=}" >> prompts.tsv ;; seed:=*) printf '%s\t%s\n' "$name" "${p#seed:=}" >> seeds.tsv ;; esac
  done
  [ -z "$captioned" ] || printf '%s\t%s\n' "$name" "$caption" >> captions.tsv
  [[ $target != *minimax-h3*/generate* ]] || { one_beat "$@"; set -- "${BEAT[@]}"; }
  ahead "$name" "$target" "$@"
  # Its machine's downloads while it runs, each once (cl-1205): a run waiting on one names it (`progress.waiting_on`) and says no bytes
  # of its own, so the progress suite reads the download's bytes here.
  ( while :; do "$CLI" --json machine show "$M" 2>/dev/null | jq -c --argjson at "$(date +%s%3N)" 'select((.status.activity // []) | length > 0)
      | {at: $at, activity: .status.activity}'; sleep 1; done ) > "$name.machine.ndjson" 2>/dev/null &
  local downloads=$!
  if [ -n "${STOP:-}" ]; then stop_cell "$name" "$target" --on "$M" "$@" || code=$?; else run_cell "$OUT" "$name" "$target" --on "$M" "$@" || code=$?; fi
  kill "$downloads" 2>/dev/null; wait "$downloads" 2>/dev/null
  n=$(cat "$name.number")
  printf '%s\t%s\t%s\n' "$name" "$target" "$n" >> cells.tsv
  printf '%s\t%s\n' "$name" "$asked" >> asks.tsv
  log "$name run $n $(run_get "$OUT" "$name" .status)$(jq -r 'select(.error) | ": " + .error.message' "$name.ndjson" 2>/dev/null | head -1)"
}
# pkg <package> <fn>: the root package's function users get, or the --packages checkout's dir of it, once its Triton sets
# are built (a build that failed is the cell's FAIL `kernels-<package>`, and the run compiles them as a source run did).
pkg() {
  local d=
  [ -z "$PKGS" ] || d=$PKGS/$1/pyproject.toml
  if [ -n "$d" ] && grep -qs cozy.application "$d"; then
    d=$(dirname "$d")
    if [ -f "kernels-${d##*/}.log" ]; then
      while [ ! -s "kernels-${d##*/}.status" ]; do sleep 2; done
      if [ "$(cat "kernels-${d##*/}.status")" != 0 ] && ! grep -q "^kernels-${d##*/}"$'\t' expect.tsv 2>/dev/null; then
        expect "kernels-${d##*/}" FAIL "its Triton sets did not build: $(tail -c 300 "kernels-${d##*/}.log")" >&2
      fi
    fi
    # One that takes another package of the checkout from the Hub (`{ index = "tensorhub" }`) takes it from the checkout by path:
    # cozy stages a package's first-party siblings itself (cl-1211, `api::code::siblings`).
    ln -sfn "$d" "$OUT/${d##*/}"
    echo "./${d##*/}/$2"
  else echo "$1/$2"; fi
}
output() { run_output "$OUT" "$1" "$2"; }
# box <name> <file> <description>: the file as a described box of the gate's project (run_box), its mention; nothing without a file.
box() { local b; [ -f "$2" ] && b=$(run_box "$@" 2>> box.err) && printf '%s\tsha256:%s\n' "$b" "$(sha256sum < "$2" | cut -d' ' -f1)" >> boxes.tsv && echo "<$b>"; }
. "$HERE/products.sh"
log "gate on $SKU (suites ${SUITES//,/ }): scenario $NAME, seeds from $R, candidate: ${CAND[*]:-released}${PKGS:+ packages $PKGS}${MODELS:+ models $MODELS}, cli: $CLI"
[ "$HOST" = 1 ] || log "host $HOST of $HOSTS: $(cat slow-*/host-slow | paste -sd';')"
[ -z "$ON" ] || { M=$ON; BEFORE=(); }
# acquisition <rental>: the Hub's acquisition attempt while the rental boots, every 5 s into acquisition.jsonl (cl-684).
# An attempt whose create is still unanswered (obligated, ambiguous) one inventory pass (120 s, plus 30 s for the
# absence reads) after it began is the 10-29 hang: RunPod refused the create, the pod was read absent, the attempt's
# failure rolled back and nothing replanned for 5 h. Its rent is stopped there and the gate fails.
ONE_PASS=150
# An order buys nothing over the price it accepted and waits for capacity however long: on 11-03 two gates sat 3 h 40 min
# a cent under the market. A moved price gets a new order at it, at most REORDERS times. RENT_WAIT s with no pod bought
# and the gate fails saying so, and ends the order. A pod already bought isn't timed here: a stuck boot is the Hub's to replace.
RENT_WAIT=1200 REORDERS=5
acquisition() {
  local show
  while :; do
    show=$("$CLI" --json machine show "$1" 2>/dev/null) || { sleep 5; continue; }
    jq -c --argjson t "$(date +%s%3N)" '{t: $t, state, attempt}' <<< "$show" >> acquisition.jsonl
    [ "$(jq -r .state <<< "$show")" = booting ] || return 0
    if jq -e --argjson pass $((ONE_PASS * 1000)) '.attempt | select(.state == "obligated" or .state == "ambiguous")
        | .observed_at_ms - .started_at_ms > $pass' <<< "$show" > /dev/null 2>&1; then
      jq -r '"attempt \(.attempt.number) still \(.attempt.state) \((.attempt.observed_at_ms - .attempt.started_at_ms) / 1000 | floor) s after it began"' \
        <<< "$show" > acquisition.stuck
      [ -z "$RP" ] || kill "$RP" 2>/dev/null
      return 0
    fi
    if jq -e '.attempt == null or .attempt.state == "replanning"' <<< "$show" > /dev/null 2>&1; then
      if tail -n 1 rent.err | grep -q 'rent again to take it'; then
        tail -n 1 rent.err > acquisition.repriced
      elif (( SECONDS - RENT_BEGAN > RENT_WAIT )); then
        echo "no pod after $(( (SECONDS - RENT_BEGAN) / 60 )) min: $(tail -n 1 rent.err)" > acquisition.stuck
      fi
      if [ -s acquisition.repriced ] || [ -s acquisition.stuck ]; then
        [ -z "$RP" ] || kill "$RP" 2>/dev/null
        return 0
      fi
    fi
    sleep 5
  done
}
# acquired: the cell's verdict. Each replan the rent saw is named; a refused create shows as an attempt replaced for
# provider.no_capacity. A cozy whose machines name no attempt (before 0.13.16) leaves only a log line.
acquired() {
  local v
  [ -s acquisition.jsonl ] || return 0
  if [ -s acquisition.stuck ]; then expect "acquisition replans" FAIL "$(cat acquisition.stuck)"; return; fi
  v=$(python3 -I - acquisition.jsonl <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
attempts = [r['attempt'] for r in rows if r.get('attempt')]
if not attempts:
    sys.exit()
seen = {}
for a in attempts:
    seen.setdefault(a['number'], a)
    if a.get('started_at_ms'):
        seen[a['number']] = a
said = []
for n, a in sorted(seen.items()):
    r = a.get('replaced')
    if r:
        gap = f"{(a['started_at_ms'] - r['ended_at_ms']) / 1000:.0f} s after it ended" if a.get('started_at_ms') else 'still replanning'
        said.append(f"attempt {n} replaced attempt {r['number']} ({r['failure']}), {gap}")
print('; '.join(said) or 'its create was answered: no refused create to replan this time')
PY
)
  [ -n "$v" ] && expect "acquisition replans" PASS "$v" || log "acquisition replans: this cozy names no acquisition attempt"
}
# accepted: the rental id `--json machine rent` prints once its Hub accepts the order (`rental.accepted`), into RID and
# `rental`, which end_it and the workflow's cleanup end. An order waiting for capacity has it long before its machine has a name (cl-979).
accepted() { RID=$(grep -m1 '"type":"rental.accepted"' rent.out 2>/dev/null | jq -r '.rental_id // empty' 2>/dev/null); [ -z "$RID" ] || echo "$RID" > rental; }
if [ -z "$ON" ]; then
  # Suite bench holds the host's RAM over SSH (pod.sh), suite attention-corpus fetches its captures over it, suite attention
  # pushes a --corpus to the pod over it, suites graphs and varena's differential make the pod a dev machine there
  # (`dev = true`: replays audited, the differential arms on), and an A/B hook (*-ab.sh) and suite multi-gpu's 1-against-2
  # pair clear derived state there (machines.sh `pod_derived`), with this computer's key, or a new one on a runner. An
  # --only without them rents no SSH.
  SSH=
  if [[ -n $CORPUS && ,$SUITES, == *,attention,* ]] || [[ ,$SUITES, == *,bench,* || ,$SUITES, == *,attention-corpus,* || ,$SUITES, == *,multi-gpu,* ]] ||
     { [[ ,$SUITES, == *,varena,* ]] && { [ -z "$ONLY" ] || [[ $ONLY == *,differential,* || $ONLY == *,diff-* ]]; }; } ||
     [[ ,$SUITES, == *,graphs,* ]] || [[ " ${EXTRA[*]:-} " == *-ab.sh* ]]; then
    SSH=1; [ -f ~/.ssh/id_ed25519.pub ] || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519
  fi
  # Followed in the background: its rental id is recorded once its Hub accepts the order, so a gate cancelled before its
  # machine has a name still ends it.
  RENT_BEGAN=$SECONDS
  for ((order = 1; order <= REORDERS; order++)); do
    : > rent.err
    "$CLI" --json machine rent "$SKU" ${GPUS:+--gpus "$GPUS"} ${SSH:+--ssh} --disk-gb "$DISK" -y >rent.out 2>rent.err & RP=$!
    until accepted; [ -n "$RID" ] || ! kill -0 "$RP" 2>/dev/null; do sleep 1; done
    [ -n "$RID" ] || accepted
    [ -z "$RID" ] || { acquisition "$RID" & AQ=$!; }
    wait "$RP"; rc=$? RP=
    [ -z "$AQ" ] || { kill "$AQ" 2>/dev/null; wait "$AQ" 2>/dev/null; AQ=; }
    # A boot that never starts is released unbilled (th-358: `cpu` with SSH, often): a new order may place elsewhere.
    if [ "$rc" != 0 ] && grep -qs boot_idle rent.out rent.err && [ "$order" -lt "$REORDERS" ]; then
      log "order $order ended boot_idle, nothing billed: ordering again"
      cat rent.out rent.err >> rent-orders.err
      RID=; rm -f acquisition.jsonl rental
      continue
    fi
    # An order that ended unfilled under the market (`rental_ended` "…; above it the cheapest costs X", or "…; the cheapest that
    # fits costs X") bills nothing, and one at the market's price can place: ordered again, as a repriced one. 44499695629: an
    # order agreed 1.513 USD/h on offers whose provider's balance was short (th-425), ended under 1.536, and the gate failed.
    ended=
    if [ "$rc" != 0 ] && grep -qs '"code":"rental_ended"' rent.out rent.err; then
      grep -ohsE '[^"(]*cheapest (that fits )?costs [0-9.]+ USD per hour' rent.out rent.err | head -1 > acquisition.repriced
      [ ! -s acquisition.repriced ] || ended=1
    fi
    [ -s acquisition.repriced ] || break
    log "order $order, $(jq -r 'select(.quote?) | .quote | "\(.gpus)× \(.sku) at \(.usd_micros_per_hour) micro-USD/h"' rent.out 2>/dev/null | head -1), is under the market: $(grep -oE 'waiting for an offer.*|^no .*' acquisition.repriced | head -1)"
    cat rent.out rent.err >> rent-orders.err
    if [ "$order" = "$REORDERS" ]; then
      echo "$REORDERS orders, each under the market by the time it could place" > acquisition.stuck
      break
    fi
    # One that ended is checked gone; one still waiting is ended first.
    if [ -n "$RID" ] && [ -n "$ended" ]; then
      ! listed "$RID" "$CLI" || { log "rent failed: $RID ended unfilled, yet is still listed"; exit 1; }
    elif [ -n "$RID" ]; then
      "$CLI" machine end "$RID" -y >end.log 2>&1 && ! listed "$RID" "$CLI" || { log "rent failed: $RID won't end: $(tail -c 300 end.log)"; exit 1; }
    fi
    RID=; rm -f acquisition.repriced acquisition.jsonl rental
  done
  acquired
  [ "$rc" != 0 ] || [ -z "$RID" ] || M=$("$CLI" --json machine show "$RID" 2>/dev/null | jq -r '.name // empty')
fi
[ -n "$M" ] || { log "rent failed: $(cat acquisition.stuck 2>/dev/null) $(tail -c 300 rent.err) $(tail -c 300 rent.out)"; exit 1; }
echo "$M" > machine
log "${ON:+on }${ON:-rented} $M"
# A host this gate already found too slow is ended at once: the Hub may offer it again.
"$CLI" --json machine show "$M" 2>/dev/null | jq -r '.address // empty' | sed 's/:[0-9]*$//' > address
# Suite bench takes its third host and on as it is (cells.sh): a slow host offered again is then run, not refused.
if [ -z "$ON" ] && [ -s address ] && grep -qsxF -f address slow-*/address && { [ "$SUITES" != bench ] || [ "$HOST" -lt 3 ]; }; then
  echo "host too slow: $M ($(cat address)) was found so earlier in this gate" > host-slow
  printf 'FAIL %s\nVERDICT FAIL (host too slow)\n' "$(cat host-slow)" | tee verdict.txt
  exit 1
fi
# hold: every 240 s while this gate lives (a killed gate's loop ends at its next look), the runs' own clock decides.
# A move within --stall minutes restarts the rental's 15-minute idle clock, which the gate's work between runs needs
# (fetches, uploads, analysis). No move that long with a run open is a hung cell (the longest quiet in 786 real cells was
# 7.2 min): its runs are canceled, and the gate fails and ends the rental. With none open, nothing renews. So does a
# listing that hasn't answered for that long, and a run that has said it stands in one place for STALL_STAGE minutes: a run
# whose every event moves the clock can crawl inside one stage until the job's cap (41904557331, 54 min at decode_video).
# A download that can't land before the cap at the rate it has kept since hold first saw it (4 to 8 min in) fails the host
# as too slow (too_slow), so it is ended and another rented (`again`): moving bytes keep the clock above going, and a host far
# below the link floor waited out a 120-minute cap (th-364: 7 MB/s, half of H3's 48.9 GiB in 1 h 36 min).
DEADLINE=$(( BEGAN + CAP * 60 ))
too_slow() {  # into $why; in hold's shell, which keeps `first`
  local n got all t0 b0 a0 now; now=$(date +%s)
  while read -r n got all; do
    read -r t0 b0 a0 <<< "${first[$n]:-}"
    if [ -z "$t0" ] || [ "$all" != "$a0" ] || (( got < b0 )); then first[$n]="$now $got $all"; continue; fi
    (( got > b0 )) || continue
    why=$(awk -v n="$n" -v moved=$((got - b0)) -v s=$((now - t0)) -v left=$((all - got)) -v cap=$((DEADLINE - now)) 'BEGIN {
      need = left * s / moved; if (need <= cap) exit 1
      printf "host too slow: %.1f MB/s, %.1f GiB needs %d min, and the cap leaves %d (run %s)", moved / s / 1e6, left / 2^30, need / 60 + 0.5, cap / 60, n }') && return 0
  done < <(run_downloads "$M" "$CLI")
  return 1
}
# beat: the gate's newest line as a commit status: off the runner, nothing else shows a gate's cells (a running job's log
# isn't served, and its pod answers only the runner's Calcifer).
beat() {
  [ -n "${GITHUB_RUN_ID:-}" ] || return 0
  gh api -X POST "repos/$GITHUB_REPOSITORY/statuses/$GITHUB_SHA" -f state=success -f context="gate/$GITHUB_RUN_ID/$SKU" \
    -f description="$(printf '%s | %s' "$(tail -n 1 gate.log | cut -c1-70)" "$(paste -sd';' <<< "$1" | cut -c1-60)")" > /dev/null 2>&1 || true
}
hold() {
  local clock at active seen= moved=$SECONDS stands stood= still=$SECONDS why verdict
  local -A first
  while sleep 240 && kill -0 $$ 2> /dev/null; do
    stands=$(run_stands "$M" "$CLI")
    [ -n "$ON" ] || save_machine_logs
    beat "$stands"
    [ "$stands" = "$stood" ] || { stood=$stands still=$SECONDS; }
    why=
    if clock=$(run_clock "$M" "$CLI"); then
      read -r at active <<< "$clock"
      [ "$at" = "$seen" ] || { seen=$at moved=$SECONDS; }
      if (( SECONDS - moved >= STALL * 60 )); then why="no run on $M moved for $(( (SECONDS - moved) / 60 )) min"
      elif [ -n "$stands" ] && (( SECONDS - still >= STALL_STAGE * 60 )); then why="a run on $M stood for $(( (SECONDS - still) / 60 )) min at: $(paste -sd';' <<< "$stands" | cut -c1-120)"
      elif too_slow; then :
      else
        [ -n "$ON" ] || "$CLI" machine keepalive "$M" > /dev/null 2>&1
        continue
      fi
    elif (( SECONDS - moved >= STALL * 60 )); then why="no listing of $M's runs answered for $(( (SECONDS - moved) / 60 )) min"; active=
      printf 'FAIL hung: %s\nVERDICT FAIL (hung)\n' "$why" | tee verdict.txt
      expect cell-progress FAIL "$why"
      kill -TERM $$
      return
    else
      continue
    fi
    # On a machine it did not rent, only its own runs (each cell's <name>.id: a run's KEY-N, a job's id).
    [ -z "$ON" ] || active=$(find "$OUT" -name '*.id' -exec cat {} + | grep -xF -f <(tr ' ' '\n' <<< "$active") | paste -sd' ')
    [ -n "$active" ] || continue
    why="$why; canceled $active"
    case $why in
      'host too slow'*) echo "$why" > host-slow; expect host-speed FAIL "$why"; verdict='host too slow' ;;
      *) expect cell-progress FAIL "$why"; why="hung: $why" verdict=hung ;;
    esac
    for at in $active; do "$CLI" run cancel "$at" > /dev/null 2>&1; done
    printf 'FAIL %s\nVERDICT FAIL (%s)\n' "$why" "$verdict" | tee verdict.txt
    kill -TERM $$
    return
  done
}
hold & KEEP=$!
"$CLI" machine show "$M" > machine-fresh.txt 2>&1
# The TensorD every later update names: the candidate's file, else the pod's own. A dev build is named by its file on the RC's
# release, held to its SHA256SUMS digest: its version alone is refused once the RC moves past it (rc_build_absent).
td=$TDF
if [ -z "$td" ]; then
  td=$(awk '$1 == "version" {print $2}' machine-fresh.txt)
  if [[ $td == *-dev+g* ]]; then
    tda=cozy-$td-linux-x86_64 tdu=https://github.com/$REPO/releases/download/rc-${td%%-dev*}
    tds=$(curl -fsSL --retry 3 "$tdu/SHA256SUMS" 2>/dev/null | awk -v a="$tda" '$2 == a {print $1}')
    tdf=; [ -z "$tds" ] || tdf=$(fetch "$tdu/${tda//+/%2B}#sha256=$tds") || tdf=
    if [ -n "$tdf" ]; then td=$tdf; else log "the pod's cozy $td: no file of it on rc-${td%%-dev*}, named by version"; fi
  fi
fi
echo "$td" > gate-tensord
# reported: $M's cozy, Runtime and TensorFS into $v $rt $tfs once it reports them (a fresh pod does once up); empty
# when it ends first, or Calcifer answers a typed error.
reported() {
  local show st
  while show=$("$CLI" --json machine show "$M" 2>/dev/null); do
    IFS='|' read -r v rt tfs st <<< "$(jq -r '[(.status // {} | .version, .runtime, .tensorfs), .state] | map(. // "") | join("|")' <<< "$show")"
    [ -z "$v" ] && [ "$st" != ending ] && [ "$st" != ended ] || return 0; sleep 5
  done
}
# Sourced on the fresh pod, before the candidate goes on: the `--before FILE`s.
for f in "${BEFORE[@]}"; do . "$f"; done
# A machine already on the candidate cozy (a --before FILE moved it) keeps it: no second upload or restart.
if [ -n "$BIN" ] && [ "$("$CLI" --json machine show "$M" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"]["version"])' 2>/dev/null)" = "$BIN" ]; then
  for ((i = 0; i < ${#CAND[@]}; i += 2)); do [ "${CAND[i]}" = --tensord ] && CAND=("${CAND[@]:0:i}" "${CAND[@]:i+2}") && break; done
fi
# notinstalled <why>: the cells would run the old software, so the gate stops here: logs kept, pod ended, FAIL.
notinstalled() {
  expect candidate-installed FAIL "$1"
  printf 'FAIL candidate not installed: %s\nVERDICT FAIL (candidate not installed)\n' "$1" | tee verdict.txt
  exit 1
}
# cozy's `machine update` fails (update_unapplied) unless the machine then runs what it was sent.
if [ ${#CAND[@]} -gt 0 ]; then
  # file_not_held: another gate's update of the same file was still landing it (cl-864); the CLI sends it again.
  for try in 1 2 3; do
    "$CLI" --json machine update "$M" "${CAND[@]}" -y >update.json 2>update.log; code=$?
    [ "$code" != 0 ] && grep -q '"file_not_held"' update.json && [ "$try" -lt 3 ] || break
    log "candidate on $M: file_not_held, sending again in 30 s"; sleep 30
  done
  log "candidate on $M: exit $code $(jq -c 'select(.machine and .tensord)' update.json 2>/dev/null)"
  [ "$code" = 0 ] || notinstalled "cozy machine update exit $code: $(jq -r 'select(.error) | "\(.error.code): \(.error.message)"' update.json 2>/dev/null) $(tail -c 300 update.log | tr '\n' ' ')"
fi
"$CLI" machine show "$M" > machine.txt 2>&1
reported
[ -n "$v" ] && [ -n "$rt" ] && [ -n "$tfs" ] || notinstalled "$M reports no cozy, Runtime and TensorFS (cozy ${v:-?}, Runtime ${rt:-?}, TensorFS ${tfs:-?})"
expect candidate-installed PASS "$M runs cozy $v, Runtime $rt, TensorFS $tfs"
# The chosen suites' own packages, described as this machine describes them, on the Runtime it runs: one the package
# contract refuses fails here by name, whatever its cells do (22 of 25 were refused from 0.43.1 to 0.45.0, unseen: xs-174).
# Judged by its package lines (`ok   <suite>/<package>:`, `FAIL <suite>/<package>:`), each package's own verdict.
if [ ${#GATE_PKGS[@]} -gt 0 ]; then
  "$HERE/interfaces.sh" --runtime "${RWF:-$rt}" ${TWF:+--tensorfs "$TWF"} ${PKGS:+--packages "$PKGS"} --out interfaces "${GATE_PKGS[@]}" > gate-packages.txt 2>&1
  gate_refused=$(grep -E '^FAIL [^ :]+/[^ :]+:' gate-packages.txt | cut -c1-160 | paste -sd';')
  gate_read=$(grep -cE '^ok   [^ :]+/[^ :]+:' gate-packages.txt)
  if [ -z "$gate_refused" ] && [ "$gate_read" = "${#GATE_PKGS[@]}" ]; then
    expect gate-packages PASS "$gate_read of ${#GATE_PKGS[@]} described on Runtime $rt"
  else
    expect gate-packages FAIL "${gate_refused:-$gate_read of ${#GATE_PKGS[@]} described: $(tail -n 2 gate-packages.txt | paste -sd' ')}"
  fi
fi
# The candidate's attention table: served.py holds every unpinned cell's kernels to it (xs-171).
[ -z "$RWF" ] || unzip -p "$RWF" cozy_runtime/internal/attention_table.json > attention-table.json 2>/dev/null || rm -f attention-table.json
# The set the verdict is for (verify.sh, promote.sh): each candidate's version, as the machine reports it, and digest.
# Components with no candidate are not named: a --before FILE may move them on its SKU only.
LABEL=cozy$v-rt$rt-tfs$tfs${PKGS:+-packages$(git -C "$PKGS" rev-parse --short HEAD)}${MODELS:+-models$(cksum <<< "$MODELS" | cut -d' ' -f1)}
echo "$LABEL" > label; log "gate $LABEL"
digest() { [ ! -f "$1" ] || sha256sum "$1" | cut -d' ' -f1; }  # a release by number has no file here
jq -n --arg label "$LABEL" --arg cozy "${TDF:+$v}" --arg runtime "${RWF:+$rt}" --arg tensorfs "${TWF:+$tfs}" --arg cozy_sha256 "$(digest "$TDF")" \
  --arg runtime_wheel "$(basename "${RWF:-}")" --arg runtime_sha256 "$(digest "$RWF")" --arg tensorfs_wheel "$(basename "${TWF:-}")" \
  --arg tensorfs_sha256 "$(digest "$TWF")" --arg models "${MODELS//,/ }" --arg packages_ref "${PKGS:+$(git -C "$PKGS" rev-parse HEAD)}" \
  -S '$ARGS.named | .models |= (split(" ") | map(select(. != "")) | sort)' > candidate.json
printf '%s\n' ${SUITES//,/ } > suites
printf '%s\n' ${ONLY//,/ } > only  # what --only chose, for a suite's check.py (empty: everything)
# What --skip-unchanged versions a cell by (ledger.py built): the software the machine reported, and this SKU's recorded rows.
jq -n --arg cozy "$v" --arg runtime "$rt" --arg tensorfs "$tfs" '$ARGS.named' > reported.json
if [ -n "$SKIP_UNCHANGED" ] && ! timeout 600 python3 -I "$HERE/ledger.py" query --sku "$SKU" > ledger-recorded.jsonl 2> ledger-recorded.err; then
  log "skip-unchanged: no ledger to read, every cell runs: $(tail -c 300 ledger-recorded.err)"; : > ledger-recorded.jsonl
fi
# A cell's request names the code that makes it (ledger.py ask --harness): its suite's scripts, or its product's function.
for s in ${SUITES//,/ }; do
  SUITE=$s HARNESS=$(cat "$HERE/suites/$s"/*.sh | sha256sum | cut -c1-32)
  . "$HERE/suites/$s/cells.sh"
done
# More cells (`--cells FILE`): `name<TAB>target<TAB>args`, args expanded here ($SCENE, $CHAR, $R, $K, $M, $CLI ...).
for f in "${EXTRA[@]}"; do
  [[ $f == *.sh ]] && continue
  SUITE=cells:${f##*/} HARNESS=$(sha256sum < "$f" | cut -c1-32)
  while IFS=$'\t' read -r name target args; do
    [ -n "$name" ] && [ "${name:0:1}" != "#" ] && eval "cell \"\$name\" \"\$target\" $args"
  done < "$f"
done
# A --cells FILE ending in .sh is sourced last, for cells that change the machine between them.
for f in "${EXTRA[@]}"; do [[ $f != *.sh ]] || { SUITE=cells:${f##*/} HARNESS=$(sha256sum < "$f" | cut -c1-32); . "$f"; }; done
for s in "${SKIP_ORDER[@]}"; do
  [ -z "${SKIPPED[$s]:-}" ] || printf '%s\t%s\t%s\n' "$s" "${SKIPPED[$s]%%$'\x1f'*}" "${SKIPPED[$s]##*$'\x1f'}" >> skipped.tsv
done
end_it
uv run -q --no-project --with pillow --with numpy --with torch --with transformers --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match python -I "$HERE/analyze.py" "$OUT" "$SKU" "$B/gate-$BK.json" | tee verdict.txt
verdict=${PIPESTATUS[0]}
# The benchmark ledger (ledger.py): a row per package run into ledger.jsonl, each with its cell's verdict (what
# --skip-unchanged stands on), appended to the tracker's benchmarks/ where this machine can push (CI: the
# TRACKER_LEDGER_KEY deploy key). A suite that caps VRAM itself leaves its rows' cap unsaid: the records do not carry it.
# Each --packages package a cell ran, described on the machine's Runtime (interfaces.sh: no GPU, seconds a package), so a row's
# shape takes the function's own defaults for what its request left out (ledger.py defaults).
if [ -n "$PKGS" ]; then
  ran=$(jq -r 'objects | .target // empty' ./*.json 2> /dev/null | sed -n 's#^local/\([^/@]*\)/.*#\1#p' | sort -u)
  dirs=(); for p in $ran; do [ -f "$PKGS/$p/pyproject.toml" ] && [ ! -f "interfaces/$p.json" ] && dirs+=("$PKGS/$p"); done
  [ ${#dirs[@]} = 0 ] || "$HERE/interfaces.sh" --runtime "${RWF:-$rt}" ${TWF:+--tensorfs "$TWF"} --packages "$PKGS" --out interfaces "${dirs[@]}" \
    > interfaces.log 2>&1 || log "ledger: not every package described for its defaults: $(grep -E '^FAIL' interfaces.log | head -3 | paste -sd';')"
fi
ledger_cap=off
for s in ${SUITES//,/ }; do ! grep -qs -- --gpu-memory-limit "$HERE/suites/$s/cells.sh" || ledger_cap=; done
{ python3 -I "$HERE/ledger.py" rows "$OUT" --sku "$SKU" --source "$([ "$SUITES" = bench ] && echo bench || echo gate)" ${PKGS:+--packages "$PKGS"} \
    ${ledger_cap:+--cap "$ledger_cap"} > ledger.jsonl && timeout 600 python3 -I "$HERE/ledger.py" append ledger.jsonl; } > ledger.log 2>&1 ||
  log "ledger: rows kept in ledger.jsonl for ledger.py backfill: $(tail -c 300 ledger.log)"
[ "$verdict" = 0 ] || exit 1
# A PASS hands the next gate new references of the same shape: this Klein image and 3 s of this H3 video.
if [ -z "$ONLY" ] && [ -n "$K" ] && [ -n "$CLIP" ]; then
  rm -f "$B/ref-$SKU".* && cp "$K" "$B/ref-$SKU.${K##*.}"
  nice -n 19 ffmpeg -v error -y -i "$CLIP" -t 3 -an -c:v libx264 -pix_fmt yuv420p "$B/ref-$SKU-clip.mp4"
fi
[ -z "$PUBLISH" ] || "$HERE/publish.sh" "$OUT" "$BK" | tee -a gate.log
