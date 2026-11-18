#!/usr/bin/env bash
# The `cli` suite: cozy as a person uses it on a computer with no GPU, Linux, macOS or Windows. Install,
# status, the local machine, the candidates through `cozy machine update local` (cozy doctor restarts the
# installer's Calcifer on them and must find everything healthy), a weightless request through them, a real
# BiRefNet removal on the CPU from a YAML request, run ls/show, a second executor (the machine restarted)
# with an --file input, a stuck Calcifer that cozy doctor restarts, and removal as the README says. Where the OS
# runs no models itself (macOS, Windows: lib.sh's LOCAL), what needs no machine, every local verb refused, and the
# rest of that list but the machine. On every OS, the page Calcifer serves (web_serves, and web.sh's suite in its own shards).
# A broken step is recorded and the suite goes on, so one run reports all of them.
# --shard runs one of `shards` below after the same start, each on its own runner: e2e.yaml checks coverage over
# all their calls. Whole, the suite checks it itself.
#   e2e/cli/run.sh --out DIR [--shard NAME]: NAME is a case below, or web-<cell> for web/<cell>.spec.js alone (else a web/<cell>.js
#                  outside the suite, by hand)
#                  [--tensord F|V] [--tensorfs F|V] [--runtime F|V] [--packages DIR]
. "$(dirname "$0")/../lib.sh"
parse "$@"
. "$(dirname "$0")/commands.sh"
. "$(dirname "$0")/lifetime.sh"
. "$(dirname "$0")/asleep.sh"
. "$(dirname "$0")/lines.sh"
. "$(dirname "$0")/estimate.sh"
. "$(dirname "$0")/ondemand.sh"
. "$(dirname "$0")/disk.sh"
. "$(dirname "$0")/control.sh"
. "$(dirname "$0")/project.sh"
. "$(dirname "$0")/web.sh"
. "$(dirname "$0")/projectdb.sh"
. "$(dirname "$0")/statedb.sh"
. "$(dirname "$0")/projectvault.sh"
. "$(dirname "$0")/machineset.sh"
. "$(dirname "$0")/rental.sh"
. "$(dirname "$0")/fallback.sh"
. "$(dirname "$0")/retry.sh"
. "$(dirname "$0")/previews.sh"
. "$(dirname "$0")/released.sh"
. "$(dirname "$0")/installed.sh"
. "$(dirname "$0")/coming.sh"
. "$(dirname "$0")/slow.sh"
. "$(dirname "$0")/oldtakes.sh"
. "$(dirname "$0")/selfupdate.sh"
. "$(dirname "$0")/idle.sh"
. "$(dirname "$0")/plan.sh"
. "$(dirname "$0")/prefetch.sh"
. "$(dirname "$0")/render.sh"
. "$(dirname "$0")/source.sh"
. "$(dirname "$0")/envcost.sh"
. "$(dirname "$0")/notraces.sh"
. "$(dirname "$0")/egress.sh"
. "$(dirname "$0")/stuck.sh"
. "$(dirname "$0")/rentalself.sh"
. "$(dirname "$0")/holdwins.sh"
. "$(dirname "$0")/rcmoves.sh"
. "$(dirname "$0")/anyplaces.sh"
. "$(dirname "$0")/reports.sh"
. "$(dirname "$0")/thumbs.sh"
. "$(dirname "$0")/endedlogs.sh"
. "$(dirname "$0")/since.sh"
. "$(dirname "$0")/fresh.sh"
. "$(dirname "$0")/typedcalls.sh"
. "$(dirname "$0")/harness.sh"
. "$(dirname "$0")/devstart.sh"
. "$(dirname "$0")/standing.sh"
. "$(dirname "$0")/llm.sh"
. "$(dirname "$0")/hubdown.sh"
. "$(dirname "$0")/overhead.sh"
. "$(dirname "$0")/walheld.sh"
. "$(dirname "$0")/installfail.sh"
. "$(dirname "$0")/grants.sh"
. "$(dirname "$0")/heldmemo.sh"
. "$(dirname "$0")/benchfields.sh"

# This proof owns its foreground Calcifer. Keep it out of the ordinary raw-log/body
# collectors and never emit its private CLI data.
if [ "$SHARD" = containment ] || [ "$SHARD" = containment-web ]; then
  user_services
  step install; install_cozy
  step candidates; candidates
  systemctl --user stop cozy-calcifer.service
  mkdir -p "$OUT/containment"
  python3 - "$HOME/.cozy/bin/cozy" "$OUT/containment/ready.json" "$SHARD" "${CAND_RT:-}" "${CAND_TFS:-}" <<'PY'
import hashlib, json, sys
from pathlib import Path
binary, ready = map(Path, sys.argv[1:3])
ready.write_text(json.dumps({"ready": True, "native_execution": sys.argv[3] == "containment", "remote_cpu": sys.argv[3] == "containment-web", "runtime": sys.argv[4], "tensorfs": sys.argv[5], "development_web": True, "sha256": hashlib.file_digest(binary.open("rb"), "sha256").hexdigest()}))
PY
  exec uv run --no-project "$here/containment/run.py" \
    --ready-file "$OUT/containment/ready.json" --out "$OUT/containment"
fi

start() {
step install; install_cozy
# The newest release makes its project before the candidate's first start: Calcifer's store is one way (released.sh).
[[ $parts != *released_project* ]] || { user_services; released_made; }
run_project "$OUT/project" || fail "project initialization failed"
user_services
step status; fixture_calcifer | tee "$OUT/status.json"
[ -z "$LOCAL" ] || { step "the local machine"; machine_ready; }
[ "$SHARD" != commands ] || { version_skew; busy_skew; }
step candidates; candidates
[ "$SHARD" != commands ] || { kept_calcifer; explicit_restart; idle_restart; }
step doctor; cozy --json doctor > "$OUT/doctor.json" || check "cozy doctor is not healthy: $(grep -o '"state": *"PROBLEM[^"]*"' "$OUT/doctor.json" | head -3)"
# web_serves reads what the gate costs from Calcifer's Server-Timing, which it sends only with its diagnostics on (cl-985); coming keeps
# its project's walk log (.vault-calcifer/diagnostics/walk.log) with them on, and so does a failed web cell (fixtures.js `leftovers`):
# without them a web lane's artifact held nothing of what Calcifer planned or installed (account-rent, e2e 44011938933).
case $SHARD in projectvault | projectvault-static | prefetch | projectvault-unstarted | projectvault-lock-hung | plan | plan-resent | queue | stuck | coming | thumbs | disk-room) calcifer_diagnostics ;; *) [[ " $(echo $parts) " != *" web_serves "* && " $(echo $parts) " != *" web_lane "* && " $(echo $parts) " != *" web_alone "* ]] || calcifer_diagnostics ;; esac
}

# A vault failure names its reason, and web_serves reads the gate's Server-Timing: Calcifer started again with config.toml's
# calcifer.diagnostics (tests only), its warnings in calcifer/diagnostics.log, which the job collects with the other logs; each
# project's walk keeps its decisions in its own storage (.vault-calcifer/diagnostics/walk.log).
calcifer_diagnostics() {
  local config=$HOME/.cozy/config.toml
  awk '/^diagnostics *=/ { next } { print } /^\[calcifer\]/ { print "diagnostics = true"; put = 1 } END { if (!put) printf "\n[calcifer]\ndiagnostics = true\n" }' "$config" > "$config.next" && mv "$config.next" "$config"
  # `cozy restart`, not a signal: Git Bash's kill reaches no Windows pid (cl-989).
  cozy --json restart > "$OUT/diagnostics-restart.json" 2>&1 || fail "Calcifer did not start again with its diagnostics: $(tail -c 300 "$OUT/diagnostics-restart.json")"
  [ -f "$HOME/.cozy/calcifer/diagnostics.log" ] || fail "Calcifer kept no diagnostics log"
}

# The candidate set end to end: a request through TensorD, the Runtime and TensorFS to the reply, no model.
weightless() {
step "a weightless request"
text=e2e-$RANDOM$RANDOM back=''
for ((i = ${#text} - 1; i >= 0; i--)); do back+=${text:i:1}; done
# Local code spelled as this OS spells paths (`.\weightless\reverse` on Windows), and `..` is a path too.
spelled=./weightless/reverse
[ "${RUNNER_OS:-}" != Windows ] || spelled='.\weightless\reverse'
if (cd "$here" && cell weightless "$spelled" "text=$text"); then
  grep -q "$back" "$OUT/weightless.ndjson" || check "weightless: the reply is not $back"
fi
(in_project "$RUN_PROJECT" --json run "$here/weightless/e2e_weightless/.." --describe --on local > "$OUT/parent.json" 2> "$OUT/parent.err") \
  || check "cozy run .. did not describe the package above: $(tail -c 300 "$OUT/parent.err")"

# An idle executor killed is reaped at once (gone from ps, no zombie), and the next request works.
step "a killed idle executor"
if executor_reaped; then
  if (cd "$here" && cell reaped ./weightless/reverse "text=$text"); then
    grep -q "$back" "$OUT/reaped.ndjson" || check "reaped: the reply is not $back"
  fi
fi
}

# A script is an ordinary one-file package (xs-099): it and the same file in a package folder describe alike but for
# their names, both run on the CPU, and its function's `accelerator=True` is taken (the GPU when there is one).
script_package() {
step "a script is a package"
script=$here/script/words.py folder=$OUT/words-package
mkdir -p "$folder" && cp "$script" "$folder/words.py"
cat > "$folder/pyproject.toml" <<'TOML'
[project]
name = "words-package"
version = "0.0.0"
requires-python = ">=3.12"
dependencies = ["cozy-runtime>=0.30", "msgspec>=0.19"]

[project.entry-points."cozy.application"]
default = "words:app"

[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
only-include = ["words.py"]
TOML
for form in script folder; do
  at=${!form}
  cozy --json run "$at" --describe --on local > "$OUT/describe-$form.json" 2> "$OUT/describe-$form.err" || check "cozy run $form --describe failed: $(tail -c 300 "$OUT/describe-$form.err")"
  cozy run "$at" --describe --on local 2>> "$OUT/describe-$form.err" | sed "s#local/words-package/#local/words/#g" > "$OUT/describe-$form.txt" || check "cozy run $form --describe (text) failed"
done
cmp "$OUT/describe-script.json" "$OUT/describe-folder.json" || check "a script's --describe --json differs from its package folder's"
cmp "$OUT/describe-script.txt" "$OUT/describe-folder.txt" || check "a script's --describe differs from its package folder's (but for the name)"
grep -q '"text"' "$OUT/describe-script.json" || check "the script's description names no text input"
for form in script folder; do
  if cell "words-$form" "${!form}" "text=one two three $RANDOM"; then
    grep -q '"words": *4' "$OUT/words-$form.ndjson" || check "words-$form: the reply is not 4 words"
  fi
done
# accelerator=True is the default's GPU-when-there-is-one: an interface writes only `false`.
# A project's runs keep their interfaces inside it (.vault-calcifer); a call outside any project keeps them in the home.
kept=$(ls "$RUN_PROJECT"/.vault-calcifer/packages/local/words/*.json ~/.cozy/packages/local/words/*.json 2> /dev/null | head -1 || true)
[ -n "$kept" ] && ! grep -q '"accelerator":false' "$kept" || check "the script's interface is not accelerator=True (${kept:-none kept})"
}

# The shared image contract's canvas envelope (cozy-runtime #1830): an output ratio from 1:16 through 16:1 runs and its
# canvas stays inside it; one outside is refused while the request decodes, before the function runs.
image_ratio() {
step "image ratios"
ratio=$here/script/ratio.py
# Past 16:1 a ratio holds there with a warning (xs-149).
for r in 16:1 1:16 32000:2000 17:1 1:17 32768:32; do
  name=ratio-${r/:/-}
  if cell "$name" "$ratio" "prompt=ratio $RANDOM" "aspect_ratio=$r"; then
    w=$(grep -o '"width": *[0-9]*' "$OUT/$name.ndjson" | tail -1 | grep -o '[0-9]*$')
    h=$(grep -o '"height": *[0-9]*' "$OUT/$name.ndjson" | tail -1 | grep -o '[0-9]*$')
    { [ -n "$w" ] && [ -n "$h" ] && [ "$w" -le $((16 * h)) ] && [ "$h" -le $((16 * w)) ]; } || check "$name: canvas ${w:-?}x${h:-?} is not within 16:1"
    echo "$name: canvas ${w}x${h}"
  fi
done
# What a function doesn't take is said, and the run goes on: these are no input of `ImageRequest`.
if cell ratio-unknown "$ratio" "prompt=ratio $RANDOM" negative_prompt=blurry guidance:=3 prompt_upsampling:=true; then
  for field in guidance negative_prompt prompt_upsampling; do
    grep -q "has no input $field" "$OUT/ratio-unknown.ndjson" "$OUT/ratio-unknown.err" \
      || check "ratio-unknown: $field, which it doesn't take, isn't said"
  done
fi
}

# An observation keeps eight fields (xs-220, hack audit runtime #12; xs-142): a row with more keeps its first eight and says, in a
# warn log row, which it dropped, never cutting them silently; once for its name, however often it is logged.
observation_cap() {
step "an observation past its field cap says which fields it dropped"
cell observed-cap "$here/script/observed.py" times:=3 || return 0
local logs='[inputs | select(.type? == "run.log")]'
grep '^{' "$OUT/observed-cap.ndjson" | jq -en "$logs | any(.text | startswith(\"many fields field_0=0\"))" > /dev/null \
  || { check "observed-cap: its log row isn't in the run's lines"; return 0; }
grep '^{' "$OUT/observed-cap.ndjson" | jq -en "$logs | map(select((.level == \"warn\" or .level == \"warning\")
    and (.text | startswith(\"many fields: 10 fields, past the 8 a row keeps\")) and (.text | contains(\"dropped=field_8,field_9\")))) | length == 1" > /dev/null \
  || check "observed-cap: not exactly one warn line naming the dropped fields for its three rows: $(grep '^{' "$OUT/observed-cap.ndjson" | jq -cn "$logs | map({level, text})" | head -c 600)"
}

# An on-demand model slot whose model the Hub doesn't have (xs-186): a request that never reads it completes, and one that
# reads it is refused with one line naming the slot, the model and why.
lazy_slots() {
step "an on-demand slot whose model the Hub lacks"
local lazy=$here/script/lazy.py said
if cell lazy-unused "$lazy" use:=false; then
  grep -q '"used": *false' "$OUT/lazy-unused.ndjson" || check "lazy-unused: the reply is not used=false"
fi
ALLOW='extra: e2e/absent@0.1.0: ' cell lazy-read "$lazy" use:=true || return 0
said=$(run_get "$OUT" lazy-read '[.reason.code, .reason.message] | join(" ")')
echo "lazy-read: $(run_get "$OUT" lazy-read .status): $said"
[ -f "$OUT/lazy-read.refused" ] && [[ $said == *" extra: e2e/absent@0.1.0: "* ]] \
  || check "lazy-read: reading the slot did not fail naming it, its model and why: ${said:-nothing}"
}

# Describe reads a checkout's editable install statically (direct_url.json and .pth paths, never their code).
describe() {
step "describe"
cozy --json run "$(birefnet)" --describe > "$OUT/describe.json" 2> "$OUT/describe.err" || check "cozy run $(birefnet) --describe failed: $(tail -c 300 "$OUT/describe.err")"
# (`--describe` prints its table even under --json.)
grep -Eq '(^|[[:space:]"])image("|:)' "$OUT/describe.json" || check "the description of $(birefnet) names no image input"
}

# The forward pass (~190 s on a runner's two cores) runs when the change can alter it (--model).
# run_flags separately checks BiRefNet preparation through the warming API.
first_run() {
[ -n "$MODEL" ] || { echo "BiRefNet's forward pass: not selected (ci/affected's model)"; return 0; }
step "BiRefNet on the CPU, from a YAML request"
dog=$(picture dog1.jpg)
# The request file names its image relative to itself, as a person writes one beside their files.
cp "$dog" "$OUT/request-dog.jpg"
printf 'image: request-dog.jpg\n' > "$OUT/request.yaml"
if cell first "$(birefnet)" --input "$OUT/request.yaml"; then white_background "$(output first webp)" "$dog" || check "first: not a background removal"; fi
first=$(cat "$OUT/first.number")
if [ "$first" != none ]; then
  grep -q '"number": *'"$first" "$OUT/first.json" || check "cozy run watch $first does not show it"
  cozy --json run ls > "$OUT/runs.json" || check "cozy run ls failed"
  grep -Eq "\"number\": *$first([^0-9]|\$)" "$OUT/runs.json" || check "cozy run ls does not list run $first"
fi
phases first
quiet first
}

# phases <cell>: every stage the cell's run went through is in the page's words (web/app/src/panels/runs/stages.json, which the
# release gate reads too), its executor's start or load is said before its work, an install says its steps in words, and a download
# counts its bytes (cl-921). Its phases, in the page's words, land in $OUT/<cell>.phases.
phases() {
[ -s "$OUT/$1.ndjson" ] || return 0
python3 "$E2E/cli/stages.py" "$OUT/$1.ndjson" "$E2E/../web/app/src/panels/runs/stages.json" > "$OUT/$1.phases" 2>&1 \
  || check "phases of $1: $(grep PROBLEM "$OUT/$1.phases" | head -5 | paste -sd';' -)$(tail -n 2 "$OUT/$1.phases" | grep -v PROBLEM)"
cat "$OUT/$1.phases"
}

# quiet <cell>: a run whose fallbacks the Runtime caught and recovered from warns of nothing (cl-921, cozy-runtime #2145): no warning
# line in its log, none on its record and no `warn` adjustment. BiRefNet's fp16 weights computed in float32 on the CPU was one (cr-247).
quiet() {
[ -s "$OUT/$1.ndjson" ] || return 0
local said
said=$(grep '^{' "$OUT/$1.ndjson" | jq -c 'select(.type == "run.log" and (.level == "warn" or .level == "warning" or .level == "error")) | .text' | head -3)
[ -z "$said" ] || check "quiet $1: its log warned: $said"
J '(.warnings // []) | length == 0' "$OUT/$1.json" || check "quiet $1: its record warns: $(jq -c .warnings "$OUT/$1.json")"
J '[.adjustments[]? | select(.kind == "warn")] | length == 0' "$OUT/$1.json" \
  || check "quiet $1: a warn adjustment: $(jq -c '[.adjustments[]? | select(.kind == "warn")]' "$OUT/$1.json")"
}

# The restarted machine runs a request with a file input in a new executor (weightless: the first run loads weights).
second_executor() {
step "a second executor"
machine_stop || check "the local machine did not stop"
machine_ready
note=$OUT/second-note.txt; echo "second $RANDOM" > "$note"
(cd "$here" && cell second ./weightless/fidelities --file "notes=$note") || true

step "Calcifer reaps the machine it started"; machine_reaped
step "a restarted Calcifer adopts the machine"; calcifer_restart_adopts
}

# bounded_cell <seconds> <name> <target> <inputs...>: `cell`, in $here, still going after <seconds> is said (its events, its
# record, its follower) and ended: a hang after a Calcifer restart fails the step, never the suite.
bounded_cell() {
  local limit=$1 name=$2 job pid n began=$SECONDS; shift 2
  (cd "$here" && cell "$name" "$@") & job=$!
  while kill -0 "$job" 2> /dev/null && [ $((SECONDS - began)) -lt "$limit" ]; do sleep 1; done
  if kill -0 "$job" 2> /dev/null; then
    pid=$(cat "$OUT/$name.pid" 2> /dev/null) n=$(cat "$OUT/$name.number" 2> /dev/null)
    echo "$name: run ${n:-none}'s cell still going after $limit s; its follower ${pid:-?} $([ -n "$pid" ] && kill -0 "$pid" 2> /dev/null && echo runs || echo exited)"
    echo "  events: $(grep '^{' "$OUT/$name.ndjson" 2> /dev/null | jq -r '.type' 2> /dev/null | uniq -c | tr -s ' \n' ' ')"
    echo "  last: $(grep '^{' "$OUT/$name.ndjson" 2> /dev/null | tail -n 3 | jq -c '{type, status: .run.status, machine_state: .run.machine_state, reason}' 2> /dev/null | tr '\n' ' ')"
    echo "  stderr: $(tail -n 3 "$OUT/$name.err" 2> /dev/null | cut -c1-300 | tr '\n' ' ')"
    echo "  record: $(cozy --json run watch "${n:-0}" --once 2> /dev/null | jq -c '{status, machine_state, waiting, reason: .reason.code}' 2> /dev/null)"
    [ -z "$pid" ] || echo "  process: $(grep -E '^(State|voluntary_ctxt|nonvoluntary_ctxt)' "/proc/$pid/status" 2> /dev/null | tr -s '\t\n' ' ') wchan $(cat "/proc/$pid/wchan" 2> /dev/null) cpu $(ps -o time= -p "$pid" 2> /dev/null)"
    [ -z "$pid" ] || kill "$pid" 2> /dev/null || true
    kill "$job" 2> /dev/null || true
    wait "$job" 2> /dev/null || true
    check "$name: run ${n:-none}'s cell did not end in $limit s"
    return 1
  fi
  wait "$job"
}

# After the other parts, as these stop Calcifer, and not straight after calcifer_restart_adopts: systemd starts a
# unit at most five times in 10 s (run 40132725041: doctor's restart was refused).
calcifer_faults() {
if [ -n "$LOCAL" ]; then
  step "Calcifer stopped under the machine it started"
  if calcifer_orphaned; then
    bounded_cell 300 after-orphan ./weightless/reverse "text=orphan$RANDOM" || check "no run went after cozy doctor recovered Calcifer"
  fi
fi

step "a stuck Calcifer"
if calcifer_stuck; then
  if [ -n "$LOCAL" ]; then
    bounded_cell 300 after-stuck ./weightless/reverse "text=after$RANDOM" || check "no run went after cozy doctor restarted Calcifer"
  else
    fixture_calcifer | jq -e '.calcifer.running' > /dev/null || check "Calcifer does not answer after cozy doctor restarted it"
  fi
fi
}

# cl-885: `cozy run watch` of a run going on outlives Calcifer restarts, the first by a Calcifer whose lock record lands 5 s late (a busy
# disk, slow-record.c): it reconnects on the new record and reaches the run's end. A Calcifer that answered before its record landed refused
# the watch's last bearer while there was no record to find, and the watch ended ("Calcifer's API needs the bearer from its lock record").
# Each run record the watch was sent names the run's project as GET's does, and `cozy run ls`, open on a terminal through the restarts,
# lists the run and opens it by its project's route (cl-885: the stream's records named none, so a read built from them asked /v1/runs).
watch_restart() {
[ "$RUNNER_OS" = Linux ] || return 0
step "a run watched across Calcifer restarts, one whose lock record lands 5 s late (cl-885)"
local holder=$HOME/.cozy/calcifer/calcifer.lock.holder dropin=$HOME/.config/systemd/user/cozy-calcifer.service.d/cl885-slow-record.conf
local n pid submitter watcher lister code=0 slowed once
cc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC -o "$OUT/slow-record.so" "$here/slow-record.c" -ldl || { check "watch restart: slow-record.c didn't build"; return; }
(cd "$here" && in_project "$RUN_PROJECT" --json run "$here/weightless/wait" seconds:=45 --on local > "$OUT/watched-run.ndjson" 2> "$OUT/watched-run.err") & submitter=$!
for _ in $(seq 240); do n=$(grep -m1 -oE '"number": *[0-9]+' "$OUT/watched-run.ndjson" | grep -oE '[0-9]+$') && break; sleep 0.5; done
[ -n "$n" ] || { check "watch restart: the run never began: $(tail -c 300 "$OUT/watched-run.err")"; wait "$submitter" || true; return; }
# Its number names a run of its project: watched from there.
(cd "$RUN_PROJECT" && timeout 600 cozy --json run watch "$n") > "$OUT/watch.ndjson" 2> "$OUT/watch.err" & watcher=$!
for _ in $(seq 60); do [ -s "$OUT/watch.ndjson" ] && break; sleep 0.5; done
(cd "$RUN_PROJECT" && exec python3 "$here/project/terminal.py" "$OUT/watch-ls.screen" "$COZY" run ls) > /dev/null 2>&1 & lister=$!
soon screen_says "$OUT/watch-ls.screen" 'TARGET' || check "watch restart: cozy run ls drew nothing"
for slow in yes no; do
  pid=$(jq -r .pid "$holder")
  if [ "$slow" = yes ]; then
    mkdir -p "${dropin%/*}" && printf '[Service]\nEnvironment=LD_PRELOAD=%s\n' "$OUT/slow-record.so" > "$dropin"
  else
    rm -f "$dropin"
  fi
  systemctl --user daemon-reload && systemctl --user restart cozy-calcifer || check "watch restart: systemctl --user restart cozy-calcifer failed"
  for _ in $(seq 120); do [ "$(jq -r .pid "$holder" 2> /dev/null)" != "$pid" ] && [ -s "$holder" ] && break; sleep 0.5; done
  [ "$(jq -r .pid "$holder" 2> /dev/null)" != "$pid" ] || check "watch restart: no new Calcifer's record 60 s after a restart"
done
# Calcifer's start steps are in its closed health log.
slowed=$(grep -a 'started step="record"' "$HOME/.cozy/calcifer/health.log" 2> /dev/null | tail -2 | head -1 | grep -oE 'ms=[0-9]+' | cut -d= -f2) || slowed=
[ "${slowed:-0}" -ge 4000 ] || check "watch restart: the first restart's record wasn't slowed (record step ${slowed:-?} ms): the cell proves nothing"
wait "$watcher" || code=$?
[ "$code" = 0 ] && J -s 'any(.[]; .type == "run.completed" and .run.status == "completed")' "$OUT/watch.ndjson" \
  || check "watch restart: the watch of run $n didn't reach its end (exit $code): $(tail -c 300 "$OUT/watch.ndjson") $(tail -c 300 "$OUT/watch.err")"
once=$(in_project "$RUN_PROJECT" --json run watch "$n" --once) && J '.status == "completed"' <<< "$once" || check "watch restart: run $n did not complete"
jq -se --argjson got "${once:-null}" 'map(select(.run)) | length > 0 and all(.run.project_id == $got.project_id and .run.project == $got.project)' \
  "$OUT/watch.ndjson" > /dev/null && J '.project_id' <<< "$once" \
  || check "watch restart: the stream's run records don't name run $n's project as GET does ($(jq -c '{project_id, project}' <<< "${once:-null}")): $(jq -sc 'map(select(.run) | .run | {project_id, project}) | unique' "$OUT/watch.ndjson")"
# Enter on the newest row, run $n, opens it as `cozy run watch` does; q goes back, and q again quits.
soon screen_says "$OUT/watch-ls.screen" "^ *[A-Z][A-Z0-9]*-$n .* completed" || check "watch restart: cozy run ls past the restarts doesn't list run $n completed: $(head -5 "$OUT/watch-ls.screen")"
kill -USR1 "$lister" 2> /dev/null || true
soon screen_says "$OUT/watch-ls.screen" "cozy run watch [A-Z][A-Z0-9]*-$n " && soon screen_says "$OUT/watch-ls.screen" 'completed' \
  && ! screen_says "$OUT/watch-ls.screen" 'no such run|run_not_found' \
  || check "watch restart: cozy run ls didn't open run $n: $(head -8 "$OUT/watch-ls.screen")"
kill "$lister" 2> /dev/null || true
soon screen_says "$OUT/watch-ls.screen" 'TARGET' || true
kill "$lister" 2> /dev/null || true
code=0; wait "$lister" || code=$?
[ "$code" = 0 ] || check "watch restart: cozy run ls exited $code on q"
wait "$submitter" || true
}

# cl-1028: a plaintext project's run going when Calcifer restarts, its client gone and nothing opening the project, is taken up by the
# next Calcifer at start and settles in its project.db. One that took up only its own runs left it `accepted` until something opened the
# project (containment dropped the global walking flag, 2969bb2ca). The project is read from its file alone: any cozy command would open it.
restart_resumes() {
[ "$RUNNER_OS" = Linux ] || return 0
step "a project's run going across a Calcifer restart, its client gone, settles with nothing opening the project (cl-1028)"
local holder=$HOME/.cozy/calcifer/calcifer.lock.holder db=$RUN_PROJECT/project.db n client pid state=
(cd "$RUN_PROJECT" && exec cozy --json run "$here/weightless/wait" seconds:=30 --on local) > "$OUT/resume-run.ndjson" 2> "$OUT/resume-run.err" & client=$!
for _ in $(seq 240); do grep -q '"run.in_progress"' "$OUT/resume-run.ndjson" 2> /dev/null && break; sleep 0.5; done
n=$(grep -m1 -oE '"number": *[0-9]+' "$OUT/resume-run.ndjson" | grep -oE '[0-9]+$') || n=
grep -q '"run.in_progress"' "$OUT/resume-run.ndjson" && [ -n "$n" ] \
  || { check "restart resumes: the run never went: $(tail -c 300 "$OUT/resume-run.err")"; kill -9 "$client" 2> /dev/null; return; }
sleep 2
kill -9 "$client" 2> /dev/null; wait "$client" 2> /dev/null || true
pid=$(jq -r .pid "$holder")
systemctl --user restart cozy-calcifer || check "restart resumes: systemctl --user restart cozy-calcifer failed"
for _ in $(seq 120); do [ "$(jq -r .pid "$holder" 2> /dev/null)" != "$pid" ] && [ -s "$holder" ] && break; sleep 0.5; done
for _ in $(seq 150); do
  state=$(python3 -c 'import sqlite3, sys
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True, timeout=5)
print("/".join(map(str, c.execute("SELECT state, status FROM runs WHERE number = ?", (int(sys.argv[2]),)).fetchone() or ())))' "$db" "$n" 2> /dev/null) || state=
  [ "${state%%/*}" = settled ] && break
  sleep 1
done
[ "$state" = settled/completed ] \
  || check "restart resumes: run $n is ${state:-unread} 150 s after Calcifer restarted, with nothing opening its project: $(grep -a 'resum' "$HOME/.cozy/calcifer/health.log" 2> /dev/null | tail -3)"
}

# cl-716 B: a run followed while Calcifer restarts goes on being followed to its end; a burst of restarts past
# systemd's start limit (five in 10 s) leaves Calcifer startable by the next command. Last, as these stop Calcifer.
calcifer_restarts() {
[ "$RUNNER_OS" = Linux ] || return 0
step "a run followed across a Calcifer restart"
local code n
(cd "$here" && in_project "$RUN_PROJECT" run "$here/weightless/wait" seconds:=15 --on local > "$OUT/across.txt" 2>&1; echo $? > "$OUT/across.code") &
local follower=$!
for _ in $(seq 120); do n=$(grep -oE '^run [A-Z][A-Z0-9]*-[0-9]+ ' "$OUT/across.txt" | head -1 | cut -d' ' -f2) && [ -n "$n" ] && break; sleep 0.5; done
[ -n "$n" ] || check "across: the run never began"
systemctl --user restart cozy-calcifer || check "systemctl --user restart cozy-calcifer failed"
# Still following once the restarted Calcifer serves, then to the run's end: it says nothing of the restart itself (cl-1066).
local through=1
sleep 2; kill -0 "$follower" 2> /dev/null && through=0
wait "$follower" || true
code=$(cat "$OUT/across.code" 2>/dev/null) || code=
{ [ "$through" = 0 ] && [ "$code" = 0 ] && grep -qw completed "$OUT/across.txt"; } \
  || check "across: the follow of run ${n:-?} did not go on past the restart (alive after it: $through, exit $code): $(tail -c 300 "$OUT/across.txt")"
cozy --json run watch "$n" --once | J '.status == "completed"' || check "across: run $n did not complete"

step "a burst of Calcifer restarts past systemd's start limit"
for _ in 1 2 3 4 5 6 7; do systemctl --user restart cozy-calcifer > /dev/null 2>&1 || true; done
systemctl --user show -p Result --value cozy-calcifer > "$OUT/burst-result.txt" || true
echo "after the burst: $(cat "$OUT/burst-result.txt")"
cozy --json machine ls > "$OUT/burst-machines.json" 2> "$OUT/burst-machines.err" && fixture_calcifer | J '.calcifer.running == true' \
  || check "after a burst of restarts ($(cat "$OUT/burst-result.txt")), the next command did not start Calcifer: $(tail -c 300 "$OUT/burst-machines.err")"
bounded_cell 300 after-burst ./weightless/reverse "text=burst$RANDOM" || check "no run went after the burst of restarts"
}

update() { step update; update_to_newest; }
# Every log cozy wrote (Calcifer, TensorD, executors), before removal erases ~/.cozy: what a failed step left behind.
# As files, which e2e/publish can scrub.
logs() { step logs; mkdir -p "$OUT/cozy-logs"; (cd ~/.cozy && find . -name '*.log' -size -20M | tar -cf - -T - | (cd "$OUT/cozy-logs" && tar -xf -)) || true; }
remove() { logs; step "remove cozy"; remove_cozy; }

# Local code of one name at two paths, each saying which it is, run in turn: each runs its own, not the first's install (cl-733: a
# folder; cl-763: a script).
one_name_two_paths() {
step "one name at two paths"
local words at turn=0
words=$here/script/words.py
for at in 1 2; do
  mkdir -p "$OUT/paths/$at/one-name"
  sed "s/words=len(payload.text.split())/words=$at/" "$words" > "$OUT/paths/$at/one-name/one_name.py"
  cat > "$OUT/paths/$at/one-name/pyproject.toml" <<'TOML'
[project]
name = "one-name"
version = "0.0.0"
requires-python = ">=3.12"
dependencies = ["cozy-runtime>=0.30", "msgspec>=0.19"]

[project.entry-points."cozy.application"]
default = "one_name:app"

[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
only-include = ["one_name.py"]
TOML
done
for at in 1 2 1; do
  turn=$((turn + 1))
  if cell "folder-$turn" "$OUT/paths/$at/one-name" "text=turn $turn $RANDOM"; then
    grep -q "\"words\": *$at\b" "$OUT/folder-$turn.ndjson" || check "one package name at two paths: path $at ran another's code"
  fi
done
in_project "$RUN_PROJECT" --json package uninstall local/one-name --on local > "$OUT/uninstall-one-name.json" 2>&1 \
  || check "package uninstall local/one-name failed: $(tail -c 300 "$OUT/uninstall-one-name.json")"
for at in 1 2; do
  mkdir -p "$OUT/paths/$at/scripts"
  sed "s/words=len(payload.text.split())/words=$at/" "$words" > "$OUT/paths/$at/scripts/one_script.py"
done
for at in 1 2 1; do
  turn=$((turn + 1))
  if cell "script-$turn" "$OUT/paths/$at/scripts/one_script.py" "text=turn $turn $RANDOM"; then
    grep -q "\"words\": *$at\b" "$OUT/script-$turn.ndjson" || check "one script name at two paths: path $at ran another's code"
  fi
done
in_project "$RUN_PROJECT" --json package uninstall local/one_script --on local > "$OUT/uninstall-one-script.json" 2>&1 \
  || check "package uninstall local/one_script failed: $(tail -c 300 "$OUT/uninstall-one-script.json")"
}

# The web suite's lanes (cl-973), each a job of its own with its own Calcifer: their cells at once (web.sh's web_suite), balanced by
# measured time, longest first, one cell a line. A cell is web/<cell>.spec.js; its line is uncommented once it's written.
WEB_1=(
  picture-pending
  video
  incremental-video
  render
  upload
  mention
  box-actions
  timeline
  timeline-fields
  open
  gone
  references
  previews
  preview-pending
  play-link
  update
  spacing
  turbo-kept
  windows
  unchanged
  cut-again
)
WEB_2=(
  focus-controls
  fields
  timed-list
  layout
  type
  live
  delete-undo
  canvas-nav
  resize
  isolation
  input
  hover
  notes
  fullscreen
  llm-reads
  orbit
  tools-local
  zoom
  swap-words
  playback
  steady-face
  rule-loras
  shape-names
)
WEB_3=(
  focus
  focus-original
  tool-words
  create
  create-tools
  project-name
  takes
  unseen
  run-tiles
  no-overlap
  instant
  select
  move
  dblclick-text
  svg
  density
  keyboard
  steady
  rendering
  glloss
  llm
  hints
  focus-return
  focus-no-poster
  next-take-self
)
# The path of a computer with no GPU: the canvas in 2D (cl-1048), for the core cells (web.sh's lane `2d`; coordinator, 11-16).
WEB_2D=(
  create
  create-tools
  move
  open
  type
  focus
  upload
  resize
  nogpu
)
# Many videos playing at once, reading this runner's sockets: the job to itself, Chrome then Firefox, one at a time (web.sh's lane `media`).
WEB_MEDIA=(
  pieces
)
# The `@engines` cells in Firefox, and the vault (`@vault`), which needs the filesystem driver.
WEB_ENGINES=(
  upload
  type
  create
  create-tools
  move
  open
  vault
  tool-retry
  glloss
  keyboard
  input
  fullscreen
  play-link
)
# The `@engines` cells WebKit's own media stack must pass (web.sh's lane `webkit`): AVFoundation on a Mac.
WEB_WEBKIT=(
  incremental-video
)
# What stops, restarts or re-points Calcifer, or needs the job to itself (`@solo`), one at a time, with the filesystem driver.
WEB_SOLO=(
  open
  preview-reconnect
  machine-details
  gpu-gauges
  account-rent
  machine-tabs
  offline
  restart
  secret-account
  project-settings
  drawers
  locked-reveals
  p-code-only
  stop
  focus-fade
  tools-told
  vault-load
)
# The timing and memory cells, `@solo`, in 2D: a runner's software GL drawing the WebGL path with MSAA is no computer's path, and the 2D
# path is a computer with no GPU's (aa315b64, 11-16: large in 2D found a 1.1 MB-a-cycle heap leak).
WEB_2D_SOLO=(
  large
  opens
)
# macOS and Windows (the nightly): the `@engines` cells, WebKit's too on a Mac, and what the old native cells durable, see and undo
# checked (instant, canvas-nav, delete-undo), and opens on a Mac's real GL (Windows skips it). Their Hub has no packages (th-412: no
# machine there can publish a default's model), so layout, type and create, which list its tools, run on Linux alone (WEB_2, WEB_3).
WEB_NATIVE=(
  opens
  # offline: its step 5 renders on local, which macOS and Windows don't run (lib.sh's LOCAL)
  canvas-nav
  instant
  upload
  delete-undo
  move
  open
)
web_cells=()
web_lane() { web_suite "${SHARD#web-}" ${web_cells[@]+"${web_cells[@]}"}; }
# in_lanes <cell> <lane>...: whether one of those lists above runs <cell>.
in_lanes() {
  local cell=$1 lane cells
  shift
  for lane in "$@"; do
    eval "cells=\" \${$lane[*]-} \""
    case $cells in *" $cell "*) return 0 ;; esac
  done
  return 1
}

# Balanced by step times (runs 40128128311, 40132063815, 40132725041). A shard keeps its parts' order; whole, the suite runs every part.
case $SHARD in
  '') parts="
    uv_at_once
    entrypoints
    open_outside
    weightless
    script_package
    one_name_two_paths
    image_ratio
    lazy_slots
    describe
    first_run
    llm_write
    llm_stream
    llm_caption
    responses_sdk
    llm_cli_words
    llm_sampling
    llm_think_schema
    run_overhead
    previews
    second_executor
    lifetime
    kept_preparing
    catalog
    basics
    uninstall_on
    component_models
    lora_reads
    lora_metadata
    lora_slot
    ltx_lora
    ltx_msr
    second_project
    lock_platforms
    yaml_requests
    run_flags
    run_follow
    time_left
    broken_answers
    run_filters
    project_keys
    run_failures
    run_playback
    hub_away
    lock_refresh
    performance_data
    bound_runs
    own_references
    lane_fit
    no_descriptions
    pickup_grid
    choice_clamp
    orbit_angles
    old_runtime
    bench_fields
    hostile_media
    egress
    token_scope
    hostile_inputs
    private_weights
    unseen
    machine_checkout
    local_edits
    path_manifest
    rental_end
    machine_show_runs
    writes_once
    answers_while_committing
    held_memo
    project_stream
    agent_render
    agent_api
    ignored_inputs
    orbit_metadata
    web_serves
    queued_download
    machines
    local_idle
    machine_set
    fall_back
    retry_elsewhere
    coming_machine
    slow_runs
    completions
    install_retries
    calcifer_faults
    calcifer_restarts
    stuck_exit
    update
    installed_follow
    remove
  " ;;
  runs) parts="
    weightless
    describe
    first_run
    given_file
    given_take
    llm_write
    llm_stream
    llm_caption
    responses_sdk
    llm_cli_words
    llm_sampling
    llm_think_schema
    run_overhead
    previews
    run_flags
    describe_inputs
    run_playback
    hub_away
    lock_refresh
    performance_data
    logs
  " ;;
  # A warm run's time outside its compute (cl-1172), alone.
  overhead) parts="run_overhead logs" ;;
  # An observation past its field cap says which fields it dropped (xs-220, hack audit runtime #12), alone.
  observation-cap) parts="observation_cap logs" ;;
  executors) parts="
    second_executor
    lifetime
    service_killed
    kept_preparing
    released_project
    update
    installed_follow
    remove
  " ;;
  # A run whose machine's service died under it says so in one plain line (cl-1268), alone.
  service-killed) parts="service_killed logs" ;;
  # A project the newest release made, read by the candidate (cl-930); then the release refuses the candidate's store.
  # Paul's no-traces invariant on this runner's OS (macOS, Windows): containment's lock scans without its browser or root (cl-984).
  notraces) parts="no_traces logs" ;;
  released) parts="released_project update logs" ;;
  local-wake) parts="local_wake_update logs" ;;
  # A machine's install, download and run lines, three jobs queued on it cold (cl-905): by dispatch, as BiRefNet runs minutes.
  lines) parts="machine_lines logs" ;;
  # A request's size by its function's own variables, in its plan and its run's record; a broken one refused (cl-1286).
  estimate) parts="estimate_plan estimate_scaled logs" ;;
  # A benchmarks.json field this cozy doesn't read warns and publishes (cl-1279), alone.
  bench-fields) parts="bench_fields logs" ;;
  # Status answers while the journal's commits wait for the disk (cl-1202): about 3 min.
  answers) parts="answers_while_committing logs" ;;
  # A run repeated on another computer's machine is answered from its held memo (cl-1225): a stand-in, three runs.
  held-memo) parts="held_memo logs" ;;
  # An idle Calcifer and TensorD, CPU time and wakeups (xs-189): by dispatch, as it measures for minutes.
  idle) parts="idle_cost logs" ;;
  # A second project's first install and run against the first's (cl-984): by dispatch, as it builds seven environments.
  env-cost) parts="env_cost logs" ;;
  # What a call may read on demand, on a cold machine (cl-966).
  ondemand) parts="
    ondemand_ahead
    ondemand_need
    ondemand_progress
    ondemand_calls
    ondemand_adapted
    ondemand_order
    ondemand_needs
    ondemand_cold
    ondemand_behind
    ondemand_rules
    logs
  " ;;
  # The install's share of the link beside 1.6 GB of weights (cl-1007): about 8 min on its own, so its own shard.
  # With it, pagebox's 1.6 GB again through that bottleneck into a stood-in rental held to its lease's floor (th-405).
  ondemand-share) parts="
    ondemand_share
    slow_link
    logs
  " ;;
  # That rental alone, by dispatch.
  slow-link) parts="slow_link logs" ;;
  # A LoRA naming no slot on the slot that takes LoRAs (cl-1241), by dispatch.
  lora-slot) parts="lora_slot logs" ;;
  # A LoRA upload's trigger and strength, from its source, its uploader or else none and 1.0 (cl-1287), by dispatch.
  lora-metadata) parts="lora_metadata logs" ;;
  # A model's weights alone through the 60 Mbit link, timed, with the streams the ramp settled at (th-378).
  ondemand-ramp) parts="ondemand_ramp logs" ;;
  # What a request with two prompt enhancers fetches, and when (cl-1101): the one its function's rule names (cl-1103).
  ondemand-enhancers) parts="ondemand_enhancers logs" ;;
  # An install's failure judged from the machine's own facts: another architecture's lock, a host that doesn't answer, a full disk (xs-220).
  install-failures) parts="install_failures logs" ;;
  # A small disk full of idle models' weights makes room for the next runs' (tfs-150).
  disk) parts="disk_full logs" ;;
  # A machine's GPU use followed across its restart and update, never refused for it (cl-1117).
  machine-gpus) parts="gpu_use_follows logs" ;;
  # A render or run whose models this computer's disk has no room for waits or is refused before any of them downloads, saying how
  # much room it lacks and the rental instead; a computer with room takes it (cl-1175). One that fits once an idle executor's model
  # goes is sent, and that model evicted for it (cl-1235).
  disk-room) parts="
    disk_freeable
    disk_room
    logs
  " ;;
  # Calcifer's quotes from what its machines push, against what happens (cl-967): by dispatch, as BiRefNet runs minutes.
  plan) parts="
    estimate_line
    plan_picks
    plan_published
    plan_update
    plan_fetch
    prepare_ahead
    plan_resent
    logs" ;;
  # A run moved to another machine is that machine's to cancel and follow, and its take lands (cl-1116). Named plan-* for its stand-ins.
  plan-resent) parts="plan_resent logs" ;;
  # A capability redemption the Hub never answers: each attempt said, then an anonymous read (cl-1189). Its own shard for a dispatch.
  grants) parts="grant_silent logs" ;;
  # A project's upload right after its run, under a capability no read redeemed yet (cl-1083's quantize outside; 44636417703: its
  # renewal never found the project's run, so a late first look ended it unredeemed). Its own shard, dispatched as many times as asked.
  quantize-outside) parts="quantize_outside logs" ;;
  # A busy machine's runs ahead in its quote, replayed on two stand-ins that say only their Status (cl-1107): a few minutes.
  # A machine with an estimate wins over one with none, and with none anywhere a job is still placed, its time unknown (cl-1279).
  queue) parts="plan_queue plan_unknown logs" ;;
  # A box's tool gets its machine ready before Render (cl-1104): a guess switched, a request sent meanwhile, a box deleted; two boxes
  # of one function quoted each by its own checkpoint; a guess moved when its machine's load changes; on a short disk a guess
  # evicts nothing, goes first, says so and comes again, and its install gives the line to a run's; local code is carried to a fresh
  # machine, which its box then says is ready; a failed guess is tried again or says why it stays failed; an encrypted project's
  # draft doesn't go ahead to a computer added by address, a plain one's does, nor is its job waiting on one machine prepared there
  # (cl-1123); of two boxes guessed onto one machine, the one edited last downloads first (cl-1278).
  prefetch) parts="prefetch_switch prefetch_ready prefetch_quoted prefetch_yields prefetch_load prefetch_local prefetch_gpuless prefetch_disk prefetch_retry prefetch_order prefetch_sealed prefetch_sealed_demand logs" ;;
  # The box edited last downloading first (cl-1278), alone.
  prefetch-order) parts="prefetch_order logs" ;;
  # A failed guess tried again or saying why it stays failed, and a guess's install on the machine's activity (cl-1104), alone.
  prefetch-retry) parts="prefetch_retry logs" ;;
  entrypoints) parts="entrypoints open_outside hint_commands" ;;
  commands) parts="
    entrypoints
    open_outside
    hint_commands
    outside_refuses
    catalog
    basics
    uninstall_on
    component_models
    lora_reads
    lora_metadata
    lora_slot
    ltx_lora
    ltx_msr
    second_project
    lock_platforms
    yaml_requests
    run_filters
    project_keys
    run_failures
    quantize_outside
    bound_runs
    own_references
    lane_fit
    no_descriptions
    pickup_grid
    choice_clamp
    orbit_angles
    old_runtime
    bench_fields
    hostile_media
    egress
    token_scope
    hostile_inputs
    private_weights
    machine_show_runs
    writes_once
    project_stream
    agent_api
    ignored_inputs
    orbit_metadata
    web_serves
    install_retries
    harness_abort
    jobs_kept
    logs
  " ;;
  # A part that ends on a shell error fails its shard (cl-1079), alone.
  harness) parts="harness_abort" ;;
  project-stream) parts="project_stream logs" ;;
  # A run is never silently slow (cl-913): a hot host's recorded GPU readings through the real path.
  slow) parts="
    slow_runs
    state_restart
    hub_listing_restart
    logs
  " ;;
  # Calcifer restarted on a large store, its disk slow (cl-1010).
  restart) parts="
    state_restart
    hub_listing_restart
    logs
  " ;;
  # A project's run and its chosen machine, a rental chosen by its handle, follow its Hub's name for the host (cl-1089, cl-1106).
  rental-rename) parts="rental_rename logs" ;;
  # A job queued for a rental order follows it through a Calcifer restart and its Hub's second name for the host; its end sends the job
  # elsewhere (cl-1125, cl-1132).
  rental-replan) parts="rental_replan logs" ;;
  # A machine ends while it holds queued jobs: each completes on another machine (cl-1132).
  rental-queued) parts="queued_elsewhere logs" ;;
  # A project on a rental alone quotes, renders and reads its box's call, and nothing of it installs on this computer (cl-1115).
  rental-quote) parts="rental_quote logs" ;;
  # A take's thumbnail asked for while its file is on its way here answers no error (cl-1108).
  thumb-arriving) parts="thumb_arriving logs" ;;
  # A dev build's Calcifer at the stack size it ships resumes a render walk and answers /fit (cl-1069: E2E_DEV_COZY, e2e.yaml).
  dev-start) parts="dev_start logs" ;;
  # A hand update supersedes the RC update queued at a rental's boot, and machine show says what it runs (cl-1196).
  hold-wins) parts="hold_wins logs" ;;
  # A dev home's moves to the open RC never hold up work: none from a request, and a pending one yields to a render (cl-1201).
  rc-moves) parts="rc_moves logs" ;;
  # A render held behind a rental's update keeps it past its idle deadline (cl-1236): by dispatch.
  rc-held) parts="rc_held_alone logs" ;;
  # What calls no function, sent `any`, is placed and runs: a package's install, a model's, a run's sync (cl-1244).
  any-places) parts="any_places logs" ;;
  # What cozy needs is on the computer once its installer is done (cl-1030): Linux, macOS and Windows.
  fresh) parts="fresh_install logs" ;;
  web-1) web_cells=(${WEB_1[@]+"${WEB_1[@]}"}); parts="web_lane logs" ;;
  web-2) web_cells=(${WEB_2[@]+"${WEB_2[@]}"}); parts="web_lane logs" ;;
  web-3) web_cells=(${WEB_3[@]+"${WEB_3[@]}"}); parts="web_lane logs" ;;
  web-engines) web_cells=(${WEB_ENGINES[@]+"${WEB_ENGINES[@]}"}); parts="web_lane logs" ;;
  web-media) web_cells=(${WEB_MEDIA[@]+"${WEB_MEDIA[@]}"}); parts="web_lane logs" ;;
  web-webkit) web_cells=(${WEB_WEBKIT[@]+"${WEB_WEBKIT[@]}"}); parts="web_lane logs" ;;
  web-solo) web_cells=(${WEB_SOLO[@]+"${WEB_SOLO[@]}"}); parts="web_lane logs" ;;
  web-2d) export WEB_RENDERER=2d; web_cells=(${WEB_2D[@]+"${WEB_2D[@]}"}); parts="web_lane logs" ;;
  web-2d-solo) export WEB_RENDERER=2d; web_cells=(${WEB_2D_SOLO[@]+"${WEB_2D_SOLO[@]}"}); parts="web_lane logs" ;;
  # opens skips itself on Windows (its GL has a performance caveat, so the page draws in 2D: Linux's web-2d-solo times that), and a skipped
  # cell fails the lane: it isn't asked for there.
  web-native) web_cells=(); for cell in ${WEB_NATIVE[@]+"${WEB_NATIVE[@]}"}; do [ "$cell" = opens ] && [ "${RUNNER_OS:-}" = Windows ] || web_cells+=("$cell"); done; parts="web_lane logs" ;;
  # Pictures imported into a plain project get their thumbnails stored (cl-1054: none on macOS).
  thumbs) parts="thumbs_stored logs" ;;
  # What Paul's standing rules decide (cl-1066): a loose project folder made private, a project route with no protocol header, a run
  # whose named machines can't take it placed where one naming none goes.
  standing) parts="folder_private protocol_free machine_set logs" ;;
  # cl-982's opens on a busy computer: 3,000 other loopback connections open (web/busy.js), as the gate's lookups meet them (cl-985).
  web-opens-busy) export BUSY_SOCKETS=3000 WEB_RENDERER=2d; web_cells=(opens); parts="web_lane logs" ;;
  # The page as Calcifer's own and what the access rule refuses (cl-985), alone.
  web-serves) parts="tools_read web_serves logs" ;;
  # A project cozy 0.24.0 made keeps every take under this cozy, and a take asked by id lands as that version (cl-945).
  old-takes) parts="old_takes logs" ;;
  follow) parts="
    script_package
    one_name_two_paths
    image_ratio
    observation_cap
    lazy_slots
    run_follow
    time_left
    broken_answers
    queued_download
    machines
    completions
    calcifer_faults
    watch_restart
    restart_resumes
    calcifer_restarts
    logs
  " ;;
  # project.db (cl-803) and state.db (cl-818) alone, and project.db's latency against the cozy before it. A project's machines (cl-873), an idle
  # computer placed on (cl-894), deleted boxes' files gone after the undo window and Undo after the purge (cl-919), a project closed once
  # nothing reads it (cl-823), a 0.24.0 project's takes kept (cl-945), a 0.24.0 project opened with nothing lost (cl-904), and a take's
  # thumbnail asked for while its file is on its way here (cl-1108).
  projectdb) parts="
    projectdb
    statedb
    local_idle
    machine_set
    gpu_use_follows
    fall_back
    retry_elsewhere
    db_deleted_gc
    db_purged
    db_purged_late
    db_pickup_kept
    db_closes
    old_takes
    db_migrate
    db_numbered
    db_keys
    db_remote_custody
    db_opens
    db_migrate_large
    db_waits
    db_keyed
    agent_render
    thumb_arriving
    logs
  " ;;
  # A run a machine's end cut short reruns elsewhere as its second attempt (cl-1085, cl-1132), alone.
  projectdb-retry) parts="retry_elsewhere logs" ;;
  # Deleted boxes' files after the undo window, Undo after the purge (cl-919), and a project closed once nothing reads it (cl-823).
  projectdb-deleted) parts="db_deleted_gc logs" ;;
  projectdb-purged) parts="db_purged logs" ;;
  # A late-landed run row lets a purged version's file go (cl-1093).
  projectdb-purged-late) parts="db_purged_late logs" ;;
  # A render asked for picks up from a take deleted while it waits, past the take's window (cl-1093).
  projectdb-pickup-kept) parts="db_pickup_kept logs" ;;
  # A local run's latents, landed after its run arrived, are its take's and go with it (cl-1046, cl-1093). Named projectvault-* for its driver.
  projectvault-kept-latents) parts="kept_latents logs" ;;
  # An export whose bytes the machine no longer has settles and starts the machine no more (cl-1035). Named projectvault-* for its driver.
  projectvault-export-gone) parts="export_gone logs" ;;
  projectdb-closes) parts="db_closes logs" ;;
  # The Hub's catalog asked only if it changed, kept on a 304 (cl-1174), alone.
  catalog) parts="catalog_unchanged logs" ;;
  # cl-1000: a runner with no FUSE (e2e.yaml installs no vault driver for it).
  projectvault-nofuse) parts="vault_no_fuse logs" ;;
  # cl-1049: an encrypted project made, written, locked, unlocked and read back on this runner's OS (Windows: WinFsp by doctor --fix).
  projectvault-native) parts="vault_native logs" ;;
  # cl-1000: the static provider timed beside the glibc build, then on FUSE 3 alone through cozy, then on fresh Ubuntu and Fedora
  # (e2e.yaml builds the probe and installs fuse3 and libfuse2t64 for it).
  projectvault-static) parts="vault_throughput vault_fuse3 vault_distros logs" ;;
  # Its containers alone (dispatch only).
  projectvault-static-distros) parts="vault_distros logs" ;;
  projectvault) parts="
    idle_vault
    vault_times
    vault_queue
    shared_scratch
    project_traces
    open_unlocks
    projectvault
    vault_leftovers
    kept_latents
    export_gone
    vault_purge_due
    vault_swapped
    ended_logs
    vault_reattach
    vault_unstarted
    lock_hung
    wal_held
    logs
  " ;;
  # A lock while a reader outside TensorD holds the machine journal says so (xs-220), alone. Named projectvault-* for its driver.
  projectvault-wal) parts="wal_held logs" ;;
  # A run on local after a lock that ended one, a run and a lock, attaches (cl-1082), alone. Named projectvault-* for its driver.
  projectvault-reattach) parts="vault_reattach logs" ;;
  # A run its machine hasn't begun never holds a vault past its maximum (cl-1082), alone.
  projectvault-unstarted) parts="vault_unstarted logs" ;;
  # An unlocked encrypted project's folder removed from outside (cl-1124), alone; on every OS.
  projectvault-folder-gone) parts="folder_gone logs" ;;
  # cozy's process trees never take a process that started before its supposed parent (Windows' stale parent ids), alone; every OS.
  stale-parent) parts="stale_parent logs" ;;
  # An encrypted project locks while its local machine is stopped (cl-1064), alone. Named projectvault-* for its driver.
  projectvault-lock-hung) parts="lock_hung logs" ;;
  # An ended machine's own lines still read; a locked project's run nowhere outside it (cl-1012). Named projectvault-* for its driver.
  projectvault-ended-logs) parts="ended_logs logs" ;;
  # A machine log's time window cut on the machine: exactly its lines, and only they, cross (cl-1216). About 1 min.
  log-since) parts="log_since logs" ;;
  # A deleted box's next purge kept for a plaintext project only, never an encrypted one's (cl-1010). Named projectvault-* for its driver.
  projectvault-purge-due) parts="vault_purge_due logs" ;;
  projectdb-latency) parts="db_latency logs" ;;
  # A keyed write cut off mid-request, sent again (cl-885).
  projectdb-keyed) parts="db_keyed logs" ;;
  # cozy render alone (cl-956), with the project part's fixtures.
  projectdb-render) parts="agent_render logs" ;;
  # The agent API alone (cl-956), with the project part's fixtures: its apply's next step and the render it names (cl-1192).
  projectdb-agent) parts="agent_api logs" ;;
  # A project 0.24.0 made, opened here (cl-904, schema 3).
  projectdb-migrate) parts="db_migrate logs" ;;
  # A lock passing over a release no rental can install (cl-1011).
  lock-platforms) parts="lock_platforms logs" ;;
  # The legacy hard cut on a home 0.25.0 made and used, and on its store fenced as a 0.26 RC's (cl-1003).
  # A project an earlier import left with runs pending custody (Paul's lab) takes new work (cl-1003).
  projectdb-remote-custody) parts="db_remote_custody logs" ;;
  # A 5,000-box project of schema 3 opened here: migrated with nothing lost, its rows read (cl-885).
  projectdb-migrate-large) parts="db_migrate_large logs" ;;
  # project.db held by another program while a run begins, within Calcifer's wait and past it (cl-885).
  projectdb-waits) parts="db_waits logs" ;;
  # A project opened and read again, across Calcifer's restart, with nothing in it changed (cl-885).
  projectdb-opens) parts="db_opens logs" ;;
  # A run watched across Calcifer restarts, one whose lock record lands late (cl-885).
  follow-watch) parts="watch_restart logs" ;;
  # A project's run going across a Calcifer restart, its client gone, settles with nothing opening the project (cl-1028).
  follow-resume) parts="restart_resumes logs" ;;
  projectdb-existing) parts="db_existing logs" ;;
  projectdb-cancel) parts="db_cancel_undo logs" ;;
  projectdb-cancelrace) parts="db_cancel_race logs" ;;
  # Local code and every input by content (cl-817, cl-820): the CLI in a folder Calcifer can't see,
  # edits timed, a published cozy package called from local code (cl-871) and from an account's package (cl-872), a child
  # result's Latents in another package's caller (cr-276), a host path refused, a dev home's first-party packages from its
  # packages checkout (xs-195) read once per change of it, the tools with the Hub away (cl-1126), a Runtime 0.46 package's call with
  # files on a machine still on 0.46 (cl-1160); then a docker rental's end, signed
  # out, with a revoked key and signed in (cl-875).
  local-code) parts="
    uv_at_once
    unseen
    machine_checkout
    local_edits
    hub_dependency
    hub_published
    git_url
    hub_down_install
    rc_floor
    held_prerelease
    final_model
    grant_silent
    runtime_floor
    old_call_files
    child_latents
    path_manifest
    from_source
    tools_offline
    catalog_unchanged
    rental_end
    rental_end_again
    rental_rename
    rental_replan
    queued_elsewhere
    run_on_new
    rental_quote
    render_on_new
    logs
  " ;;
  # Stops, restarts, updates and starts past a TensorD that can't exit, and a start that hangs, then a rental's own end against a
  # stood-in Hub and provider (cl-977): about 12 min.
  stuck) parts="
    stuck_exit
    rental_self
    logs
  " ;;
  # A call asleep past Calcifer's 10-minute "no progress", followed by `cozy run` to its end (cl-977): by dispatch, 12 min.
  asleep) parts="asleep logs" ;;
  # Typed package composition on the candidate cohort, with tiny local CPU inputs only.
  typed-calls) parts="typed_calls logs" ;;
  # A run's own file at a box-shaped input, its first use and again (cl-1183).
  given-file) parts="given_file logs" ;;
  # A plain video file as a pickup's take and as a take to redo, with its latents (cl-1317).
  given-take) parts="given_take logs" ;;
  # `cozy run <fn> --describe` with inputs runs nothing (cl-1317).
  describe-inputs) parts="describe_inputs logs" ;;
  # A pickup lands on its function's frame grid: H3's and LTX's generate through the binder (cl-1317).
  pickup-grid) parts="pickup_grid logs" ;;
  # A job waits for a rental on its way that finishes it sooner (cl-915), by hand: about 15 min.
  coming) parts="coming_machine logs" ;;
  # `cozy update`, its own runner, as it replaces this computer's cozy: a newer release offered at a terminal (cl-1069), the Latest
  # updating to the candidate, then cozy updating itself for a package that needs a newer cozy (cl-978).
  selfupdate) parts="
    update_offer
    self_forward
    self_update
    logs
  " ;;
  # What works with the Hub unreachable, on a stand-in machine (cl-1127): measured, by dispatch.
  hubdown) parts="hub_down_table logs" ;;
  # By hand: the control-plane audit's cells alone (control.sh).
  control) parts="
    machine_show_runs
    writes_once
    hub_away
    broken_answers
    logs
  " ;;
  # Any other web-<cell> runs web/<cell>.spec.js alone, so a new cell takes no line here, else a by-hand web/<cell>.js outside the suite
  # (web.sh's web_alone: look, scale, pageidle). A list above is one cell a line: cells added by two changes never share a line.
  web-*)
    if [ -f "$(dirname "$0")/web/${SHARD#web-}.spec.js" ]; then
      web_cells=("${SHARD#web-}"); parts="web_lane logs"
      # A cell only the 2D lanes run (opens, large, nogpu) runs alone as they run it: its bars are the 2D path's (cl-1226: opens alone
      # on the runner's software WebGL took 885–1,530 ms to a warm preview against its 1,000 ms bar, 600–700 ms in web-2d-solo).
      if in_lanes "${SHARD#web-}" WEB_2D WEB_2D_SOLO && ! in_lanes "${SHARD#web-}" WEB_1 WEB_2 WEB_3 WEB_SOLO WEB_ENGINES; then export WEB_RENDERER=2d; fi
    else
      [ -f "$(dirname "$0")/web/${SHARD#web-}.js" ] || { echo "no cli shard $SHARD" >&2; exit 2; }
      WEB_ALONE_CELL=${SHARD#web-}; parts="tools_read web_alone logs"
    fi ;;
  *) echo "no cli shard $SHARD" >&2; exit 2 ;;
esac
# macOS and Windows run what's theirs: the CLI, Calcifer, paths, the service and the page, on a Hub with only packages
# published (e2e/isolated.sh). The catalog's reads of published weights are the same on every OS: Linux's commands shard. A web lane
# is the same lane there.
if [ -z "$LOCAL" ] && [ "$parts" != "web_lane logs" ]; then
  case $SHARD in
    entrypoints | projectvault | projectvault-native | projectvault-folder-gone | stale-parent | web-serves | notraces | fresh | thumbs | typed-calls) ;;
    web-*) parts="web_alone logs" ;;
    *) parts="
      entrypoints
      open_outside
      refusals
      web_serves
      completions
      homebrew
      calcifer_faults
      update
      remove
    " ;;
  esac
fi

start
# Package fixtures must still resolve after entering the project directory.
if [ -n "$PACKAGES" ]; then
  PACKAGES=$(cd "$PACKAGES" && pwd) || fail "package checkout is unavailable"
fi
cd "$RUN_PROJECT" || fail "project directory is unavailable"
run_parts $parts
[ -n "$SHARD" ] || [ -z "$LOCAL" ] || { step coverage; coverage "$OUT/cozy-under-test" pr; }
finish "cli${SHARD:+ $SHARD}"
