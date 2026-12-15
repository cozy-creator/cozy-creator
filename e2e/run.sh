# e2e/run.sh: how every suite runs `cozy` and reads what a run made (e2e/lib.sh, release-gate/gate.sh and its suites).
# RUN_CLI is the cozy to call (default `cozy`). A run is kept in <dir> under its <name>: <name>.ndjson (its events),
# <name>.err, <name>.number (`none`: it never got one), <name>.id (what names it from any folder: `run_handle`) and <name>.json,
# its whole record (`cozy run watch --once --json --full`).
# A run belongs to a project (`run_project`): its outputs land in the project's files/, and `run_output` downloads them by
# their digest (`cozy run watch -o`): Calcifer's paths are its own (cl-819).
#
# A run is followed by the CLI's own stream (`cozy --json run`, <name>.ndjson): it ends when that follower exits, at the
# run's terminal event once its outputs landed, or with a typed error. Nothing here ends a run or a read for taking
# long: a slow run watchs its progress in its events, a Calcifer that stops answering is named on the follower's stderr
# (<name>.err). Only a run that never gets its number ends its follower (`run_submit`).
RUN_CLI=${RUN_CLI:-cozy}
RUN_WARM_API=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/warm.py
RUN_PAGE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/page.py
RUN_MODEL_DETAILS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model-details.py
model_details() { python3 "$RUN_MODEL_DETAILS" "$1"; }
RUN_PACKAGE_DETAILS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/package-details.py
package_details() { python3 "$RUN_PACKAGE_DETAILS" "$1"; }

# run_project <dir>: <dir> made a project unless it is one, for this script's runs wherever the script goes.
run_project() {
  mkdir -p "$1" || return 1
  if [ -f "$1/project.db" ] || [ -f "$1/project.vault.keys.json" ]; then
    (cd "$1" && "$RUN_CLI" --json status > /dev/null) || return 1
  else
    # This helper also runs released CLI binaries without --unencrypted. The existing API
    # expresses the same explicit opt-out to both old/plain and new/encrypted controllers.
    "$RUN_CLI" --json machine ls > /dev/null || return 1
    (cd "$1" && python3 - <<'PY'
import json
import os
from pathlib import Path
import urllib.request

candidates = ([Path(os.environ['XDG_RUNTIME_DIR']) / 'cozy/calcifer.lock.holder'] if os.environ.get('XDG_RUNTIME_DIR') else []) + [
    Path.home() / '.cozy/run/calcifer.lock.holder',
    Path.home() / '.cozy/calcifer/calcifer.lock.holder',
]
holder_path = next((p for p in candidates if p.exists()), candidates[0])
holder = json.loads(holder_path.read_text())
body = json.dumps({'path': str(Path.cwd()), 'unencrypted': True}).encode()
request = urllib.request.Request('http://' + holder['address'] + '/v1/projects', data=body, method='POST',
    headers={'Authorization': 'Bearer ' + holder['token'], 'Content-Type': 'application/json'})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=30) as response:
    if not json.load(response).get('id'):
        raise RuntimeError('project bootstrap returned no project identity')
PY
    ) || return 1
  fi
  RUN_PROJECT=$(cd "$1" && pwd)
}

# run_page <verb> <args…>: what the page asks of this script's project that no CLI verb does (e2e/page.py: import, add, boxes, set,
# rename, render, approve, asset, board, tools).
run_page() { local verb=$1; shift; python3 "$RUN_PAGE" "$verb" "$RUN_PROJECT" "$@"; }
# run_box <name> <file> <description>: the file a described box of this script's project; prints its name, for a function to read by
# mention (`video=<name>`) with its description. The CLI attaches a file but can't describe it.
run_box() { run_page import "$2" --name "$1" --description "$3" | jq -r .name; }

# run_submit <dir> <name> <cozy args...>: starts `cozy --json <args>` (a verb that makes a run or a job) in the
# background and prints the run's number once its events name one; nothing when the command ended without one, or
# when none came in RUN_NUMBER_S (default 1860 s: local code installs before its call is sent, cold on a new pod). Each doubling wait
# without one is said on stderr (attempt k/5, with the follower's last line); after the fifth the follower is ended,
# never a run.
# run_transient <err file>: the CLI could not reach Calcifer (restarting, 503, refused or no answer), said on stderr or, with
# --json, as the error line beside it: try again, not a failure.
run_transient() { grep -qiE '503 Service Unavailable|connection refused|no answer for|error sending request|Calcifer (is )?(not running|unreachable|restart)' "$1" "${1%.err}.ndjson" 2> /dev/null; }

# run_submit: as run_submit1, again with backoff and jitter while Calcifer is unreachable and no run was made (a restart of
# this computer's cozy: its runs keep going on their machines, but a call sent meanwhile is refused), for about 5 minutes.
run_submit() {
  local dir=$1 name=$2 n wait=2 began=$SECONDS
  while :; do
    n=$(run_submit1 "$@")
    [ -z "$n" ] && run_transient "$dir/$name.err" && [ $((SECONDS - began)) -lt 300 ] || break
    echo "$name: Calcifer unreachable, no run made: again in ${wait} s: $(tail -n 1 "$dir/$name.err" | cut -c1-120)" >&2
    sleep $((wait + RANDOM % (wait + 1))); wait=$((wait * 2 > 60 ? 60 : wait * 2))
  done
  [ -z "$n" ] || echo "$n"
}

run_submit1() {
  local dir=$1 name=$2; shift 2
  local words=("$@")
  if [[ ${words[0]} = run && ${words[1]:-} = .* ]]; then
    words[1]="$PWD/${words[1]//\\//}"
  fi
  run_start "$dir" "$name" "$RUN_CLI" --json "${words[@]}"
}

run_start() {
  local dir=$1 name=$2 n='' k=1 limit=${RUN_NUMBER_S:-1860} start=$SECONDS at; shift 2
  rm -f "$dir/$name".{ndjson,err,json,number,id,pid,at}
  # `exec` runs the binary, not lib.sh's logging cozy(): its words go to argv.log here, for the coverage guard.
  if [ "$1" = cozy ] && [ -n "${OUT:-}" ]; then printf '%s\x1f' "${@:2}" >> "$OUT/argv.log"; printf '\x1e' >> "$OUT/argv.log"; fi
  (cd "${RUN_PROJECT:-$PWD}" && exec "$@") > "$dir/$name.ndjson" 2> "$dir/$name.err" &
  local pid=$!
  echo "$pid" > "$dir/$name.pid"
  at=$((limit / 31))
  until n=$(run_number "$dir/$name.ndjson"); [ -n "$n" ] || ! kill -0 "$pid" 2> /dev/null; do
    if [ $((SECONDS - start)) -ge "$at" ]; then
      if [ "$k" -ge 5 ]; then
        echo "$name: no run number in $((SECONDS - start)) s; its follower ends: $(tail -n 1 "$dir/$name.err" 2> /dev/null)" >&2
        kill "$pid" 2> /dev/null || true
        break
      fi
      echo "$name: no run number yet after $((SECONDS - start)) s (attempt $k/5): $(tail -n 1 "$dir/$name.err" 2> /dev/null)" >&2
      k=$((k + 1)) at=$((at * 2 + limit / 31))
    fi
    sleep 0.2
  done
  [ -n "$n" ] || n=$(run_number "$dir/$name.ndjson")
  echo "${n:-none}" > "$dir/$name.number"
  [ -z "$n" ] || run_handle "$dir/$name.ndjson" > "$dir/$name.id"
  [ -z "$n" ] || echo "$n"
}

# API warming stays available to fixtures after the public CLI option is removed.
run_warm_submit() {
  local dir=$1 name=$2 target=$3 stage=(); shift 3
  [[ $target != .* ]] || target="$PWD/$target"
  [ -z "${RUN_CODE_STAGE:-}" ] || stage=(--stage-code "$RUN_CODE_STAGE")
  run_start "$dir" "$name" python3 "$RUN_WARM_API" --cozy "${COZY:-$RUN_CLI}" "${stage[@]}" "$target" "$@"
}

run_warm_cell() {
  local dir=$1 name=$2; shift 2
  [ -n "$(run_warm_submit "$dir" "$name" "$@")" ] || return 1
  run_wait "$dir" "$name" && [ "$(run_get "$dir" "$name" .status)" = completed ]
}
# Its events' lines (a merged stderr's are not JSON).
run_number() { { grep '^{' "$1" 2> /dev/null | jq -r 'select(.run.number != null) | .run.number' 2> /dev/null || true; } | head -1; }
# run_handle <ndjson>: the run's name (`KEY-N`, cl-987), else its id: either names it from any folder, where a bare number names a
# run of the project it is asked in. A job (a model's download or upload, an install: cl-1028) is no project's run: only its id names it.
run_handle() {
  { grep '^{' "$1" 2> /dev/null | jq -r 'select(.run.number != null) | if (.run.name // "") != "" then .run.name else .run.id // empty end' 2> /dev/null || true; } | head -1
}
# run_ref <dir> <name> <number>: what names run <number> of <name> to `cozy run watch`: its <name>.id, else the number.
run_ref() { if [ "$(cat "$1/$2.number" 2> /dev/null)" = "$3" ] && [ -s "$1/$2.id" ]; then cat "$1/$2.id"; else echo "$3"; fi; }
# run_reached <ndjson> <status>: whether the run's events reached the status.
run_reached() { grep '^{' "$1" 2> /dev/null | jq -en --arg s "$2" 'any(inputs; .run.status? == $s)' > /dev/null 2>&1; }

# run_ended <ndjson>: whether the follower said the run's terminal event, which it says last, just before it exits.
run_ended() { grep '^{' "$1" 2> /dev/null | jq -en 'any(inputs; .type? | IN("run.completed", "run.failed", "run.canceled"))' > /dev/null 2>&1; }
# run_alive <pid>: running; a zombie answers kill -0 too.
run_alive() { kill -0 "$1" 2> /dev/null && ! grep -qE '^[0-9]+ \(.*\) Z' "/proc/$1/stat" 2> /dev/null; }

# run_linger <dir> <name> <pid>: what a follower still running after its terminal event is doing, into <name>.linger.
run_linger() {
  local pid=$3 t
  {
    ps -o pid,ppid,stat,etime,args -p "$pid"; ps -o pid,ppid,stat,etime,args --ppid "$pid" 2> /dev/null
    if [ -d "/proc/$pid" ]; then
      grep -E '^(State|PPid|Threads)' "/proc/$pid/status"
      for t in /proc/"$pid"/task/*; do
        echo "thread ${t##*/} $(cat "$t/comm") wchan=$(cat "$t/wchan" 2> /dev/null) syscall=$(sudo -n cat "$t/syscall" 2> /dev/null)"
        sudo -n cat "$t/stack" 2> /dev/null | sed 's/^/    /'
      done
      sudo -n ls -l "/proc/$pid/fd" 2> /dev/null
      { sudo -n ss -tanpx 2> /dev/null || true; } | grep "pid=$pid,"
    fi
  } > "$1/$2.linger" 2>&1
}

# run_wait <dir> <name> [status]: run <name> followed to its end (or, given a status, until its events reach it), its
# record in <name>.json. 0: ended (or reached the status); 1: never started, ended without reaching the status, its
# follower exited before the run ended (its typed error is in <name>.ndjson), or its follower was still running
# RUN_EXIT_S (default 10) s after it said the run's terminal event: it is ended then, what it was doing in <name>.linger.
run_wait() {
  local dir=$1 name=$2 want=${3:-} n pid said='' lingered=''
  n=$(cat "$dir/$name.number" 2> /dev/null || true) pid=$(cat "$dir/$name.pid" 2> /dev/null || true)
  if [ -z "$n" ] || [ "$n" = none ]; then return 1; fi
  rm -f "$dir/$name.linger"
  while run_alive "$pid"; do
    if [ -n "$want" ] && run_reached "$dir/$name.ndjson" "$want"; then run_show "$dir" "$name" "$n"; return 0; fi
    if [ -z "$want" ]; then
      if [ -z "$said" ]; then run_ended "$dir/$name.ndjson" && said=$SECONDS
      elif [ $((SECONDS - said)) -ge "${RUN_EXIT_S:-10}" ]; then
        run_linger "$dir" "$name" "$pid"
        echo "$name: cozy (pid $pid) still running ${RUN_EXIT_S:-10} s after the run's terminal event; ended it ($name.linger)" >&2
        kill -9 "$pid" 2> /dev/null; lingered=1
        break
      fi
    fi
    sleep 0.2
  done
  run_show "$dir" "$name" "$n"
  if [ -n "$want" ]; then run_reached "$dir/$name.ndjson" "$want"; return; fi
  [ -z "$lingered" ] || return 1
  # The follower can end with the run still going (this computer's cozy restarted under it): the run keeps going on its
  # machine, so its record is read again until it settles, through Calcifer's own restarts. One that said the terminal event
  # leaves a settled run, read once: a record that can't be read then is said, not waited on (cl-992: 90 min of reads).
  local s began=$SECONDS limit=10800
  ! run_ended "$dir/$name.ndjson" || limit=0
  while s=$(run_get "$dir" "$name" .status); { [ -z "$s" ] || [ "$s" = queued ] || [ "$s" = in_progress ]; } && [ $((SECONDS - began)) -lt "$limit" ]; do
    sleep 15; run_show "$dir" "$name" "$n"
  done
  case $s in completed | failed | canceled) return 0 ;; esac
  [ -n "$s" ] || echo "$name: no record of run $(run_ref "$dir" "$name" "$n") (cozy run watch $(run_ref "$dir" "$name" "$n") --once)" >&2
  return 1
}

# run_show <dir> <name> <number>: the run's record now, into <name>.json (kept as it was when the read fails). `run
# show` exits non-zero for a run that failed or was canceled: the record is what it printed. Read by its name or id
# (`run_ref`) where run_start asked it, or where <name>.at says.
run_show() {
  local at
  at=$(cat "$1/$2.at" 2> /dev/null || echo "${RUN_PROJECT:-$PWD}")
  (cd "$at" && "$RUN_CLI" --json --full run watch "$(run_ref "$1" "$2" "$3")" --once) > "$1/$2.json.new" 2> /dev/null || true
  if jq -e .status "$1/$2.json.new" > /dev/null 2>&1; then
    mv "$1/$2.json.new" "$1/$2.json"
  else
    rm -f "$1/$2.json.new"
  fi
}

# run_cell <dir> <name> <target> [inputs and flags, --on among them]: one `cozy run`, followed to its end. 0: completed; 1: it ended otherwise or never started.
run_cell() {
  local dir=$1 name=$2 code=0; shift 2
  [ -n "$(run_submit "$dir" "$name" run "$@")" ] || return 1
  run_wait "$dir" "$name" || code=$?
  [ "$code" != 0 ] || [ "$(run_get "$dir" "$name" .status)" = completed ] || code=1
  return "$code"
}

# run_uploaded <ndjson>: "<first> <most> <total>" bytes of the run's upload to its machine, from its waiting reasons
# (`uploading <name>: 9.9 MiB/256.0 MiB at 5.5 MiB/s`); "0 0 0" with none. A resumed upload's first is what the machine held.
run_uploaded() {
  grep '^{' "$1" 2> /dev/null | jq -rn 'def b: capture("^(?<n>[0-9.]+) (?<u>[KMGT]?i?B)$") | (.n | tonumber) * {"B": 1, "KiB": 1024, "MiB": 1048576, "GiB": 1073741824, "TiB": 1099511627776}[.u];
    [inputs | select(.type? == "run.waiting") | .reason // "" | capture("^uploading .*: (?<d>[0-9.]+ [KMGT]?i?B)/(?<t>[0-9.]+ [KMGT]?i?B)") | [(.d | b), (.t | b)]]
    | if length == 0 then "0 0 0" else "\(.[0][0] | floor) \(map(.[0]) | max | floor) \(.[0][1] | floor)" end'
}

# run_get <dir> <name> <jq filter>: from its record, empty when absent.
run_get() { jq -r "($3) // empty" "$1/$2.json" 2> /dev/null || true; }

# run_outputs <dir> <name>: each landed output of the run, downloaded into <dir>/<name>.out by its digest, in its record's
# order, one path a line.
run_outputs() {
  local n name line path out
  n=$(cat "$1/$2.number" 2> /dev/null || true)
  [ -n "$n" ] && [ "$n" != none ] || return 0
  # JSON's paths belong to Calcifer and are not sent; the CLI says each downloaded path on stderr.
  out=$(cd "$1" && pwd)/$2.out
  (cd "${RUN_PROJECT:-$PWD}" && "$RUN_CLI" run watch "$(run_ref "$1" "$2" "$n")" --once -o "$out") > /dev/null 2> "$1/$2.export.err" || true
  while IFS= read -r line; do
    while IFS= read -r name; do
      case "$line" in
        "$name: "*) path=${line#"$name: "}; if [ -e "$path" ]; then printf '%s\n' "$path"; break; fi ;;
      esac
    done < <(run_get "$1" "$2" '.output[]? | select(.url) | .name' | uniq)
  done < "$1/$2.export.err"
}

# run_output <dir> <name> <extensions, as a|b>: its first landed output with one of these extensions.
run_output() { run_outputs "$1" "$2" | grep -E "\.($3)$" | head -1 || true; }
