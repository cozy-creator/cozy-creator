# release-gate/machines.sh: the machine listing every pod guard reads (gate.sh, sessions/lib.sh, the workflows' cleanup), and what
# a machine can install (`tag_built`, `earlier`).
# `machine ls` since cozy v0.13.9, `machine list` before it. A listing that does not answer counts every pod as live.

# machines_json [cli]: the listing as JSON; fails when neither verb answers with one.
machines_json() {
  local cli=${1:-cozy} verb j
  for verb in ls list; do
    j=$(timeout 30 "$cli" machine "$verb" --json < /dev/null 2>/dev/null) &&
      jq -e '.machines | type == "array"' <<<"$j" > /dev/null 2>&1 && { printf '%s\n' "$j"; return 0; }
  done
  return 1
}

# listed <rental id, machine name or alias> [cli]: a machine so called that has not ended, or no listing. An order's handle
# (`rent-…`) stays its machine's alias once its Hub names it.
listed() {
  local j; j=$(machines_json "${2:-cozy}") || return 0
  jq -e --arg r "$1" '.machines[] | select((.rental_id == $r or .name == $r or .alias == $r) and .state != "ended")' <<<"$j" > /dev/null
}

# cancel_runs <project dir> <out dir> <tag>: every run of that project still queued or in progress, canceled; a line each (its listing
# kept as <out>/open-runs-<tag>.json). A session's project is its own, so no machine is looked up: a lookup that answered nothing
# canceled nothing (44643016198). A run asked on a machine (`--on`) whose machine ends is retried elsewhere, on another session's pod
# (cl-1316: 44590881858, 44610448156, 44643016198), by a cozy without cozy-creator #4094: so every end of a session's pods (its trap,
# its guard, pod-session.yaml's cleanup) cancels them first.
cancel_runs() {
  [ -d "$1" ] || return 0
  (cd "$1" && timeout 60 cozy --json run ls --all --limit 0 < /dev/null) > "$2/open-runs-$3.json" 2>&1
  jq -r '.runs[]? | select(.status == "queued" or .status == "in_progress") | "\(.id) \(.machine // "")"' "$2/open-runs-$3.json" 2> /dev/null |
    while read -r id m; do (cd "$1" && cozy run cancel "$id" -y < /dev/null) >> "$2/end.txt" 2>&1 && echo "canceled $id${m:+ on $m}"; done
}

# own [cli]: what this computer's Calcifer ordered and has not ended, a line each: its rental id, else (an order its Hub
# has not answered) its name. On a fresh runner that is what this job ordered. The listing is the account's one pool (cl-1224)
# and says nothing of who ordered a rental: an order here mints its key, ~/.cozy/keys/rental-<name>.pem, under the name it
# asked, which stays the machine's name or, once its Hub names it, its alias.
own() {
  local names
  names=$(find ~/.cozy/keys -maxdepth 1 -name 'rental-*.pem' -printf '%f\n' 2> /dev/null | sed 's/^rental-//; s/\.pem$//' | jq -R . | jq -sc .)
  machines_json "${1:-cozy}" | jq -r --argjson n "${names:-[]}" \
    '.machines[] | select(.kind == "rental" and .state != "ended" and ((.name | IN($n[])) or ((.alias // "") | IN($n[])))) | .rental_id // .name'
}

# going <machine> [cli]: the machine's runs (every project's) and its jobs (an install, a download, an update: cl-1028, no project's
# runs, listed on the machine), as one `{runs}`; fails when neither answers.
going() {
  local runs jobs
  runs=$(timeout 60 "${2:-cozy}" --json run ls --all --on "$1" < /dev/null 2> /dev/null) || runs=
  jobs=$(timeout 60 "${2:-cozy}" --json machine show "$1" < /dev/null 2> /dev/null) || jobs=
  [ -n "$runs$jobs" ] || return 1
  jq -nc --argjson r "${runs:-null}" --argjson j "${jobs:-null}" '{runs: (($r.runs // []) + ($j.jobs // []))}'
}

# run_stands <machine> [cli]: where each running run says it stands, a line each: number, stage, steps done of steps, and
# for a download its bytes. A bare clock moves on any event, so a run can crawl for an hour inside one stage (41904557331).
run_stands() {
  going "$1" "${2:-cozy}" | jq -er '
    .runs[] | select(.status == "in_progress") | (.progress.stage // "starting") as $s
    | "\(.number) \($s) \(.progress.completed // 0)/\(.progress.total // 0)\(if ($s | test("download")) then " \(.progress.bytes_done // 0)" else "" end)"'
}

# run_downloads <machine> [cli]: each running run's download still under way, a line each: number, bytes so far, of bytes.
run_downloads() {
  going "$1" "${2:-cozy}" | jq -r '.runs[] | select(.status == "in_progress")
    | select((.progress.bytes_total // 0) > (.progress.bytes_done // 0)) | "\(.number) \(.progress.bytes_done // 0) \(.progress.bytes_total)"'
}

# run_clock <machine> [cli]: that machine's runs by their own clock: the ms of their newest move (`.progress.at_ms`, which
# stands still on a silent run; a run with none yet by its start or end), then what names each not settled from any folder:
# a run's KEY-N, a job's id (cl-1028). Fails when
# no listing answers.
run_clock() {
  going "$1" "${2:-cozy}" | jq -er '
    ([.runs[] | .progress.at_ms, .settled_at_ms, .started_at_ms, .accepted_at_ms, .created_at_ms | numbers] | max // 0) as $at
    | [$at, (.runs[] | select(.status == "queued" or .status == "in_progress") | if (.name // "") != "" then .name else .id end)] | map(tostring) | join(" ")'
}

# The pod side of `pod_derived`, found once as this file is sourced: a session cds into its packages and outputs, and a
# path relative to where it started found nothing after its first arm (44034679486).
POD_DERIVED_SCRIPT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/derived-state.sh
# pod_derived <cli> <machine> <reset|settle|census>: release-gate/derived-state.sh on the machine's root shell (an `--ssh`
# rental): `reset` before an update clears what earlier runs left besides weights and installs (LoRA bakes, memos, learned
# peaks, kernels, page cache); `settle` after its restart clears what the ended executors still wrote; each prints its census line, `derived N memo N peaks N kernels N jit N cached_gib X`. Nothing printed: no answer. No
# script here: exit 2 at once, as no retry finds it.
pod_derived() {
  local script
  [ -f "$POD_DERIVED_SCRIPT" ] || { echo "no $POD_DERIVED_SCRIPT" >&2; return 2; }
  script=$(base64 -w0 < "$POD_DERIVED_SCRIPT") || return 2
  timeout 300 "$1" machine ssh "$2" -- "echo $script | base64 -d > /var/tmp/derived-state.sh && sh /var/tmp/derived-state.sh $3" < /dev/null |
    grep -E '^derived [0-9]+ memo [0-9]+ peaks [0-9]+ kernels [0-9]+ jit [0-9]+' | tail -1
}
# pod_derived_zero <census line>: no derived page, memo entry or learned peak (an arm's own executors may compile kernels as
# they boot).
pod_derived_zero() { awk '{exit !($2 == 0 && $4 == 0 && $6 == 0)}' <<<"$1"; }
# pod_dev <cli> <machine>: the machine a dev machine (an `--ssh` rental): `dev = true` at the top of its config.toml,
# which Engine reads at its next start and sends in each executor's Start (gate seams, replay audits). Prints that
# line once written; restart the machine after (`cozy machine update`).
pod_dev() {
  timeout 120 "$1" machine ssh "$2" -- "mkdir -p ~/.cozy && touch ~/.cozy/config.toml && { echo 'dev = true'; grep -v '^dev *=' ~/.cozy/config.toml || true; } > ~/.cozy/config.toml.new && mv ~/.cozy/config.toml.new ~/.cozy/config.toml && head -1 ~/.cozy/config.toml" < /dev/null 2>/dev/null |
    grep -x 'dev = true'
}

# ensure_local_dev: idempotently enable top-level `dev = true` in this runner/host's cozy config.toml so
# `cozy machine update --engine/--strassen <local path>` is admitted under xs-248 without weakening the CLI guard
# for end users (cl-1393).
ensure_local_dev() {
  local cfg="${COZY_HOME:-$HOME/.cozy}/config.toml"
  grep -qxE '[[:space:]]*dev[[:space:]]*=[[:space:]]*true[[:space:]]*' "$cfg" 2>/dev/null && return 0
  mkdir -p "${cfg%/*}" &&
    { echo 'dev = true'; [ ! -f "$cfg" ] || grep -vE '^[[:space:]]*dev[[:space:]]*=' "$cfg" || true; } > "$cfg.new" &&
    mv "$cfg.new" "$cfg"
}

# tag_built <cozy|strassen> <version|tag>: a candidate asked by version/tag is verified signed by its publish workflow
# (crates/platform/src/release.rs). Read here at $0: nothing printed when valid (or when no release exists on GitHub yet);
# else why, and status 1. Retired Python tags (cozy_runtime, tensorfs) are explicitly refused.
tag_built() {
  local repo=cozy-creator/cozy-creator tag workflow bundle signer
  case $1 in
    cozy)
      tag=v${2#v} workflow=cozy-publish.yaml bundle="cozy-x86_64-unknown-linux-gnu.tar.gz.sigstore.jsonl" ;;
    strassen)
      tag=$2
      if [ "$tag" = strassen-rc-dev ]; then
        workflow=strassen-rc-dev.yaml bundle="strassen-rc-dev-manifest.json.sigstore.jsonl"
      else
        [[ $tag =~ ^strassen-(v|rc-)[A-Za-z0-9._-]+$ ]] || { echo "tag_built: '$tag' is not a valid strassen release tag (expected strassen-v* or strassen-rc-*)"; return 1; }
        workflow=strassen-publish.yaml bundle="STRASSEN-SHA256SUMS.sigstore.jsonl"
      fi ;;
    cozy_runtime | tensorfs)
      echo "tag_built: legacy Python $1 publishing is retired; pass cozy or strassen instead"
      return 1 ;;
    *)
      echo "tag_built: no publish workflow for $1"
      return 1 ;;
  esac
  local dir
  dir=$(mktemp -d) || return 1
  if ! gh release download "$tag" -R "$repo" -p "$bundle" -D "$dir" > /dev/null 2>&1; then
    rm -rf "$dir"
    echo "tag_built: $1 release '$tag' ($bundle) not found on $repo"
    return 1
  fi
  signer=$(python3 -I -c '
import base64, json, sys
material = json.loads(open(sys.argv[1]).readline()).get("verificationMaterial", {})
raw = (material.get("certificate") or {}).get("rawBytes") or (material.get("x509CertificateChain") or {}).get("certificates", [{}])[0].get("rawBytes")
sys.stdout.buffer.write(base64.b64decode(raw))' "$dir/$bundle" 2> /dev/null \
    | openssl x509 -inform der -noout -text 2> /dev/null | grep -aoE "$workflow@refs/[A-Za-z0-9._/-]+" | head -1)
  rm -rf "$dir"
  case ${signer#*@} in
    refs/heads/master | "refs/tags/$tag") return 0 ;;
    refs/heads/rc/*) [ "$1" = strassen ] && return 0 ;;
  esac
  echo "$1 $tag is signed by ${signer:-no $workflow certificate}, not master or refs/tags/$tag${1:+ (or refs/heads/rc/* for strassen)}: pass an attested release tag or local bundle"
  return 1
}

# earlier <package> <release> <log>: installs on $M (with $CLI) the newest release before <release> this machine's Runtime runs, and
# prints it. One built for an older Runtime minor is refused runtime_unmet (the hard cut: after a Runtime minor a package's
# earlier releases need the old one; 44053333998, anima 0.8.0 on Runtime 0.46.0), and the next is tried; nothing printed
# means none runs here. Any other failure returns 1.
# Needs e2e/run.sh's package_details.
earlier() {
  local r
  for r in $(package_details "$1" 2> /dev/null | jq -r --arg n "$2" '[.releases[].release] | .[(index($n) // -1) + 1:][:3][]'); do
    "$CLI" package install "$1@$r" --on "$M" -y > "$3" 2>&1 && { echo "$r"; return 0; }
    grep -q runtime_unmet "$3" || return 1
  done
}
