#!/bin/bash
# promote.sh [--dry-run] [--phases LIST] [--images '<profile>=sha256:<hex> …'] <release-gate run id>...:
# Promote a verified release-gate candidate set (cozy, strassen, models, worker images) using release-gate/verify.sh --release.
# --phases cozy,models,images (default all). Retired legacy Python phases/flags (--packages, --packages-ref, pypi)
# and the bare-URL --record bypass fail loudly (exit 2).
set -euo pipefail
DRY= IMAGES= ALL=cozy,models,images
PHASES=$ALL
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --phases) PHASES=$2; shift 2 ;;
    --images) IMAGES=$2; shift 2 ;;
    --packages|--packages-ref)
      echo "error: $1 is retired; built-in packages ship directly inside unified Rust cozy + strassen" >&2
      exit 2 ;;
    --record)
      echo "error: --record <URL> bypass is retired (xs-249); pass numeric release-gate.yml run ID(s) verified by verify.sh --release" >&2
      exit 2 ;;
    *) break ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
IFS=, read -r -a named <<< "$PHASES"
[ ${#named[@]} -gt 0 ] || { echo "--phases takes $ALL: none named" >&2; exit 2; }
for p in "${named[@]}"; do [[ ,$ALL, == *",$p,"* ]] || { echo "--phases takes $ALL (legacy pypi/packages/smoke retired): no '$p'" >&2; exit 2; }; done
want() { [[ ,$PHASES, == *",$1,"* ]]; }
[ $# -gt 0 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0" >&2; exit 2; }
for id in "$@"; do
  [[ $id =~ ^[0-9]+$ ]] || { echo "error: gate must be numeric release-gate.yml run ID(s), not '$id' (bare URLs are refused)" >&2; exit 2; }
done
gates="$*"
set_=$("$HERE/verify.sh" --release "$@")
field() { jq -r ".$1 // empty" <<< "$set_"; }
mapfile -t models < <(jq -r '.models[]?' <<< "$set_")
if want images && [ -n "$(field cozy_sha256)$(field strassen_sha256)" ] && [ -z "$IMAGES" ]; then
  echo "the set moves cozy or strassen: pass --images '<profile>=sha256:… …'" >&2; exit 2
fi
"$HERE/defaults.sh" "$HERE/.." "${models[@]}" ||
  { echo "not every built-in model default is public or held (above): nothing promoted" >&2; exit 1; }
if want models; then
  for m in "${models[@]}"; do
    cozy --json model show "$m" > /dev/null 2>&1 || { echo "the Hub does not hold $m: nothing promoted" >&2; exit 1; }
  done
fi
WHY=
done_cozy() {
  local latest
  [ -n "$(field cozy_sha256)" ] || return 0
  latest=$(gh api repos/cozy-creator/cozy-creator/releases/latest -q .tag_name 2> /dev/null || true)
  [ "$latest" = "v$(field cozy)" ] || { WHY="cozy v$(field cozy) is not Latest (${latest:-unread} is)"; return 1; }
}
done_models() {
  local m
  for m in "${models[@]}"; do
    [ "$(cozy --json model show "$m" 2> /dev/null | jq -r '.visibility // empty')" = public ] || { WHY="$m is not public"; return 1; }
  done
}
left= ordered= stood=
for p in ${ALL//,/ }; do
  if want "$p"; then
    ordered="$ordered${ordered:+, }$p"
    for q in $left; do
      [[ " $stood " == *" $q "* ]] && continue
      "done_$q" || { echo "--phases: $p stands on $q, which has not happened: $WHY. Nothing promoted" >&2; exit 1; }
      stood="$stood $q"
    done
  else left="$left $p"; fi
done
echo "phases: $ordered${stood:+ (standing on$stood, read now)}${DRY:+; dry run}"
go() {
  local repo=$1 workflow=$2 since id; shift 2
  echo "+ gh workflow run $workflow -R $repo $*"
  [ -z "$DRY" ] || return 0
  since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  gh workflow run "$workflow" -R "$repo" "$@"
  for _ in $(seq 20); do
    sleep 15
    id=$(gh run list -R "$repo" -w "$workflow" -e workflow_dispatch -L 5 --json databaseId,createdAt \
      -q "[.[] | select(.createdAt >= \"$since\")] | last | .databaseId // empty")
    [ -z "$id" ] || break
  done
  [ -n "$id" ] || { echo "$workflow's run did not appear on $repo: nothing after it promoted" >&2; exit 1; }
  gh run watch "$id" -R "$repo" --exit-status --interval 60 > /dev/null || { echo "$workflow run $id failed: nothing after it promoted" >&2; exit 1; }
  echo "  $workflow run $id passed"
}
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
c=$(field cozy)
if want cozy && [ -n "$(field cozy_sha256)" ] && [ "$(gh release view "v$c" -R cozy-creator/cozy-creator --json isPrerelease -q .isPrerelease 2>/dev/null)" = true ]; then
  go cozy-creator/cozy-creator cozy-promote.yaml -f tag="v$c" -f gate="$gates"
fi
if want models; then
  for m in "${models[@]}"; do
    shown=$(cozy --json model show "$m")
    [ "$(jq -r '.visibility // empty' <<< "$shown")" != public ] || { echo "  $m is public already"; continue; }
    mapfile -t checkpoints < <(jq -r '[.. | objects | select(has("lane") and has("checkpoint")) | .checkpoint] | unique[]' <<< "$shown")
    run cozy model publish "${m%@*}" "${m#*@}" "${checkpoints[@]}" -y
  done
fi
! want images || [ -z "$IMAGES" ] || go cozy-creator/tensorhub worker-images-publish.yaml --ref master -f mode=promote -f digests="$IMAGES"
echo "promoted (${PHASES//,/, }): $(jq -c . <<< "$set_").$(want images && echo ' Then update the Hub pin to this set.')"
