#!/bin/bash
# verify.sh <gate run id | gate dir>...: prints the candidate set that passed (candidate.json, minus .label) and exits 0
# only when every SKU's gate passed (or the lead accepted its FAIL) and all gated the identical set.
# Keeps 100% compatibility with `.github/workflows/cozy-promote.yaml` (`cozy_sha256` matches the candidate tarball binary).
# --release: every row of escaped.tsv passed on a matching SKU, or is covered by escaped-accepted.tsv or --unchanged FILE.
# --unchanged FILE: a required row not re-run in these gates stands on an earlier passing gate's run ID in FILE when git diff
# on cozy-creator between the two sets touches none of escaped-paths.tsv's patterns (or only version-only.py bumps).
set -euo pipefail
RELEASE= UNCHANGED=
while [ $# -gt 0 ]; do
  case $1 in
    --release) RELEASE=1; shift ;;
    --unchanged) UNCHANGED=${2:?--unchanged FILE}; shift 2 ;;
    --checkouts) echo "verify.sh: --checkouts is retired (unified cozy-creator repo only)" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { sed -n '2,8s/^# \{0,1\}//p' "$0" >&2; exit 2; }
[ -z "$UNCHANGED" ] || [ -n "$RELEASE" ] || { echo "--unchanged goes with --release" >&2; exit 2; }
dirs=() heads=() tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# trusted <run id>: commit SHA when run is a completed, repository-owned workflow_dispatch of release-gate.yml.
trusted() {
  gh api "repos/cozy-creator/cozy-creator/actions/runs/$1" | jq -er '
    select(.repository.full_name == "cozy-creator/cozy-creator" and
      .head_repository.full_name == "cozy-creator/cozy-creator" and
      .event == "workflow_dispatch" and .path == ".github/workflows/release-gate.yml" and
      .status == "completed" and (.conclusion == "success" or .conclusion == "failure")) | .head_sha'
}
for e in "$@"; do
  if [[ $e =~ ^[0-9]+$ ]]; then
    h=$(trusted "$e") || { echo "$e: not a completed trusted release-gate dispatch" >&2; exit 1; }
    heads+=("$h")
    gh run download "$e" -R cozy-creator/cozy-creator -p 'gate-*' -D "$tmp/$e" >&2
    for d in "$tmp/$e"/gate-*; do [ -d "$d" ] && dirs+=("$d"); done
  else
    dirs+=("$e") heads+=("")
  fi
done
[ ${#dirs[@]} -gt 0 ] || { echo "no gate in $*" >&2; exit 1; }
first=
for d in "${dirs[@]}"; do
  grep -qE '^VERDICT (PASS|FAIL .*accepted by the lead)' "$d/verdict.txt" 2>/dev/null \
    || { echo "$d: $(grep -s '^VERDICT' "$d/verdict.txt" || echo 'no verdict')" >&2; exit 1; }
  [ -f "$d/candidate.json" ] || { echo "$d: no candidate.json" >&2; exit 1; }
  c=$(jq -S 'del(.label)' "$d/candidate.json")
  [ -z "$first" ] || [ "$c" = "$first" ] || { echo "$d gated another set than ${dirs[0]}" >&2; exit 1; }
  first=$c
  echo "$d: $(grep '^VERDICT' "$d/verdict.txt")" >&2
done
if [ -n "$RELEASE" ]; then
  release=
  for k in cozy strassen; do
    v=$(jq -r --arg k "$k" '.[$k] // ""' <<< "$first")
    v=${v#strassen-v}; v=${v#strassen-rc-}; v=${v#v}; v=${v%%[-+]*}; v=${v%%.dev*}
    [ -z "$v" ] || release="$release${release:+,}$k=$v"
  done
  accepted=$(dirname "$0")/escaped-accepted.tsv
  bad=$(awk -F'\t' 'function ok(s) { return s ~ /^[^ \r]/ && s ~ /[^ \r]$/ }
    !/^#/ && NF && !(NF == 5 && ok($1) && ok($2) && ok($3) && ok($4) && ok($5)) {printf " %d", NR}' "$accepted" 2>/dev/null || true)
  [ -z "$bad" ] || { echo "escaped-accepted.tsv: line$bad: not <row> <why it was not run> <who accepted it> <date> <release>, tab-separated, all five filled" >&2; exit 1; }
  has_cand=$(jq -r '(.cozy_sha256 // "") + (.strassen_sha256 // "") + (.strassen // "")' <<< "$first")
  required() {
    [ -n "$1" ] || return 0
    [ -n "$has_cand" ] && { WHY="candidate build carries unified cozy/strassen"; return 0; }
    WHY="no candidate digest changed"; return 1
  }
  top= && [ -z "$UNCHANGED" ] || top=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
  declare -A repo=([cr]=$top [st]=$top [rg]=$top)
  paths=$(dirname "$0")/escaped-paths.tsv
  at() {
    local v c
    case $1 in
      rg) echo "${3:-}"; return ;;
      cr) c=$(jq -r '.cozy_commit // empty' <<< "$2")
          [ -n "$c" ] && { echo "$c"; return; }
          v=$(jq -r '.cozy // empty' <<< "$2") ;;
      st) c=$(jq -r '.strassen_commit // empty' <<< "$2")
          [ -n "$c" ] && { echo "$c"; return; }
          v=$(jq -r '.strassen // empty' <<< "$2")
          if [[ $v =~ ^strassen-v[0-9][A-Za-z0-9._-]*$ ]]; then echo "$v"; return; fi ;;
    esac
    if [[ $v =~ \+(dev\.)?g([0-9a-f]{7,40}) ]]; then echo "${BASH_REMATCH[2]}"
    elif [ "$1" = cr ] && [[ $v =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then echo "v$v"; fi
  }
  unchanged() {
    local row=$1 skus=$2 run line h d old= sku k p a b c files pats=() spec bs changed=() said versions=
    run=$(awk -F'\t' -v r="$row" '$1 == r {print $2; exit}' "$UNCHANGED")
    [[ $run =~ ^[0-9]+$ ]] || { echo "not in $UNCHANGED"; return 1; }
    line=$(awk -F'\t' -v r="$row" '$1 == r {print $2; exit}' "$paths" 2>/dev/null)
    [ -n "$line" ] || { echo "no escaped-paths.tsv line: it can only pass"; return 1; }
    h=$(cat "$tmp/u$run.sha" 2>/dev/null) || h=
    [ -n "$h" ] || { h=$(trusted "$run") && echo "$h" > "$tmp/u$run.sha"; } || { echo "$run: not a completed trusted release-gate dispatch"; return 1; }
    [ -d "$tmp/u$run" ] || gh run download "$run" -R cozy-creator/cozy-creator -p 'gate-*' -D "$tmp/u$run" >&2 || { echo "$run: no gate artifact"; return 1; }
    for d in "$tmp/u$run"/gate-*; do
      sku=$(cat "$d/baseline-key" 2>/dev/null); sku=${sku%-$(paste -sd- "$d/suites" 2>/dev/null)}
      [[ $sku == @($skus) ]] && grep -qE '^VERDICT (PASS|FAIL .*accepted by the lead)' "$d/verdict.txt" 2>/dev/null &&
        awk -F'\t' -v r="$row" '$1 == r && $2 == "PASS" {f = 1} END {exit !f}' "$d/expect.tsv" 2>/dev/null &&
        old=$(jq -S 'del(.label)' "$d/candidate.json") && break
    done
    [ -n "$old" ] || { echo "$run passed it on no SKU of $skus"; return 1; }
    expand() {
      local x m xs
      read -ra xs <<< "$1"
      for x in "${xs[@]}"; do
        if [[ $x == @* ]]; then m=$(awk -F'\t' -v m="$x" '$1 == m {print $2; exit}' "$paths"); expand "${m:-?:unknown-macro-${x#@}}"
        else echo "$x"; fi
      done
    }
    mapfile -t pats < <(expand "$line")
    for p in "${pats[@]}"; do
      a=${p#!}; case ${a%%:*} in cr | st | rg) ;; *) echo "escaped-paths.tsv: '$p' names invalid repo key '${a%%:*}'"; return 1 ;; esac
    done
    for k in cr st rg; do
      spec=()
      for p in "${pats[@]}"; do
        a=${p#!}; [ "${a%%:*}" = "$k" ] || continue
        if [ "$a" != "$p" ]; then spec+=(":(glob,exclude)${a#*:}"); else spec+=(":(glob)${a#*:}"); fi
      done
      [ ${#spec[@]} -gt 0 ] || continue
      a=$(at "$k" "$old" "$h")
      if [ "$k" = rg ]; then bs=("${heads[@]}"); else bs=("$(at "$k" "$first")"); fi
      for b in "${bs[@]}"; do
        [ -n "$a" ] && [ -n "$b" ] || { echo "$k: missing commit for comparison"; return 1; }
        for c in "$a" "$b"; do git -C "${repo[$k]}" rev-parse -q --verify "$c^{commit}" > /dev/null || { echo "$k: $c is not in ${repo[$k]}: fetch it"; return 1; }; done
        files=$(git -C "${repo[$k]}" diff --name-only "$a" "$b" -- "${spec[@]}") || { echo "$k: git diff ${a:0:10}..${b:0:10} failed"; return 1; }
        if [ -n "$files" ]; then
          mapfile -t changed <<< "$files"
          said=$(python3 -I "$(dirname "$0")/version-only.py" "${repo[$k]}" "$a" "$b" --files "${changed[@]}" |
            sed -n 's/^version only //p') || true
          files=$(grep -vxFf <(printf '%s\n' "$said") <<< "$files" || true)
          [ -z "$said" ] || versions="$versions $k:$(paste -sd, <<< "$said")"
        fi
        [ -z "$files" ] || { echo "changed since $run ($k ${a:0:10}..${b:0:10}): $(head -3 <<< "$files" | paste -sd' ')"; return 1; }
      done
    done
    echo "since $run on $(jq -r '[.cozy, (.strassen // "default"), (.executor_sha256[0:10] // "-")] | join(" · ")' <<< "$old"): none of its paths changed to this set${versions:+ but versions:$versions}"
  }
  missing=
  while IFS=$'\t' read -r row skus issue when; do
    [ -n "$row" ] && [ "${row:0:1}" != "#" ] || continue
    WHY=
    if ! required "${when:-}"; then echo "escaped $row ($issue) not required: $WHY" >&2; continue; fi
    hit= failed=
    for d in "${dirs[@]}"; do
      awk -F'\t' -v r="$row" '$1 == r && $2 == "FAIL" {f = 1} END {exit !f}' "$d/expect.tsv" 2>/dev/null && failed=$d
      sku=$(cat "$d/baseline-key" 2>/dev/null); sku=${sku%-$(paste -sd- "$d/suites" 2>/dev/null)}
      [[ $sku == @($skus) ]] || continue
      awk -F'\t' -v r="$row" '$1 == r && $2 == "PASS" {f = 1} END {exit !f}' "$d/expect.tsv" 2>/dev/null && { hit="$sku: $d"; break; }
    done
    took=$(awk -F'\t' -v r="$row" -v v="$release" '($1 "") == r && ($5 "") == v && v != "" {print "not run: " $2 "; accepted by " $3 ", " $4 ", for " $5; exit}' \
      "$accepted" 2>/dev/null || true)
    same=
    if [ -z "$hit" ] && [ -z "$failed" ] && [ -n "$UNCHANGED" ] && awk -F'\t' -v r="$row" '$1 == r {f = 1} END {exit !f}' "$UNCHANGED"; then
      same=$(unchanged "$row" "$skus") || { missing="$missing $row($skus, $issue; not unchanged: $same)"; continue; }
    fi
    if [ -n "$hit" ]; then echo "escaped $row ($issue) PASS on $hit${WHY:+ (required: $WHY)}" >&2
    elif [ -n "$same" ]; then echo "escaped $row ($issue) UNCHANGED $same" >&2
    elif [ -n "$took" ] && [ -z "$failed" ]; then echo "escaped $row ($issue) ACCEPTED on no SKU ($skus): $took" >&2
    else missing="$missing $row($skus, $issue${WHY:+; $WHY}${took:+${failed:+; accepted as not run, but it failed in $failed}})"; fi
  done < "$(dirname "$0")/escaped.tsv"
  [ -z "$missing" ] || { echo "a release gate must pass every escaped bug's cell, or escaped-accepted.tsv accept it for $release; not passed here:$missing" >&2; exit 1; }
fi
echo "$first"
