#!/bin/bash
# verify.sh [--release] [--tag TAG] [--unchanged FILE] <gate run id | gate dir>...:
# prints the candidate set that passed (candidate.json, minus .label) and exits 0 only when every run is a
# completed `success` dispatch of release-gate.yml on a trusted branch/commit, every expected SKU/job artifact
# is present with a passing (or lead-accepted) verdict, and all gated the identical set.
# Keeps 100% compatibility with `.github/workflows/cozy-promote.yaml` (`cozy_sha256` matches the candidate tarball binary).
# --release: every row of escaped.tsv passed on a matching SKU, or is covered by escaped-accepted.tsv or --unchanged FILE,
# and live prerelease SHA256SUMS / binary digests match candidate.json (xs-248, xs-249).
# --tag TAG: explicitly verify live prerelease TAG's SHA256SUMS/sha256.sum and binary digests against candidate.json.
# --unchanged FILE: a required row not re-run in these gates stands on an earlier passing gate's run ID in FILE when git diff
# on cozy-creator between the two sets touches none of escaped-paths.tsv's patterns (or only version-only.py bumps).
set -euo pipefail
RELEASE= UNCHANGED= TAG=
while [ $# -gt 0 ]; do
  case $1 in
    --release) RELEASE=1; shift ;;
    --tag) TAG=${2:?--tag TAG}; shift 2 ;;
    --unchanged) UNCHANGED=${2:?--unchanged FILE}; shift 2 ;;
    --checkouts) echo "verify.sh: --checkouts is retired (unified cozy-creator repo only)" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { sed -n '2,11s/^# \{0,1\}//p' "$0" >&2; exit 2; }
[ -z "$UNCHANGED" ] || [ -n "$RELEASE" ] || { echo "--unchanged goes with --release" >&2; exit 2; }
dirs=() heads=() has_run_id= tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

# trusted <run id>: commit SHA when run is a completed `success` repository-owned workflow_dispatch of
# release-gate.yml on a trusted branch (master, rc/*, release/*) whose head_sha is in that branch's history.
trusted() {
  local meta head_sha head_branch cmp_status
  meta=$(gh api "repos/cozy-creator/cozy-creator/actions/runs/$1") || return 1
  head_sha=$(jq -er '
    select(.repository.full_name == "cozy-creator/cozy-creator" and
      .head_repository.full_name == "cozy-creator/cozy-creator" and
      .event == "workflow_dispatch" and .path == ".github/workflows/release-gate.yml" and
      .status == "completed" and .conclusion == "success" and
      ((.head_branch // "") | test("^(master|rc/[^/]+|release/[^/]+)$")))
    | .head_sha' <<< "$meta") || return 1
  head_branch=$(jq -er '.head_branch' <<< "$meta") || return 1
  cmp_status=$(gh api "repos/cozy-creator/cozy-creator/compare/$head_sha...$head_branch" -q .status 2>/dev/null || true)
  case "$cmp_status" in
    ahead | identical) ;;
    *)
      echo "$1: commit $head_sha is not in trusted branch $head_branch (compare status: ${cmp_status:-unverified})" >&2
      return 1 ;;
  esac
  echo "$head_sha"
}

# verify_run_artifacts <run id> <download dir> <matrix dir>: ensure every job succeeded and every expected SKU
# from gate-matrix (when present) and from the run's non-skipped `gate *` jobs produced a gate artifact dir.
verify_run_artifacts() {
  local run_id=$1 dl_dir=$2 matrix_dir=$3
  local jobs_json bad_jobs gate_jobs_count expected_skus_jobs sku key found d bk
  jobs_json=$(gh api --paginate "repos/cozy-creator/cozy-creator/actions/runs/$run_id/jobs" | jq -s '{jobs: [.[].jobs[]]}') \
    || { echo "$run_id: failed to query workflow jobs" >&2; return 1; }
  bad_jobs=$(jq -r '.jobs[] | select(.conclusion != "skipped" and .conclusion != "success") | "\(.name) (\(.conclusion // .status))"' <<< "$jobs_json")
  if [ -n "$bad_jobs" ]; then
    echo "$run_id: non-success jobs in workflow run: $(paste -sd', ' <<< "$bad_jobs")" >&2
    return 1
  fi
  mapfile -t expected_skus_jobs < <(jq -r '.jobs[] | select(.conclusion != "skipped" and (.name | startswith("gate "))) | .name' <<< "$jobs_json")
  gate_jobs_count=${#expected_skus_jobs[@]}
  if [ "$gate_jobs_count" -eq 0 ]; then
    echo "$run_id: workflow run contains no executed gate jobs" >&2
    return 1
  fi

  local run_dirs=()
  if [ -f "$dl_dir/verdict.txt" ]; then
    run_dirs+=("$dl_dir")
  else
    for d in "$dl_dir"/gate-*; do
      [ -d "$d" ] || continue
      [ "$(basename "$d")" = "gate-matrix" ] && continue
      run_dirs+=("$d")
    done
  fi
  if [ "${#run_dirs[@]}" -lt "$gate_jobs_count" ]; then
    echo "$run_id: expected $gate_jobs_count gate artifacts (for ${#expected_skus_jobs[@]} gate jobs), found ${#run_dirs[@]}" >&2
    return 1
  fi

  # Check every expected entry from the select job's gate-matrix artifact when present.
  if [ -f "$matrix_dir/gate-matrix.json" ]; then
    local expected_keys=()
    mapfile -t expected_keys < <(jq -r '(.matrix // .)[] | "\(.sku)-\(.key)"' "$matrix_dir/gate-matrix.json")
    for key in "${expected_keys[@]}"; do
      found=
      for d in "${run_dirs[@]}"; do
        bk=$(cat "$d/baseline-key" 2>/dev/null || true)
        if [ "$(basename "$d")" = "gate-$key" ] || [ "$bk" = "$key" ]; then
          [ -f "$d/verdict.txt" ] && [ -f "$d/candidate.json" ] && found=1 && break
        fi
      done
      [ -n "$found" ] || { echo "$run_id: missing gate artifact for matrix entry '$key'" >&2; return 1; }
    done
  fi

  # Also check every non-skipped `gate <sku> <suite>` job has a matching artifact dir (covers historical runs without gate-matrix).
  local job_name job_sku
  for job_name in "${expected_skus_jobs[@]}"; do
    job_sku=$(awk '{print $2}' <<< "$job_name")
    found=
    for d in "${run_dirs[@]}"; do
      bk=$(cat "$d/baseline-key" 2>/dev/null || true)
      if [[ "$(basename "$d")" == "gate-$job_sku-"* ]] || [[ "$bk" == "$job_sku-"* ]] || [ "$bk" = "$job_sku" ]; then
        [ -f "$d/verdict.txt" ] && [ -f "$d/candidate.json" ] && found=1 && break
      fi
    done
    [ -n "$found" ] || { echo "$run_id: missing gate artifact for job '$job_name'" >&2; return 1; }
  done

  for d in "${run_dirs[@]}"; do
    dirs+=("$d")
  done
}

# verify_live_release <tag> <candidate_json>: verify the live prerelease's checksum manifest and binary digests
# match candidate.json so assets cannot be swapped after the gate ran (xs-248, xs-249).
verify_live_release() {
  local check_tag=$1 cand=$2
  local rel_dir="$tmp/live-release" assets sums_name live_sums_sha cand_sums_sha archive expected_tar_sha actual_tar_sha actual_bin_sha cand_cozy_sha
  mkdir -p "$rel_dir"
  assets=$(gh release view "$check_tag" -R cozy-creator/cozy-creator --json assets -q '.assets[].name') \
    || { echo "$check_tag: failed to read live release metadata" >&2; return 1; }
  if grep -qxF "SHA256SUMS" <<< "$assets"; then
    sums_name="SHA256SUMS"
  elif grep -qxF "sha256.sum" <<< "$assets"; then
    sums_name="sha256.sum"
  else
    echo "$check_tag: live release has neither SHA256SUMS nor sha256.sum" >&2
    return 1
  fi
  gh release download "$check_tag" -R cozy-creator/cozy-creator -p "$sums_name" -D "$rel_dir" --clobber >&2
  live_sums_sha=$(sha256sum "$rel_dir/$sums_name" | awk '{print $1}')
  cand_sums_sha=$(jq -r '.cozy_sums_sha256 // empty' <<< "$cand")
  if [[ "$check_tag" == v* ]] && [ -z "$cand_sums_sha" ]; then
    echo "$check_tag: gated candidate.json is missing cozy_sums_sha256 (required for v* promotion)" >&2
    return 1
  fi
  if [ -n "$cand_sums_sha" ] && [ "$cand_sums_sha" != "$live_sums_sha" ]; then
    echo "$check_tag: live $sums_name sha256 ($live_sums_sha) does not match gated candidate ($cand_sums_sha)" >&2
    return 1
  fi
  cand_cozy_sha=$(jq -r '.cozy_sha256 // empty' <<< "$cand")
  if [ -n "$cand_cozy_sha" ]; then
    archive="cozy-x86_64-unknown-linux-gnu.tar.gz"
    expected_tar_sha=$(awk -v f="$archive" '{ n=$2; sub(/^\*/, "", n); if (n == f) { print tolower($1); exit } }' "$rel_dir/$sums_name")
    [ -n "$expected_tar_sha" ] || { echo "$check_tag: $sums_name has no entry for $archive" >&2; return 1; }
    gh release download "$check_tag" -R cozy-creator/cozy-creator -p "$archive" -D "$rel_dir" --clobber >&2
    actual_tar_sha=$(sha256sum "$rel_dir/$archive" | awk '{print $1}')
    [ "$actual_tar_sha" = "$expected_tar_sha" ] \
      || { echo "$check_tag: $archive sha256 ($actual_tar_sha) does not match live $sums_name ($expected_tar_sha)" >&2; return 1; }
    mkdir -p "$rel_dir/unpacked"
    tar -xzf "$rel_dir/$archive" -C "$rel_dir/unpacked"
    actual_bin_sha=$(sha256sum "$rel_dir/unpacked/cozy-x86_64-unknown-linux-gnu/cozy" | awk '{print $1}')
    [ "$actual_bin_sha" = "$cand_cozy_sha" ] \
      || { echo "$check_tag: live cozy binary sha256 ($actual_bin_sha) does not match gated candidate ($cand_cozy_sha)" >&2; return 1; }
  fi
  echo "$check_tag: verified live $sums_name ($live_sums_sha) and candidate binary digest" >&2

  # If candidate also names an immutable strassen-v* sidecar tag, verify its live STRASSEN-SHA256SUMS and sidecar archive
  # digest (cl-1359: standalone cozy-runtime is retired and ships embedded inside cozy; strassen-runtime-*.tar.gz packs
  # the cozy-llama sidecar bundle and its archive digest is what Engine records as strassen_sha256).
  local ss_tag ss_sha ss_sums_cand ss_dir ss_sums_name ss_live_sha ss_arc ss_exp_tar ss_act_tar
  ss_tag=$(jq -r '.strassen // empty' <<< "$cand")
  ss_sha=$(jq -r '.strassen_sha256 // empty' <<< "$cand")
  ss_sums_cand=$(jq -r '.strassen_sums_sha256 // empty' <<< "$cand")
  if [[ "$ss_tag" == strassen-v* ]] && [ -n "$ss_sha$ss_sums_cand" ]; then
    ss_dir="$tmp/live-strassen"
    mkdir -p "$ss_dir"
    assets=$(gh release view "$ss_tag" -R cozy-creator/cozy-creator --json assets -q '.assets[].name') \
      || { echo "$ss_tag: failed to read live Strassen release metadata" >&2; return 1; }
    if grep -qxF "STRASSEN-SHA256SUMS" <<< "$assets"; then
      ss_sums_name="STRASSEN-SHA256SUMS"
    elif grep -qxF "SHA256SUMS" <<< "$assets"; then
      ss_sums_name="SHA256SUMS"
    else
      echo "$ss_tag: live Strassen release has no STRASSEN-SHA256SUMS or SHA256SUMS" >&2
      return 1
    fi
    gh release download "$ss_tag" -R cozy-creator/cozy-creator -p "$ss_sums_name" -D "$ss_dir" --clobber >&2
    ss_live_sha=$(sha256sum "$ss_dir/$ss_sums_name" | awk '{print $1}')
    if [ -n "$ss_sums_cand" ] && [ "$ss_sums_cand" != "$ss_live_sha" ]; then
      echo "$ss_tag: live $ss_sums_name sha256 ($ss_live_sha) does not match gated candidate ($ss_sums_cand)" >&2
      return 1
    fi
    if [ -n "$ss_sha" ]; then
      ss_arc="strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"
      ss_exp_tar=$(awk -v f="$ss_arc" '{ n=$2; sub(/^\*/, "", n); if (n == f) { print tolower($1); exit } }' "$ss_dir/$ss_sums_name")
      [ -n "$ss_exp_tar" ] || { echo "$ss_tag: $ss_sums_name has no entry for $ss_arc" >&2; return 1; }
      gh release download "$ss_tag" -R cozy-creator/cozy-creator -p "$ss_arc" -D "$ss_dir" --clobber >&2
      ss_act_tar=$(sha256sum "$ss_dir/$ss_arc" | awk '{print $1}')
      [ "$ss_act_tar" = "$ss_exp_tar" ] \
        || { echo "$ss_tag: $ss_arc sha256 ($ss_act_tar) does not match live $ss_sums_name ($ss_exp_tar)" >&2; return 1; }
      [ "$ss_act_tar" = "$ss_sha" ] \
        || { echo "$ss_tag: live $ss_arc sha256 ($ss_act_tar) does not match gated candidate ($ss_sha)" >&2; return 1; }
    fi
    echo "$ss_tag: verified live $ss_sums_name ($ss_live_sha) and candidate Strassen sidecar digest" >&2
  fi
}

for e in "$@"; do
  if [[ $e =~ ^[0-9]+$ ]]; then
    has_run_id=1
    h=$(trusted "$e") || { echo "$e: not a completed passing trusted release-gate dispatch" >&2; exit 1; }
    heads+=("$h")
    mkdir -p "$tmp/$e" "$tmp/$e-matrix"
    gh run download "$e" -R cozy-creator/cozy-creator -n gate-matrix -D "$tmp/$e-matrix" >/dev/null 2>&1 || true
    gh run download "$e" -R cozy-creator/cozy-creator -p 'gate-*' -D "$tmp/$e" >&2
    verify_run_artifacts "$e" "$tmp/$e" "$tmp/$e-matrix" || exit 1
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

# Verify live prerelease SHA256SUMS and binary digests when --tag is passed or when --release verifies run ID(s).
check_tag=$TAG
if [ -z "$check_tag" ] && [ -n "$RELEASE" ] && [ -n "$has_run_id" ]; then
  cozy_v=$(jq -r '.cozy // empty' <<< "$first")
  if [[ "$cozy_v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    check_tag="v$cozy_v"
  fi
fi
if [ -n "$check_tag" ]; then
  verify_live_release "$check_tag" "$first" || exit 1
fi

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
    [ -n "$h" ] || { h=$(trusted "$run") && echo "$h" > "$tmp/u$run.sha"; } || { echo "$run: not a completed passing trusted release-gate dispatch"; return 1; }
    [ -d "$tmp/u$run" ] || gh run download "$run" -R cozy-creator/cozy-creator -p 'gate-*' -D "$tmp/u$run" >&2 || { echo "$run: no gate artifact"; return 1; }
    for d in "$tmp/u$run"/gate-*; do
      [ -d "$d" ] && [ "$(basename "$d")" != "gate-matrix" ] || continue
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
