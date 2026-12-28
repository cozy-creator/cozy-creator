#!/usr/bin/env bash
# The kernels lie in the release whose program names them (cr-404): a version's in `v<x.y.z>`, a test build's in the RC's rolling `rc-<x.y.z>`.
# `KERNEL-PINS-<hash12>.toml` beside them lists a release's files with their checksums and addresses, signed by _build-kernels.yaml. Files
# are found by the hash of what they're made from (scripts/kernel-input-hash.sh), in whichever release holds them, and copied as they are.
#
#   plan <release> <set> <out> [<units>]   What <release> needs for this commit's kernels. Writes to <out>: kernel-pins.toml (what it will list), copies.tsv
#                                          (<from> <file> <sha256>), missing.tsv (what no release holds), and `release` and `complete` (true: nothing to do).
#                                          Without a <release> ("") the first that holds everything, else the newest RC's. <units>: files just built.
#   fill <release> <out> <bundle>          Puts them there, the signed list last. A version's release is made as a draft, an RC's is public.
#   check <release> <pins>                 Fails unless <release> holds every file that <pins> names, with its checksum.
#   publish <release> <files> <pins> <title> <notes>   A draft gets the program's files, is checked and becomes a prerelease.
#   pins <file> <set>                      This commit's list from a public release that holds all of its files, for a build that isn't published.
#   hash12 <checkout> <commit>...          The hash of each commit's kernels, as its files' names have it.
# <set>: linux-x86_64 or all.
set -euo pipefail
repo=${GITHUB_REPOSITORY:-cozy-creator/cozy-creator}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
fail() { echo "::error::$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
codegen() { cargo run --quiet --manifest-path "$root/crates/strassen-kernels/codegen/Cargo.toml" -- "$@"; }

# Every release this login sees, newest first, a line each. Drafts only show where it may write.
releases() {
  gh api --paginate "repos/$repo/releases?per_page=100" \
    --jq '.[] | {tag: .tag_name, draft, assets: [.assets[] | select(.state == "uploaded") | {name, sha256: ((.digest // "") | ltrimstr("sha256:"))}]}'
}
# look <release>: every release into $tmp/releases. GitHub allows two drafts with one tag, and files of both would count as one release's.
look() {
  releases > "$tmp/releases"
  [ "$(jq -r --arg tag "$1" 'select(.tag == $tag) | .tag' "$tmp/releases" | wc -l)" -le 1 ] || fail "there are two releases '$1': remove the draft that isn't wanted, then start again"
}
# held <releases> <release>: "<file> <sha256>" for each file it holds.
held() { jq -r --arg tag "$2" 'select(.tag == $tag) | .assets[] | "\(.name) \(.sha256)"' "$1"; }

# A list's entries, as `--add` takes them without the address: target|os|arch|sm|local_name|asset_name|sha256
rows() {
  awk -F'"' '
    function done() { if (v["asset_name"] != "") print v["target"] "|" v["os"] "|" v["arch"] "|" v["sm"] "|" v["local_name"] "|" v["asset_name"] "|" v["sha256"] }
    /^\[\[pin\]\]/ { done(); split("", v); in_pin = 1; next }
    in_pin && / = "/ { key = $1; sub(/ = $/, "", key); v[key] = $2 }
    END { done() }' "$1"
}

# list_of <pins>: the name such a list has in a release.
list_of() { awk -F'"' '/^kernel_input_hash = "/ { print "KERNEL-PINS-" substr($2, 1, 12) ".toml"; exit }' "$1"; }

# signed <file> <bundle>: whether _build-kernels.yaml signed it, on master, an RC or a version's tag.
signed() {
  local by=(--repo "$repo" --bundle "$2" --signer-workflow "$repo/.github/workflows/_build-kernels.yaml" --deny-self-hosted-runners) said ref
  said=$(gh attestation verify "$1" "${by[@]}" --format json) || return 1
  ref=$(jq -r '.[0].verificationResult.signature.certificate.sourceRepositoryRef // ""' <<< "$said")
  [[ $ref =~ ^refs/(heads/(master|rc/[0-9]+\.[0-9]+\.[0-9]+)|tags/v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?)$ ]] || return 1
  [ "$(jq -r '.[0].verificationResult.signature.certificate.buildSignerURI // ""' <<< "$said")" = "https://github.com/$repo/.github/workflows/_build-kernels.yaml@$ref" ] || return 1
  gh attestation verify "$1" "${by[@]}" --source-ref "$ref" > /dev/null
}

# listed <release>: its signed list for these kernels, into $tmp/<release>; false where it has none that counts.
listed() {
  local list=KERNEL-PINS-$hash12.toml at=$tmp/$1 named
  named=$(held "$tmp/releases" "$1" | cut -d' ' -f1)
  grep -qxF "$list" <<< "$named" && grep -qxF "$list.sigstore.jsonl" <<< "$named" || return 1
  gh release download "$1" -R "$repo" -p "$list" -p "$list.sigstore.jsonl" -D "$at" --clobber
  signed "$at/$list" "$at/$list.sigstore.jsonl" || { echo "::warning::$1's $list isn't signed as it should be" >&2; return 1; }
  grep -qxF "kernel_input_hash = \"$hash\"" "$at/$list" || { echo "::warning::$1's $list is for other kernels" >&2; return 1; }
}

# add_from <release or units> <rows>: takes each entry that nobody before had, and whose file is there with its checksum.
add_from() {
  local from=$1 row target sm asset sum there
  there=$(held "$tmp/releases" "$from")
  while IFS= read -r row; do
    IFS='|' read -r target _ _ sm _ asset sum <<< "$row"
    [ -z "${taken[$target $sm]:-}" ] || continue
    if [ "$from" != units ]; then
      # Of another release only what's needed; its own files stay as they are, for the programs that name them.
      [ "$from" = "$release" ] || grep -qxF "$target $sm" "$tmp/needed" || continue
      grep -qxF "$asset $sum" <<< "$there" || { echo "::warning::$from lacks $asset as its list has it" >&2; continue; }
    fi
    taken[$target $sm]=1
    adds+=(--add "$row|https://github.com/$repo/releases/download/$release/$asset")
    [ "$from" = "$release" ] || printf '%s\t%s\t%s\n' "$from" "$asset" "$sum" >> "$out/copies.tsv"
  done <<< "$2"
}

plan() {
  release=$1 set=$2 out=$3
  local units=${4:-} public order from meta dir complete=false
  case $set in linux-x86_64 | all) ;; *) fail "unknown set of kernels '$set'" ;; esac
  hash=$("$root/scripts/kernel-input-hash.sh"); [[ $hash =~ ^[0-9a-f]{64}$ ]] || fail "no hash of the kernels: '$hash'"
  hash12=${hash:0:12}; mkdir -p "$out"; : > "$out/copies.tsv"
  look "$release"
  codegen --missing-pins none --platform-set "$set" --expected-input-hash "$hash" | awk -F'\t' '{print $1 " " $4}' > "$tmp/needed"
  public=$(jq -r 'select(.draft | not) | .tag' "$tmp/releases")
  order=$(grep -E '^rc-' <<< "$public" || true; grep -E '^v[0-9]' <<< "$public" || true; grep -xF "kernel-blobs-$hash12" <<< "$public" || true)

  if [ -z "$release" ]; then
    for from in $order; do
      listed "$from" || continue
      release=$from adds=() taken=(); : > "$out/copies.tsv"
      add_from "$from" "$(rows "$tmp/$from/KERNEL-PINS-$hash12.toml")"
      merge
      [ -s "$out/missing.tsv" ] || { complete=true; break; }
    done
    [ $complete = true ] || release=$(grep -m1 -E '^rc-' <<< "$order") || fail "there's no RC's release to put the kernels into"
  fi
  if [ $complete = false ]; then
    adds=() taken=(); : > "$out/copies.tsv"
    for from in "$release" $(grep -vxF "$release" <<< "$order" || true); do
      if listed "$from"; then
        add_from "$from" "$(rows "$tmp/$from/KERNEL-PINS-$hash12.toml")"
      elif [ "$from" = "$release" ] && [[ $(held "$tmp/releases" "$from") == *"KERNEL-PINS-$hash12.toml "* ]] && grep -qxF "$from" <<< "$public"; then
        # Programs may name its files already: none is replaced on a list that can't be read just now.
        fail "$from is public and the signature of its KERNEL-PINS-$hash12.toml can't be confirmed; nothing was changed. Start again. If it stays so, remove that list from $from, not the kernels, and start _build-kernels.yaml for $from: files with the right checksum are left as they are"
      fi
    done
    if [ -n "$units" ]; then
      for dir in "$units"/*/; do
        [ -d "$dir" ] || continue # nothing had to be built
        [ -f "$dir/pin.meta" ] || fail "$dir has no pin.meta"
        meta=$(< "$dir/pin.meta")
        [ "$(sha "$dir$(cut -d'|' -f6 <<< "$meta")")" = "$(cut -d'|' -f7 <<< "$meta")" ] || fail "$dir isn't what was built"
        add_from units "$meta"
      done
    fi
    merge
    if [ ! -s "$out/copies.tsv" ] && [ ! -s "$out/missing.tsv" ] && cmp -s "$out/kernel-pins.toml" "$tmp/$release/KERNEL-PINS-$hash12.toml"; then complete=true; fi
  fi
  echo "$release" > "$out/release"; echo $complete > "$out/complete"
  { echo "kernels $hash12 ($set) for $release: complete $complete, $(wc -l < "$out/copies.tsv") files to copy, $(wc -l < "$out/missing.tsv") to build"; cat "$out/copies.tsv"; } >&2
}

# What $release will list, and what's missing from it.
merge() {
  local list=none
  : > "$out/kernel-pins.toml"
  if [ ${#adds[@]} -gt 0 ]; then
    codegen --merge-pins --input-hash "$hash" --out "$out/kernel-pins.toml" "${adds[@]}"; list=$out/kernel-pins.toml
  fi
  codegen --missing-pins "$list" --platform-set "$set" --expected-input-hash "$hash" > "$out/missing.tsv"
}

fill() {
  local release=$1 out=$2 bundle=$3 units=${4:-units} list from asset sum there dir
  list=$(list_of "$out/kernel-pins.toml")
  [ ! -s "$out/missing.tsv" ] || fail "$release would lack $(wc -l < "$out/missing.tsv") kernels"
  if ! gh release view "$release" -R "$repo" > /dev/null 2>&1; then
    case $release in
      rc-*) gh release create "$release" -R "$repo" --target "$SHA" --prerelease --latest=false --title "rc/${release#rc-} dev builds" --notes "The newest machine builds of rc/${release#rc-}, for dev homes (cl-922)." ;;
      *) gh release create "$release" -R "$repo" --target "$SHA" --draft --prerelease --latest=false --title "$release" --notes "" ;;
    esac || gh release view "$release" -R "$repo" > /dev/null
  fi
  look "$release"
  while IFS=$'\t' read -r from asset sum; do
    there=$(held "$tmp/releases" "$release" | awk -v file="$asset" '$1 == file {print $2}')
    [ "$there" != "$sum" ] || continue
    if [ "$from" = units ]; then
      dir=$(dirname "$(find "$units" -name "$asset" | head -1)")
    else
      dir=$tmp/copy; mkdir -p "$dir"; gh release download "$from" -R "$repo" -p "$asset" -D "$dir" --clobber
    fi
    [ "$(sha "$dir/$asset")" = "$sum" ] || fail "$from's $asset isn't what its list says"
    # One of that name with other bytes is what an ended run left: no list names it, or it would have been taken.
    gh release upload "$release" -R "$repo" --clobber "$dir/$asset"
    rm "$dir/$asset"
    echo "$asset, from $from" >&2
  done < "$out/copies.tsv"
  # The signature first, with those before it, so the list that's there has one at any moment.
  cp "$out/kernel-pins.toml" "$tmp/$list"; jq -c . "$bundle" > "$tmp/$list.sigstore.jsonl"
  if [[ $(held "$tmp/releases" "$release") == *"$list.sigstore.jsonl "* ]]; then
    gh release download "$release" -R "$repo" -p "$list.sigstore.jsonl" -O - > "$tmp/before"; cat "$tmp/before" >> "$tmp/$list.sigstore.jsonl"
  fi
  gh release upload "$release" -R "$repo" --clobber "$tmp/$list.sigstore.jsonl"
  gh release upload "$release" -R "$repo" --clobber "$tmp/$list"
  check "$release" "$out/kernel-pins.toml"
}

check() {
  local release=$1 pins=$2 row asset sum n=0
  look "$release"; held "$tmp/releases" "$release" > "$tmp/held"
  while IFS='|' read -r _ _ _ _ _ asset sum; do
    grep -qxF "$asset $sum" "$tmp/held" || fail "$release lacks $asset with checksum $sum"
    grep -qxF "url = \"https://github.com/$repo/releases/download/$release/$asset\"" "$pins" || fail "$pins has $asset at another address than $release's"
    n=$((n + 1))
  done < <(rows "$pins")
  [ $n -gt 0 ] || fail "$pins names no kernels"
  echo "$release holds all $n files of $pins" >&2
}

publish() {
  local release=$1 files=$2 pins=$3 title=$4 notes=$5 name sum kernels
  [ "$(gh release view "$release" -R "$repo" --json isDraft -q .isDraft)" = true ] || fail "$release is no draft"
  gh release upload "$release" -R "$repo" --clobber "$files"/*
  check "$release" "$pins"
  # An earlier try's files that this one doesn't have go.
  kernels=$(rows "$pins" | cut -d'|' -f6; list_of "$pins"; echo "$(list_of "$pins").sigstore.jsonl")
  while read -r name sum; do
    if [ -f "$files/$name" ]; then
      [ "$(sha "$files/$name")" = "$sum" ] || fail "$release's $name isn't the one that was built"
    elif ! grep -qxF "$name" <<< "$kernels"; then
      gh release delete-asset "$release" "$name" -R "$repo" -y
    fi
  done < "$tmp/held"
  for name in "$files"/*; do grep -qF "$(basename "$name") " "$tmp/held" || fail "$release lacks $(basename "$name")"; done
  gh release edit "$release" -R "$repo" --title "$title" --notes-file "$notes" --draft=false --prerelease --latest=false
}

pins() {
  plan "" "$2" "$tmp/out"
  [ "$(cat "$tmp/out/complete")" = true ] || fail "no release holds these kernels ($2): run _build-kernels.yaml first"
  mkdir -p "$(dirname "$1")"; cp "$tmp/out/kernel-pins.toml" "$1"
}

hash12() {
  local checkout=$1 commit; shift
  for commit in "$@"; do
    mkdir -p "$tmp/at-$commit"
    git -C "$checkout" archive "$commit" scripts/kernel-input-hash.sh crates/strassen-kernels | tar -x -C "$tmp/at-$commit"
    hash=$(bash "$tmp/at-$commit/scripts/kernel-input-hash.sh"); echo "${hash:0:12}"
  done
}

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
declare -A taken=(); adds=()
command=${1:?plan, fill, check, publish, pins or hash12}; shift
case $command in plan | fill | check | publish | pins | hash12) "$command" "$@" ;; *) fail "unknown command '$command'" ;; esac
