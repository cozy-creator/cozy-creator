#!/usr/bin/env bash
# defaults.sh [<cozy-creator checkout | builtins dir>] [<held org/name@release>...]: verify every model slot default in
# built-in Strassen and LLM package manifests (`crates/api/builtins/*.json`) is public on the Hub or held in `models`
# (candidate.json). Does NOT depend on the retired external cozy-creator/packages repo.
# Exit 0: every slot default is public or held. Exit 1: at least one default is private, absent, or unreadable. Exit 2: bad usage/retired flags.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=
while [ $# -gt 0 ]; do
  case $1 in
    --packages|--packages-ref|--runtime|--tensorfs)
      echo "error: $1 is retired; defaults.sh inspects built-in manifests in crates/api/builtins/*.json" >&2
      exit 2 ;;
    -h|--help)
      sed -n '2,5s/^# \{0,1\}//p' "$0" >&2
      exit 0 ;;
    *)
      if [ -z "$SRC" ] && { [ -d "$1" ] || [[ $1 == */* && ! $1 == *@* ]]; }; then
        SRC=$1; shift
      else
        break
      fi ;;
  esac
done
[ -n "$SRC" ] || SRC=$HERE/..
if [ -d "$SRC/crates/api/builtins" ]; then
  BUILTINS=$SRC/crates/api/builtins
elif compgen -G "$SRC/*.json" > /dev/null 2>&1; then
  BUILTINS=$SRC
else
  echo "unread: $SRC has neither crates/api/builtins nor *.json manifests" >&2
  exit 2
fi
began=$SECONDS
rooted() { case $1 in */*) echo "$1" ;; *) echo "_/$1" ;; esac; }
HELD=" $(for m in "$@"; do rooted "$m"; done | paste -sd' ') "
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
packages=0 unread=0; : > "$W/slots"
for jf in "$BUILTINS"/*.json; do
  [ -f "$jf" ] || continue
  p=$(basename "$jf" .json)
  packages=$((packages + 1))
  if jq -r --arg p "$p" '
      .entrypoints[]?
      | .name as $fn
      | .models[]?
      | select(.default != null)
      | [.default, "\($p) \($fn) \(.path | split(".") | last)"]
      | @tsv' "$jf" > "$W/$p.slots" 2> "$W/$p.err"; then
    cat "$W/$p.slots" >> "$W/slots"
  else
    unread=$((unread + 1))
    echo "unread $p: cannot read $jf: $(tail -n 1 "$W/$p.err" | grep . || echo 'invalid json')" >&2
  fi
done
[ "$packages" -gt 0 ] || { echo "unread: no built-in manifests in $BUILTINS" >&2; exit 1; }
where() { awk -F'\t' -v r="$1" '$1 == r {print $2}' "$W/slots" | paste -sd';' | sed 's/;/; /g'; }
held=0 public=0 refused=0; : > "$W/asked"
while read -r r; do
  if [[ $HELD == *" $(rooted "$r") "* ]]; then
    held=$((held + 1)); echo "held $r: one of the set's models: $(where "$r")"
  else
    echo "$r" >> "$W/asked"
  fi
done < <(cut -f1 "$W/slots" | sort -u)
awk '{print NR, $0}' "$W/asked" | xargs -r -P 4 -n 2 sh -c 'timeout 120 cozy --json model show "$2" > "$0/shown.$1" 2> /dev/null' "$W"
forward() {
  local want=${1##*@} to
  to=$(jq -r '.resolves_to // empty' <<< "$2" 2> /dev/null)
  if [ -z "$to" ] && [ "$(jq -r '.error.kind // empty' <<< "$2" 2> /dev/null)" = not_found ]; then
    to=$(timeout 120 cozy --json model show "${1%@*}" 2> /dev/null | jq -r '.release // empty' 2> /dev/null)
    [ "${to%.*}" = "${want%.*}" ] && [ "${to##*.}" -ge "${want##*.}" ] 2> /dev/null || return 1
  fi
  [ -n "$to" ] && [ "$(timeout 120 cozy --json model show "${1%@*}@$to" 2> /dev/null | jq -r '.visibility // empty' 2> /dev/null)" = public ] &&
    echo "$to"
}
i=0
while read -r r; do
  i=$((i + 1)) shown=$(cat "$W/shown.$i" 2> /dev/null)
  kind=$(jq -r 'if .visibility then .visibility elif .error.kind == "not_found" then "absent" else empty end' <<< "$shown" 2> /dev/null)
  if [ "$kind" != public ] && [ -n "$kind" ] && f=$(forward "$r" "$shown"); then
    public=$((public + 1)); echo "forwarded $r ($kind): loads public ${r%@*}@$f: $(where "$r")"; continue
  fi
  case $kind in
    public) public=$((public + 1)) ;;
    absent) refused=$((refused + 1))
      echo "FAIL $r: the Hub says \"$(jq -r .error.message <<< "$shown")\" and it is not in models: $(where "$r")" >&2 ;;
    '') unread=$((unread + 1)) why=$(jq -r '.error // empty | "\(.code): \(.message)"' <<< "$shown" 2> /dev/null)
      echo "unread $r: Hub did not answer (${why:-no answer from cozy model show}): $(where "$r")" >&2 ;;
    *) refused=$((refused + 1))
      echo "FAIL $r is $(jq -r .visibility <<< "$shown") and not in models: $(where "$r")" >&2 ;;
  esac
done < "$W/asked"
echo "defaults in $packages built-in packages: $(grep -c . "$W/slots") slot defaults name $((held + i)) releases:" \
  "$public public, $held held, $refused refused, $unread unread ($((SECONDS - began)) s)"
[ "$refused" = 0 ] && [ "$unread" = 0 ]
