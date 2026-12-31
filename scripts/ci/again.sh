# shellcheck shell=bash
# Sourced. `again <command>` runs it until it works, five times at most: an answer of GitHub's can break off. The command must bear being done twice.
again() {
  local n
  for n in 2 4 6 8; do
    "$@" && return
    echo "again in $n s: $1 ${2-} ${3-}" >&2
    sleep "$n"
  done
  "$@"
}
