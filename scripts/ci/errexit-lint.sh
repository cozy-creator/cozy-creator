#!/usr/bin/env bash
# scripts/ci/errexit-lint.sh (cl-1204, xs-274, ci.yaml): `set -e` in repository shell scripts only as
# a script's first command. Bash ignores it in a subshell, group or function whose status is tested
# (`|| fail`, `&&`, `if`, `!`). Such a block ends each step itself (`|| exit`, `|| return 1`).
# A new shell's own first command (`sh -c 'set -e; …'`) and heredoc bodies are not this shell's.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
# shellcheck disable=SC2016  # an awk program
bad=$(git ls-files -z 'scripts/*.sh' 'web/*.sh' 'crates/*.sh' | xargs -0 -r awk '
  FNR == 1 { first = 1; doc = "" }
  doc != "" { if ($0 ~ "^\t*" doc "$") doc = ""; next }
  /^[[:space:]]*(#|$)/ { next }
  /(^|[;&|({[:space:]])set[[:space:]]+(-[[:alnum:]]*e|-o[[:space:]]+errexit)/ && !/sh -c .set -e/ && !(first && /^set /) {
    print FILENAME ":" FNR ": " $0
  }
  { first = 0 }
  match($0, /<<-?[[:space:]]*[\047"]?[A-Za-z_][A-Za-z0-9_]*/) && !/<<</ {
    doc = substr($0, RSTART, RLENGTH); sub(/^<<-?[[:space:]]*[\047"]?/, "", doc)
  }')
[ -z "$bad" ] || { printf '::error::set -e past a script'"'"'s first command (scripts/ci/errexit-lint.sh):\n%s\n' "$bad"; exit 1; }
echo "errexit: set only as a script's first command"
