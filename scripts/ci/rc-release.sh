# shellcheck shell=bash
# Sourced by the steps that publish an RC's build. They set $REPO, $tag and $held, the names of the release's assets.

# `again <command>` runs it until it works, five times at most: an answer of GitHub's can break off. The command must bear being done twice.
again() {
  local n
  for n in 2 4 6 8; do
    "$@" && return
    echo "again in $n s: $1 ${2-} ${3-}" >&2
    sleep "$n"
  done
  "$@"
}

# The index's file $1 as the release has it, or as a swap that broke off left it. Nothing if it has neither.
index() {
  local name
  for name in "$1" "$1.old"; do
    if grep -qxF "$name" <<< "$held"; then
      again gh release download "$tag" -R "$REPO" -p "$name" -O "$RUNNER_TEMP/index" --clobber && cat "$RUNNER_TEMP/index"
      return
    fi
  done
}
