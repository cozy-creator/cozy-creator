#!/usr/bin/env bash
# The local memory-safety guard (xs-067, cl-722): unsafe only in unsafe-boundaries.txt's files.
# Cargo.lock advisory auditing lives in scripts/advisories.sh (.github/workflows/advisories.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

git grep -nE '\bunsafe ?(\{|fn |impl |extern |\()' -- '*.rs' ':!vendor/' | grep -vE '^[^:]+:[0-9]+:\s*//' | cut -d: -f1 | sort -u \
  | diff -u <(grep -v '^#' unsafe-boundaries.txt | sort) -
