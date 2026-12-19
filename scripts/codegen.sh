#!/bin/sh
# Deterministic Rust, TypeScript, and Python typed model stub generator (`cr-405`).
# Usage:
#   scripts/codegen.sh --write   Regenerate all typed model stubs from cozy-model-catalog ALL_SPECS
#   scripts/codegen.sh --check   Verify generated stubs match byte-for-byte (CI drift gate)
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

if [ "$#" -eq 0 ]; then
    set -- --check
fi

exec cargo run --quiet -p cozy-codegen -- "$@"
