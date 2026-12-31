#!/bin/bash
# guest.sh <cozy> <folder>: Ideogram 4.6 without a language model (cl-1924), after the guides' rows. ON and END come from there.sh.
set -u
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
COZY="$1" exec python3 -I "$here/words.py" "$2" 2>&1 | tee -a "$2/log.txt"
