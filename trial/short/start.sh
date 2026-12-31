#!/bin/bash
# start.sh <cozy> <folder>: what the assistant writes as the short and as the full prompt of a picture, asked as a person asks (cl-1965). ON: the machine. END: stop by then, in seconds since 1970. Needs Qwen4 alone, about 25 s for each of 6.
mkdir -p "$2"; exec python3 -u "$(dirname "$(readlink -f "$0")")/short.py" "$1" "$2"
