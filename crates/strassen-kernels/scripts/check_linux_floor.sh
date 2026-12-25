#!/usr/bin/env bash
# Fails when a library can't load on the oldest Linux that scripts/patch-installers.sh names: glibc 2.28 with gcc 8's
# libstdc++ and libgcc, as in RHEL 8 (cr-538). It may ask for no newer symbols, and its segments must be aligned, which glibc
# has only stopped asking for in 2.35.
#
# Usage: crates/strassen-kernels/scripts/check_linux_floor.sh <library>...
set -euo pipefail
bad=0
for lib in "$@"; do
    versions="$(readelf -W -V "$lib")"
    while read -r need; do
        case "$need" in
            GLIBC_*) has=GLIBC_2.28 ;;
            GLIBCXX_*) has=GLIBCXX_3.4.25 ;;
            CXXABI_*) has=CXXABI_1.3.11 ;;
            GCC_*) has=GCC_7.0.0 ;;
            *) continue ;;
        esac
        [[ "$(printf '%s\n' "$need" "$has" | LC_ALL=C sort -V | tail -1)" != "$has" ]] || continue
        bad=1
        echo "error: ${lib##*/} needs $need, newer than $has:" \
            "$(readelf -W --dyn-syms "$lib" | awk -v v="@$need" '$7 == "UND" && index($8 "|", v "|") { print substr($8, 1, index($8, "@") - 1) }' | paste -sd' ')" >&2
    done < <(sed -nE 's/.* Name: ([A-Z]+_[^ ]+) .*/\1/p' <<< "$versions" | sort -u)

    segments="$(readelf -W -l "$lib")"
    while read -r _ offset address rest; do
        (( (address - offset) % ${rest##* } == 0 )) && continue
        bad=1
        echo "error: ${lib##*/} has a misaligned segment at $offset" >&2
    done < <(grep -E '^ +LOAD ' <<< "$segments")
done
exit "$bad"
