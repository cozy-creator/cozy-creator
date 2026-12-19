#!/bin/sh
# Fast standalone POSIX source gate (`cr-411`, `xs-273`):
#   Enforces ZERO raw inline assembly (`asm`, `__asm`, `__asm__`, including
#   `asm volatile`, `asm __volatile__`, `__asm__ __volatile__`, and multiline
#   `asm\n(`) anywhere under `crates/strassen-kernels/csrc/` (`custom/`,
#   `adapted/`, `shims/`, `include/`, etc.) EXCEPT `crates/strassen-kernels/csrc/ptx/`.
#
# Requires zero CUDA / nvcc / Python — runs cleanly in CI and local pre-commit checks.
# Usage: scripts/check-ptx-isolation.sh [csrc_dir]
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
csrc_dir="${1:-$repo_root/crates/strassen-kernels/csrc}"

if [ ! -d "$csrc_dir" ]; then
    echo "check-ptx-isolation: csrc directory not found: $csrc_dir" >&2
    exit 2
fi

ptx_dir="$csrc_dir/ptx"
violations=0
scanned=0

# Strip C/C++ `//` line comments, `/* ... */` block comments, and `"..."` / `'...'` literals
# in a single O(N) linear pass, preserving line numbers, then match any standalone
# `asm`, `__asm`, or `__asm__` keyword token (catching `asm volatile`, `asm __volatile__`,
# `__asm__ __volatile__`, multiline `asm\n(`, MSVC `asm {`, etc.).
scan_file() {
    file="$1"
    awk '
        BEGIN {
            in_block = 0
            bad = 0
        }
        {
            line = $0
            n = length(line)
            out = ""
            i = 1
            in_str = 0
            in_chr = 0
            while (i <= n) {
                c = substr(line, i, 1)
                c2 = (i < n) ? substr(line, i, 2) : ""
                if (in_block) {
                    if (c2 == "*/") {
                        in_block = 0
                        out = out " "
                        i += 2
                        continue
                    }
                    i += 1
                    continue
                }
                if (in_str) {
                    if (c == "\\" && i < n) {
                        i += 2
                        continue
                    }
                    if (c == "\"") {
                        in_str = 0
                        out = out " "
                    }
                    i += 1
                    continue
                }
                if (in_chr) {
                    if (c == "\\" && i < n) {
                        i += 2
                        continue
                    }
                    if (c == "\047") {
                        in_chr = 0
                        out = out " "
                    }
                    i += 1
                    continue
                }
                if (c2 == "//") {
                    break
                }
                if (c2 == "/*") {
                    in_block = 1
                    i += 2
                    continue
                }
                if (c == "\"") {
                    in_str = 1
                    i += 1
                    continue
                }
                if (c == "\047") {
                    in_chr = 1
                    i += 1
                    continue
                }
                out = out c
                i += 1
            }
            if (out ~ /(^|[^A-Za-z0-9_])(__asm__|__asm|asm)([^A-Za-z0-9_]|$)/) {
                printf "%s:%d: raw inline asm outside csrc/ptx/: %s\n", FILENAME, NR, $0 > "/dev/stderr"
                bad = 1
            }
        }
        END {
            exit bad
        }
    ' "$file"
}

tmp_list=$(mktemp)
trap 'rm -f "$tmp_list"' EXIT HUP INT TERM

find "$csrc_dir" -type f \( \
    -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o \
    -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' -o -name '*.inl' \
\) | LC_ALL=C sort > "$tmp_list"

while IFS= read -r file; do
    case "$file" in
        "$ptx_dir"/*) continue ;;
    esac
    scanned=$((scanned + 1))
    if ! scan_file "$file"; then
        violations=$((violations + 1))
    fi
done < "$tmp_list"

if [ "$violations" -gt 0 ]; then
    echo "check-ptx-isolation: FAILED ($violations file(s) contain inline asm outside csrc/ptx/)" >&2
    exit 1
fi

echo "check-ptx-isolation: OK ($scanned source files scanned outside csrc/ptx/, 0 inline asm violations)"
