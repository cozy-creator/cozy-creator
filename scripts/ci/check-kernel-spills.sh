#!/usr/bin/env bash
# Build-time register-spill gate (Rule 17) — pure bash + awk, zero Python.
#
# Parses `nvcc --ptxas-options=-v` compiler output (stdin or one/more log files),
# prints a per-kernel table (`kernel_name`, `arch`, `regs`, `smem_bytes`,
# `spill_stores_bytes`, `spill_loads_bytes`), and fails (`exit 1`) if any
# non-allowlisted compute kernel or device helper has `spill_stores > 0` or
# `spill_loads > 0`.
#
# Usage:
#   NVCC_EXTRA_FLAGS="--ptxas-options=-v" ./crates/strassen-kernels/scripts/build_sidecar.sh --arch sm120 2>&1 \
#     | ./scripts/ci/check-kernel-spills.sh
#   ./scripts/ci/check-kernel-spills.sh [--allowlist FILE] [--allow REGEX]... LOG_FILE...

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ALLOWLIST="${SCRIPT_DIR}/kernel-spill-allowlist.txt"

ALLOWLIST_FILE=""
USE_DEFAULT_ALLOWLIST="1"
ALLOW_PATTERNS=()
FAIL_ON_EMPTY="1"
SUMMARY_ONLY="0"
DEMANGLE="auto"
MAX_REGS="0"
INPUT_FILES=()

usage() {
    cat <<'EOF'
Usage: check-kernel-spills.sh [OPTIONS] [LOG_FILE ...]

Parses `nvcc --ptxas-options=-v` stderr/stdout logs and fails (`exit 1`) if any
non-allowlisted kernel has spill_stores_bytes > 0 or spill_loads_bytes > 0.

Options:
  --allowlist <FILE>   Path to allowlist file (one ERE regex per line; default:
                       scripts/ci/kernel-spill-allowlist.txt if present)
  --allow <REGEX>      Allowlist an additional kernel ERE regex (repeatable)
  --no-allowlist       Disable default allowlist file (strict 0 spills everywhere)
  --max-regs <N>       Optional max register ceiling for non-allowlisted kernels (0 = disabled)
  --summary-only       Print only spilling kernels and the summary line
  --allow-empty        Do not fail if 0 kernels were parsed from the log
  --demangle           Force C++ demangling via c++filt
  --no-demangle        Disable C++ demangling (show raw mangled symbol names)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --allowlist)
            [[ $# -ge 2 ]] || { echo "error: --allowlist requires a file path" >&2; exit 2; }
            ALLOWLIST_FILE="$2"
            USE_DEFAULT_ALLOWLIST="0"
            shift 2
            ;;
        --allow)
            [[ $# -ge 2 ]] || { echo "error: --allow requires a regex" >&2; exit 2; }
            ALLOW_PATTERNS+=("$2")
            shift 2
            ;;
        --no-allowlist)
            USE_DEFAULT_ALLOWLIST="0"
            ALLOWLIST_FILE=""
            shift
            ;;
        --max-regs)
            [[ $# -ge 2 ]] || { echo "error: --max-regs requires an integer" >&2; exit 2; }
            if ! [[ "$2" =~ ^[0-9]+$ ]]; then
                echo "error: --max-regs must be a non-negative integer, got '$2'" >&2
                exit 2
            fi
            MAX_REGS="$2"
            shift 2
            ;;
        --summary-only)
            SUMMARY_ONLY="1"
            shift
            ;;
        --allow-empty)
            FAIL_ON_EMPTY="0"
            shift
            ;;
        --demangle)
            DEMANGLE="1"
            shift
            ;;
        --no-demangle)
            DEMANGLE="0"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                INPUT_FILES+=("$1")
                shift
            done
            ;;
        -*)
            if [[ "$1" == "-" ]]; then
                INPUT_FILES+=("-")
                shift
            else
                echo "error: unknown option '$1'" >&2
                usage >&2
                exit 2
            fi
            ;;
        *)
            INPUT_FILES+=("$1")
            shift
            ;;
    esac
done

if [[ "${USE_DEFAULT_ALLOWLIST}" == "1" && -f "${DEFAULT_ALLOWLIST}" ]]; then
    ALLOWLIST_FILE="${DEFAULT_ALLOWLIST}"
fi

if [[ -n "${ALLOWLIST_FILE}" && ! -f "${ALLOWLIST_FILE}" ]]; then
    echo "error: allowlist file not found: ${ALLOWLIST_FILE}" >&2
    exit 2
fi

if [[ "${DEMANGLE}" == "auto" ]]; then
    if command -v c++filt >/dev/null 2>&1; then
        DEMANGLE="1"
    else
        DEMANGLE="0"
    fi
elif [[ "${DEMANGLE}" == "1" ]] && ! command -v c++filt >/dev/null 2>&1; then
    echo "warning: c++filt not found; continuing without demangling" >&2
    DEMANGLE="0"
fi

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/check-kernel-spills.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT

PARSED_TSV="${WORK_TMP}/parsed.tsv"
ALLOW_MERGED="${WORK_TMP}/allowlist.txt"
: > "${ALLOW_MERGED}"

if [[ -n "${ALLOWLIST_FILE}" ]]; then
    awk '{
        sub(/\r$/, "")
        if ($0 ~ /^[[:space:]]*#/ || $0 ~ /^[[:space:]]*$/) next
        print
    }' "${ALLOWLIST_FILE}" >> "${ALLOW_MERGED}"
fi
if [[ "${#ALLOW_PATTERNS[@]}" -gt 0 ]]; then
    printf '%s\n' "${ALLOW_PATTERNS[@]}" >> "${ALLOW_MERGED}"
fi

# Parse `nvcc --ptxas-options=-v` records into TSV:
#   raw_kernel_name \t arch \t regs \t smem_bytes \t spill_stores_bytes \t spill_loads_bytes
parse_ptxas_awk='
function emit_entry() {
    if (have_entry) {
        printf "%s\t%s\t%d\t%d\t%d\t%d\n", entry_name, entry_arch, entry_regs, entry_smem, entry_stores, entry_loads
        have_entry = 0
        entry_name = ""
        entry_arch = ""
        entry_regs = 0
        entry_smem = 0
        entry_stores = 0
        entry_loads = 0
    }
}
{
    sub(/\r$/, "")
    line = $0

    # Strip optional leading timestamp / prefix before "ptxas info"
    if (match(line, /ptxas info[[:space:]]*:[[:space:]]*Compiling entry function '\''[^'\'']+'\'' for '\''[^'\'']+'\''/)) {
        emit_entry()
        rest = substr(line, RSTART, RLENGTH)
        sub(/^.*Compiling entry function '\''/, "", rest)
        split(rest, parts, "'\'' for '\''")
        entry_name = parts[1]
        entry_arch = parts[2]
        sub(/'\''$/, "", entry_arch)
        entry_regs = 0
        entry_smem = 0
        entry_stores = 0
        entry_loads = 0
        have_entry = 1
        prop_fn = ""
        next
    }

    if (match(line, /ptxas info[[:space:]]*:[[:space:]]*Function properties for[[:space:]]+[^[:space:]]+/)) {
        rest = substr(line, RSTART, RLENGTH)
        sub(/^.*Function properties for[[:space:]]+/, "", rest)
        sub(/[[:space:]]*$/, "", rest)
        prop_fn = rest
        next
    }

    # Stack frame / spill line immediately following Function properties for <fn>
    if (prop_fn != "" && match(line, /[0-9]+[[:space:]]+bytes spill stores,[[:space:]]+[0-9]+[[:space:]]+bytes spill loads/)) {
        seg = substr(line, RSTART, RLENGTH)
        stores = seg
        sub(/[[:space:]]+bytes spill stores.*$/, "", stores)
        loads = seg
        sub(/^.*bytes spill stores,[[:space:]]+/, "", loads)
        sub(/[[:space:]]+bytes spill loads.*$/, "", loads)
        stores += 0
        loads += 0
        if (have_entry && prop_fn == entry_name) {
            entry_stores = stores
            entry_loads = loads
        } else if (stores > 0 || loads > 0) {
            # Non-inlined __device__ helper spilled registers; report it explicitly so it cannot hide.
            dev_arch = (have_entry && entry_arch != "") ? entry_arch : "unknown"
            printf "%s\t%s\t%d\t%d\t%d\t%d\n", prop_fn, dev_arch, 0, 0, stores, loads
        }
        prop_fn = ""
        next
    }

    if (have_entry && match(line, /ptxas info[[:space:]]*:[[:space:]]*Used[[:space:]]+[0-9]+[[:space:]]+registers/)) {
        seg = substr(line, RSTART, RLENGTH)
        regs = seg
        sub(/^.*Used[[:space:]]+/, "", regs)
        sub(/[[:space:]]+registers.*$/, "", regs)
        entry_regs = regs + 0

        smem = 0
        if (match(line, /[0-9]+[[:space:]]+bytes smem/)) {
            sseg = substr(line, RSTART, RLENGTH)
            sub(/[[:space:]]+bytes smem.*$/, "", sseg)
            smem = sseg + 0
        }
        entry_smem = smem
        emit_entry()
        prop_fn = ""
        next
    }
}
END {
    emit_entry()
}
'

if [[ "${#INPUT_FILES[@]}" -eq 0 ]]; then
    awk "${parse_ptxas_awk}" > "${PARSED_TSV}"
else
    for f in "${INPUT_FILES[@]}"; do
        if [[ "${f}" != "-" && ! -f "${f}" ]]; then
            echo "error: input log file not found: ${f}" >&2
            exit 2
        fi
    done
    awk "${parse_ptxas_awk}" "${INPUT_FILES[@]}" > "${PARSED_TSV}"
fi

KERNEL_COUNT="$(wc -l < "${PARSED_TSV}" | tr -d ' ')"
if [[ "${KERNEL_COUNT}" == "0" ]]; then
    if [[ "${FAIL_ON_EMPTY}" == "1" ]]; then
        echo "check-kernel-spills: FAIL (0 kernels parsed; ensure nvcc ran with --ptxas-options=-v)" >&2
        exit 1
    fi
    echo "check-kernel-spills: OK (0 kernels parsed; --allow-empty set)"
    exit 0
fi

# Batch-demangle kernel names in one `c++filt` pass when available.
DEMANGLED_NAMES="${WORK_TMP}/demangled.txt"
if [[ "${DEMANGLE}" == "1" ]]; then
    awk -F'\t' '{ print $1 }' "${PARSED_TSV}" | c++filt > "${DEMANGLED_NAMES}"
else
    awk -F'\t' '{ print $1 }' "${PARSED_TSV}" > "${DEMANGLED_NAMES}"
fi

# Combine parsed rows + demangled names, apply allowlist, print table, and compute exit status.
awk -F'\t' \
    -v allow_file="${ALLOW_MERGED}" \
    -v demangled_file="${DEMANGLED_NAMES}" \
    -v summary_only="${SUMMARY_ONLY}" \
    -v max_regs="${MAX_REGS}" '
BEGIN {
    n_allow = 0
    while ((getline pat < allow_file) > 0) {
        if (pat != "") {
            allow[++n_allow] = pat
        }
    }
    close(allow_file)

    total = 0
    spilling_fail = 0
    spilling_allowed = 0
    reg_fail = 0
    max_seen_regs = 0

    printf "%-8s  %5s  %10s  %18s  %17s  %-11s  %s\n", \
        "arch", "regs", "smem_bytes", "spill_stores_bytes", "spill_loads_bytes", "status", "kernel_name"
    printf "%-8s  %5s  %10s  %18s  %17s  %-11s  %s\n", \
        "--------", "-----", "----------", "------------------", "-----------------", "-----------", "-----------"
}
function is_allowlisted(raw_name, dem_name,    i) {
    for (i = 1; i <= n_allow; ++i) {
        if (raw_name ~ allow[i] || dem_name ~ allow[i]) {
            return 1
        }
    }
    return 0
}
{
    raw_name = $1
    arch     = $2
    regs     = $3 + 0
    smem     = $4 + 0
    stores   = $5 + 0
    loads    = $6 + 0

    if ((getline dem_name < demangled_file) <= 0) {
        dem_name = raw_name
    }

    total++
    arches[arch] = 1
    if (regs > max_seen_regs) max_seen_regs = regs

    has_spill = (stores > 0 || loads > 0)
    over_regs = (max_regs > 0 && regs > max_regs)
    allowed = 0
    if (has_spill || over_regs) {
        allowed = is_allowlisted(raw_name, dem_name)
    }

    status = "OK"
    if (has_spill) {
        if (allowed) {
            status = "ALLOWLISTED"
            spilling_allowed++
        } else {
            status = "FAIL(SPILL)"
            spilling_fail++
        }
    } else if (over_regs) {
        if (allowed) {
            status = "ALLOWLISTED"
        } else {
            status = "FAIL(REGS)"
            reg_fail++
        }
    }

    if (summary_only == 0 || status != "OK") {
        printf "%-8s  %5d  %10d  %18d  %17d  %-11s  %s\n", \
            arch, regs, smem, stores, loads, status, dem_name
    }
}
END {
    close(demangled_file)
    arch_list = ""
    for (a in arches) {
        arch_list = (arch_list == "" ? a : arch_list "," a)
    }
    printf "\n"
    if (spilling_fail > 0 || reg_fail > 0) {
        printf "check-kernel-spills: FAIL (%d kernel(s) checked across [%s], max_regs=%d, %d unallowlisted spill(s), %d allowlisted spill(s), %d reg-limit violation(s))\n", \
            total, arch_list, max_seen_regs, spilling_fail, spilling_allowed, reg_fail > "/dev/stderr"
        exit 1
    }
    printf "check-kernel-spills: OK (%d kernel(s) checked across [%s], max_regs=%d, 0 unallowlisted spills, %d allowlisted)\n", \
        total, arch_list, max_seen_regs, spilling_allowed
}
' "${PARSED_TSV}"
