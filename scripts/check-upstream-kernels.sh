#!/usr/bin/env bash
# RC Release Pre-Flight: Audit every pinned upstream CUDA kernel & dependency against upstream HEAD/tags.
# Owner decision (2026-12-17): Part of the RC release process is checking all upstream kernels we use
# and ensuring we are on the latest audited versions (zero Python; pure POSIX/bash + gh/git/jq).
#
# Usage:
#   scripts/check-upstream-kernels.sh [--strict]
# Exit codes:
#   0  All tracked upstream pins are current (or non-strict report mode).
#   1  One or more upstream pins are behind upstream HEAD/latest tag (when --strict is passed).
set -euo pipefail

strict=0
for arg in "$@"; do
    case "$arg" in
        --strict) strict=1 ;;
        -h|--help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

repo_root=$(cd "$(dirname "$0")/.." && pwd)
workspace_root="$repo_root"
while [ "$workspace_root" != "/" ] && [ ! -f "$workspace_root/cozy-runtime/kernels/CMakeLists.txt" ]; do
    workspace_root=$(dirname "$workspace_root")
done

behind_count=0

check_github_pin() {
    local name=$1 repo=$2 pin=$3 branch=${4:-main}
    local latest_sha latest_tag status ahead_by pin_sha

    if [ -z "$pin" ] || [ "$pin" = "missing" ] || [ "$pin" = "unpinned" ]; then
        printf '| %-26s | %-24s | %-12s | %-22s | **%s** |\n' \
            "$name" "$repo" "${pin:-missing}" "—" "MISSING / UNPINNED"
        behind_count=$((behind_count + 1))
        return
    fi

    latest_sha=$(git ls-remote "https://github.com/${repo}.git" "refs/heads/${branch}" 2>/dev/null | awk '{print $1}' | head -n 1)
    if [ -z "$latest_sha" ]; then
        latest_sha=$(git ls-remote "https://github.com/${repo}.git" HEAD 2>/dev/null | awk '{print $1}' | head -n 1)
    fi

    latest_tag=$(gh api "repos/${repo}/tags?per_page=1" --jq '.[0].name // ""' 2>/dev/null || true)

    if [ -z "$latest_sha" ]; then
        printf '| %-26s | %-24s | %-12s | %-22s | %s |\n' \
            "$name" "$repo" "${pin:0:10}" "unreachable" "CHECK FAILED"
        behind_count=$((behind_count + 1))
        return
    fi

    # If the pin is a tag (not a hex commit SHA), resolve it to a commit SHA first.
    pin_sha="$pin"
    if ! printf '%s' "$pin" | grep -Eq '^[0-9a-f]{7,40}$'; then
        pin_sha=$(git ls-remote "https://github.com/${repo}.git" "refs/tags/${pin}^{}" "refs/tags/${pin}" 2>/dev/null | awk '{print $1}' | tail -n 1)
        if [ -z "$pin_sha" ]; then
            pin_sha="$pin"
        fi
    fi

    if [ "${latest_sha:0:${#pin_sha}}" = "$pin_sha" ] || [ "${pin_sha:0:10}" = "${latest_sha:0:10}" ] || { [ -n "$latest_tag" ] && [ "$pin" = "$latest_tag" ]; }; then
        status="CURRENT"
    else
        ahead_by=$(gh api "repos/${repo}/compare/${pin_sha}...${latest_sha}" --jq '.ahead_by // "?"' 2>/dev/null || echo "?")
        status="BEHIND (${ahead_by} commits)"
        behind_count=$((behind_count + 1))
    fi

    local latest_col="${latest_sha:0:10}"
    if [ -n "$latest_tag" ]; then
        latest_col="${latest_sha:0:10} (${latest_tag})"
    fi
    printf '| %-26s | %-24s | %-12s | %-22s | %s |\n' \
        "$name" "$repo" "${pin:0:12}" "$latest_col" "$status"
}

# Parse every `[pins.<name>]` table directly from `crates/strassen-kernels/UPSTREAM-PINS.toml`.
# Emits tab-separated: name<TAB>owner/repo<TAB>pin_ref (preferring `commit`, falling back to `tag`).
parse_upstream_pins_toml() {
    local file=$1
    [ -f "$file" ] || return 0
    awk '
        function flush() {
            if (name != "") {
                repo_slug = repo
                sub(/^https:\/\/github\.com\//, "", repo_slug)
                sub(/\.git$/, "", repo_slug)
                sub(/\/$/, "", repo_slug)
                pin = (commit != "" ? commit : (tag != "" ? tag : "unpinned"))
                printf "%s\t%s\t%s\n", name, repo_slug, pin
            }
        }
        /^\[pins\.[^]]+\]/ {
            flush()
            name = $0
            sub(/^\[pins\./, "", name)
            sub(/\].*$/, "", name)
            repo = ""; tag = ""; commit = ""
            next
        }
        /^\[/ {
            flush()
            name = ""
            next
        }
        name != "" && /^[[:space:]]*repo[[:space:]]*=/ {
            val = $0; sub(/^[^=]*=[[:space:]]*"/, "", val); sub(/".*$/, "", val); repo = val
        }
        name != "" && /^[[:space:]]*tag[[:space:]]*=/ {
            val = $0; sub(/^[^=]*=[[:space:]]*"/, "", val); sub(/".*$/, "", val); tag = val
        }
        name != "" && /^[[:space:]]*commit[[:space:]]*=/ {
            val = $0; sub(/^[^=]*=[[:space:]]*"/, "", val); sub(/".*$/, "", val); commit = val
        }
        END { flush() }
    ' "$file"
}

upstream_pins_file="$repo_root/crates/strassen-kernels/UPSTREAM-PINS.toml"
llama_pin_file="$repo_root/crates/llm/llama.pin"
runtime_cmake="$workspace_root/cozy-runtime/kernels/CMakeLists.txt"
llama_pin=$(grep -Eo '[0-9a-f]{10,40}' "$llama_pin_file" 2>/dev/null | head -n 1 || echo "missing")

echo "# Upstream Kernel & Toolchain Pin Audit ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
echo ""
printf '| %-26s | %-24s | %-12s | %-22s | %s |\n' "Component" "Upstream Repo" "Pinned" "Latest Upstream" "Status"
printf '|%s|%s|%s|%s|%s|\n' "----------------------------" "--------------------------" "--------------" "------------------------" "--------------------"

# 1. Audit every `[pins.*]` declared in `crates/strassen-kernels/UPSTREAM-PINS.toml`.
while IFS=$'\t' read -r pin_name pin_repo pin_ref; do
    [ -n "$pin_name" ] || continue
    check_github_pin "${pin_name} (UPSTREAM-PINS)" "$pin_repo" "$pin_ref" "main"
done < <(parse_upstream_pins_toml "$upstream_pins_file")

# 2. Audit sibling cozy-runtime pins if present in the workspace.
if [ -f "$runtime_cmake" ]; then
    kitchen_rt_pin=$(awk '/pinned\(KITCHEN_DIR/{print $3; exit}' "$runtime_cmake" 2>/dev/null || echo "missing")
    fa_rt_pin=$(awk '/pinned\(FLASH_ATTENTION_DIR/{print $3; exit}' "$runtime_cmake" 2>/dev/null || echo "missing")
    sage_rt_pin=$(awk '/pinned\(SAGEATTENTION_DIR/{print $3; exit}' "$runtime_cmake" 2>/dev/null || echo "missing")
    check_github_pin "comfy-kitchen (runtime)"  "Comfy-Org/comfy-kitchen"   "$kitchen_rt_pin" "main"
    check_github_pin "FlashAttention (runtime)" "Dao-AILab/flash-attention" "$fa_rt_pin"      "main"
    check_github_pin "SageAttention (runtime)"  "thu-ml/SageAttention"      "$sage_rt_pin"    "main"
fi

check_github_pin "llama.cpp (cozy-llama)" "ggml-org/llama.cpp" "$llama_pin" "master"

echo ""
echo "Summary: ${behind_count} upstream pin(s) behind or missing."
if [ "$strict" -eq 1 ] && [ "$behind_count" -gt 0 ]; then
    exit 1
fi
