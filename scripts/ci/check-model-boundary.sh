#!/usr/bin/env bash
# Model-Crate Boundary Ratcheting CI Guard (HANDOFF.md §4, BOUNDARY-FOR-GEMINI.md, GEMINI-NEXT-2.md §3.6).
#
# Owner decision (2026-12-20): "all model-specific expert-knowledge needs to live in the
# model-crate, while all general purpose knowledge lives in the strassen-dev-core (platform).
# So things like outlier-layers that are more sensitive to quantization, or certain
# attention-blocks that are more sensitive (like ones that need full 16-bit precision, as
# opposed to those that are fine even at 4-bit precision attention)."
# Owner decision (2026-12-20): "I thought the plan was only like 400 or 500 lines per model
# crate, and have strassen-dev-api supply all the plumbing that gets re-used"
#
# Pure bash + grep + POSIX/mawk-compatible awk — ZERO Python!
# Scans every crate under crates/models/*/src/**/*.rs (comments stripped) for 11 banned
# platform-plumbing categories and compares per-(crate, category) counts against:
#   1. The checked-in ratcheting baseline (scripts/ci/model-boundary-baseline.tsv), failing
#      on BOTH regressions (live > baseline) AND unlowered drops (live < baseline, forcing
#      `--update-baseline` so every reduction is permanently ratcheted down).
#   2. On PRs (when GITHUB_BASE_REF is set or --base-ref <ref> is supplied), the authoritative
#      baseline on origin/$GITHUB_BASE_REF, refusing any PR where either the live count OR
#      the PR's checked-in baseline exceeds the base ref's baseline.
set -euo pipefail
export LC_ALL=C

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODE="check"
MODELS_DIR="${REPO_ROOT}/crates/models"
BASELINE_FILE="${REPO_ROOT}/scripts/ci/model-boundary-baseline.tsv"
BASE_REF=""
NO_BASE_REF="0"
SELF_TEST_TMP=""
REF_BASELINE_TMP=""
RESOLVED_BASE_FILE=""
RESOLVED_BASE_LABEL=""

cleanup_tmps() {
  if [[ -n "$REF_BASELINE_TMP" && -f "$REF_BASELINE_TMP" ]]; then rm -f -- "$REF_BASELINE_TMP"; fi
  if [[ -n "$SELF_TEST_TMP" && -d "$SELF_TEST_TMP" ]]; then rm -rf -- "$SELF_TEST_TMP"; fi
}
trap cleanup_tmps EXIT

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/ci/check-model-boundary.sh [--check] [--models-dir DIR] [--baseline FILE] [--base-ref REF | --no-base-ref]
  scripts/ci/check-model-boundary.sh --update-baseline [--models-dir DIR] [--baseline FILE]
  scripts/ci/check-model-boundary.sh --self-test
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) MODE="check"; shift ;;
    --update-baseline) MODE="update"; shift ;;
    --self-test) MODE="self-test"; shift ;;
    --models-dir) [[ $# -ge 2 ]] || { echo "ERROR: --models-dir requires a path" >&2; exit 2; }; MODELS_DIR="$2"; shift 2 ;;
    --baseline) [[ $# -ge 2 ]] || { echo "ERROR: --baseline requires a path" >&2; exit 2; }; BASELINE_FILE="$2"; shift 2 ;;
    --base-ref) [[ $# -ge 2 ]] || { echo "ERROR: --base-ref requires a git ref" >&2; exit 2; }; BASE_REF="$2"; NO_BASE_REF="0"; shift 2 ;;
    --no-base-ref) BASE_REF=""; NO_BASE_REF="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

# Prefilter every line with block-comment delimiters (/* or */) or any trigger token for the
# 11 banned categories; mathematically equivalent to full-file scanning at ~10x speed.
PREFILTER_REGEX='(/\*|\*/|vram_budget|chunked|StepGraph|GraphKey|geometry_hash|block_graph_spec|resolve_lane|from_table_for_lane|prepare_int8_input|dry_run_step|is_dry_run|deactivate_vmm_plans|deactivate_plan|resume_plan|run_vae_with_oom_retry|reclaim|trim_|evict_|release_ephemeral_buffers|release_idle_run_leases|release_cudnn_scratch|release_weight_group|feature|std::env)'

resolve_base_baseline() {
  local baseline_file="$1" explicit_base_ref="$2" no_base_ref="$3"
  RESOLVED_BASE_FILE=""
  RESOLVED_BASE_LABEL=""

  if [[ "$no_base_ref" == "1" ]]; then
    return 0
  fi

  local requested_ref="" is_explicit="0"
  if [[ -n "$explicit_base_ref" ]]; then
    requested_ref="$explicit_base_ref"
    is_explicit="1"
  elif [[ -n "${GITHUB_BASE_REF:-}" ]]; then
    requested_ref="$GITHUB_BASE_REF"
    is_explicit="0"
  else
    return 0
  fi

  local base_dir abs_base_dir abs_baseline git_root rel_baseline
  base_dir="$(dirname "$baseline_file")"
  abs_base_dir="$(cd "$base_dir" && pwd -P)"
  abs_baseline="${abs_base_dir}/$(basename "$baseline_file")"

  git_root="$(git -C "$abs_base_dir" rev-parse --show-toplevel 2>/dev/null || true)"
  if [[ -z "$git_root" ]]; then
    if [[ "$is_explicit" == "1" ]]; then
      echo "ERROR: --base-ref '${requested_ref}' requested, but '${baseline_file}' is not inside a git repository" >&2
      return 1
    fi
    return 0
  fi
  git_root="$(cd "$git_root" && pwd -P)"
  if [[ "$abs_baseline" != "${git_root}/"* ]]; then
    if [[ "$is_explicit" == "1" ]]; then
      echo "ERROR: baseline '${abs_baseline}' is not under git root '${git_root}'" >&2
      return 1
    fi
    return 0
  fi
  rel_baseline="${abs_baseline#"${git_root}/"}"

  local commit_ref="" display_ref="" fetch_err=""
  if [[ "$is_explicit" == "1" ]]; then
    if git -C "$git_root" rev-parse --verify --quiet "${requested_ref}^{commit}" >/dev/null 2>&1; then
      commit_ref="$requested_ref"
      display_ref="$requested_ref"
    elif git -C "$git_root" rev-parse --verify --quiet "refs/remotes/origin/${requested_ref}^{commit}" >/dev/null 2>&1; then
      commit_ref="refs/remotes/origin/${requested_ref}"
      display_ref="origin/${requested_ref}"
    else
      if git -C "$git_root" remote get-url origin >/dev/null 2>&1; then
        fetch_err="$(git -C "$git_root" fetch --no-tags --depth=1 origin \
          "+refs/heads/${requested_ref}:refs/remotes/origin/${requested_ref}" 2>&1 || true)"
      fi
      if git -C "$git_root" rev-parse --verify --quiet "refs/remotes/origin/${requested_ref}^{commit}" >/dev/null 2>&1; then
        commit_ref="refs/remotes/origin/${requested_ref}"
        display_ref="origin/${requested_ref}"
      else
        echo "ERROR: --base-ref '${requested_ref}' could not be resolved as a git commit in '${git_root}'${fetch_err:+ ($fetch_err)}" >&2
        return 1
      fi
    fi
  else
    # PR context (GITHUB_BASE_REF): compare against origin/$GITHUB_BASE_REF.
    if ! git -C "$git_root" rev-parse --verify --quiet "refs/remotes/origin/${requested_ref}^{commit}" >/dev/null 2>&1; then
      if git -C "$git_root" remote get-url origin >/dev/null 2>&1; then
        if ! fetch_err="$(git -C "$git_root" fetch --no-tags --depth=1 origin \
            "+refs/heads/${requested_ref}:refs/remotes/origin/${requested_ref}" 2>&1)"; then
          fetch_err="$(git -C "$git_root" fetch --no-tags --depth=1 origin \
            "+refs/heads/${requested_ref}:refs/remotes/origin/${requested_ref}" 2>&1 || true)"
        fi
      fi
    fi
    if git -C "$git_root" rev-parse --verify --quiet "refs/remotes/origin/${requested_ref}^{commit}" >/dev/null 2>&1; then
      commit_ref="refs/remotes/origin/${requested_ref}"
      display_ref="origin/${requested_ref}"
    else
      if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
        echo "ERROR: GITHUB_BASE_REF='${requested_ref}' is set in GitHub Actions, but origin/${requested_ref} could not be resolved or fetched${fetch_err:+ ($fetch_err)}" >&2
        return 1
      fi
      echo "WARNING: GITHUB_BASE_REF='${requested_ref}' is set, but origin/${requested_ref} is unavailable locally; falling back to checked-in baseline." >&2
      return 0
    fi
  fi

  if ! git -C "$git_root" cat-file -e "${commit_ref}:${rel_baseline}" 2>/dev/null; then
    echo "Note: ${display_ref}:${rel_baseline} does not exist (base ref predates baseline file); enforcing checked-in baseline." >&2
    return 0
  fi

  if [[ -n "$REF_BASELINE_TMP" && -f "$REF_BASELINE_TMP" ]]; then
    rm -f -- "$REF_BASELINE_TMP"
  fi
  REF_BASELINE_TMP="$(mktemp)"
  git -C "$git_root" show "${commit_ref}:${rel_baseline}" >"$REF_BASELINE_TMP"
  RESOLVED_BASE_FILE="$REF_BASELINE_TMP"
  RESOLVED_BASE_LABEL="$display_ref"
}

run_guard() {
  local mode="$1" models_dir="$2" baseline_file="$3" explicit_base_ref="${4:-}" no_base_ref="${5:-0}"
  [[ -d "$models_dir" ]] || { echo "ERROR: models directory does not exist: $models_dir" >&2; return 1; }
  if [[ "$mode" == "check" && ! -f "$baseline_file" ]]; then
    echo "ERROR: baseline file missing: $baseline_file (run --update-baseline)" >&2
    return 1
  fi

  local ref_baseline_file="" ref_baseline_label=""
  if [[ "$mode" == "check" ]]; then
    resolve_base_baseline "$baseline_file" "$explicit_base_ref" "$no_base_ref"
    ref_baseline_file="$RESOLVED_BASE_FILE"
    ref_baseline_label="$RESOLVED_BASE_LABEL"
  fi

  local abs_models known_crates="" d f rel
  abs_models="$(cd "$models_dir" && pwd)"
  while IFS= read -r d; do
    [[ -n "$d" ]] || continue
    known_crates+="${known_crates:+$'\n'}$(basename "$d")"
  done < <(find "$abs_models" -mindepth 1 -maxdepth 1 -type d | sort)
  [[ -n "$known_crates" ]] || { echo "ERROR: no model crate directories found under $models_dir" >&2; return 1; }

  local -a rs_files=()
  while IFS= read -r f; do
    [[ -n "$f" ]] || continue
    rel="${f#"${abs_models}/"}"
    [[ "$rel" == "${rel%%/*}/src/"* ]] && rs_files+=("$f")
  done < <(find "$abs_models" -mindepth 3 -type f -name '*.rs' | sort)

  local -a awk_inputs=(-)
  if [[ "$mode" == "check" ]]; then
    if [[ -n "$ref_baseline_file" ]]; then
      awk_inputs=("$ref_baseline_file" "$baseline_file" -)
    else
      awk_inputs=("$baseline_file" -)
    fi
  fi

  local rc=0
  {
    if [[ "${#rs_files[@]}" -gt 0 ]]; then
      local grep_rc=0
      grep -HE "$PREFILTER_REGEX" "${rs_files[@]}" || grep_rc=$?
      if [[ "$grep_rc" -gt 1 ]]; then
        echo "ERROR: grep failed with exit code $grep_rc" >&2
        return "$grep_rc"
      fi
    fi
  } | awk -F'\t' \
    -v mode="$mode" \
    -v models_prefix="${abs_models}/" \
    -v known_crates="$known_crates" \
    -v pr_file="$baseline_file" \
    -v ref_file="$ref_baseline_file" \
    -v ref_label="$ref_baseline_label" \
    '
    function sort_arr(arr, n,    i, j, key) {
      for (i = 2; i <= n; i++) {
        key = arr[i]; j = i - 1
        while (j >= 1 && arr[j] > key) { arr[j + 1] = arr[j]; j-- }
        arr[j + 1] = key
      }
    }

    function strip_comments(line,    i, n, ch, nxt, out, in_str) {
      n = length(line); out = ""; in_str = 0; i = 1
      while (i <= n) {
        ch = substr(line, i, 1)
        nxt = (i < n) ? substr(line, i + 1, 1) : ""
        if (block_depth > 0) {
          if (ch == "/" && nxt == "*") { block_depth++; i += 2; continue }
          if (ch == "*" && nxt == "/") { block_depth--; out = out " "; i += 2; continue }
          i++; continue
        }
        if (in_str) {
          if (ch == "\\") { out = out ch nxt; i += 2; continue }
          if (ch == "\"") in_str = 0
          out = out ch; i++; continue
        }
        if (ch == "'"'"'") {
          if (i + 2 <= n && substr(line, i + 2, 1) == "'"'"'" && nxt != "\\") { out = out substr(line, i, 3); i += 3; continue }
          if (i + 3 <= n && nxt == "\\" && substr(line, i + 3, 1) == "'"'"'") { out = out substr(line, i, 4); i += 4; continue }
        }
        if (ch == "\"") { in_str = 1; out = out ch; i++; continue }
        if (ch == "/" && nxt == "/") break
        if (ch == "/" && nxt == "*") { block_depth++; out = out " "; i += 2; continue }
        out = out ch; i++
      }
      return out
    }

    function count_ident(s, pat,    rest, c, b, a) {
      c = 0; rest = s
      while (match(rest, pat)) {
        b = (RSTART > 1) ? substr(rest, RSTART - 1, 1) : ""
        a = (RSTART + RLENGTH <= length(rest)) ? substr(rest, RSTART + RLENGTH, 1) : ""
        if (b !~ /[A-Za-z0-9_]/ && a !~ /[A-Za-z0-9_]/) c++
        rest = substr(rest, RSTART + RLENGTH)
      }
      return c
    }

    function count_prefix_ident(s, pat,    rest, c, b) {
      c = 0; rest = s
      while (match(rest, pat)) {
        b = (RSTART > 1) ? substr(rest, RSTART - 1, 1) : ""
        if (b !~ /[A-Za-z0-9_]/) c++
        rest = substr(rest, RSTART + RLENGTH)
      }
      return c
    }

    function count_raw(s, pat,    rest, c) {
      c = 0; rest = s
      while (match(rest, pat)) { c++; rest = substr(rest, RSTART + RLENGTH) }
      return c
    }

    BEGIN {
      prefix_len = length(models_prefix)
      n_known = split(known_crates, karr, "\n")
      for (i = 1; i <= n_known; i++) {
        if (karr[i] != "") { act_crate[karr[i]] = 1; all_crates[karr[i]] = 1; n_scanned++ }
      }
      cats[1]  = "vram_budget";         desc["vram_budget"]         = "vram_budget_bytes / with_vram_budget*"
      cats[2]  = "chunked";             desc["chunked"]             = "chunked("
      cats[3]  = "graph_capture";       desc["graph_capture"]       = "StepGraph / GraphKey / geometry_hash / block_graph_spec"
      cats[4]  = "quant_lane";          desc["quant_lane"]          = "resolve_lane / from_table_for_lane / prepare_int8_input"
      cats[5]  = "dry_run";             desc["dry_run"]             = "dry_run_step / is_dry_run"
      cats[6]  = "plan_lifecycle";      desc["plan_lifecycle"]      = "deactivate_plan / deactivate_vmm_plans / resume_plan"
      cats[7]  = "oom_retry";           desc["oom_retry"]           = "run_vae_with_oom_retry"
      cats[8]  = "engine_reclaim_trim"; desc["engine_reclaim_trim"] = ".reclaim*( / .trim_*( / .evict_*("
      cats[9]  = "cfg_backend";         desc["cfg_backend"]         = "#[cfg(feature = \"cuda\" | \"metal\")]"
      cats[10] = "std_env";             desc["std_env"]             = "std::env"
      cats[11] = "engine_release";      desc["engine_release"]      = ".release_ephemeral_buffers*( / .release_idle_run_leases( / .release_cudnn_scratch( / .release_weight_group*("
      n_cats = 11
      for (i = 1; i <= n_cats; i++) expected_cat[cats[i]] = 1
      ref_header_seen = 0; pr_header_seen = 0; parse_err = 0; prev_rel = ""; block_depth = 0
    }

    # Parse authoritative base-ref baseline TSV (origin/$GITHUB_BASE_REF or --base-ref).
    ref_file != "" && FILENAME == ref_file {
      if ($0 ~ /^[ \t]*#/ || $0 ~ /^[ \t]*$/) next
      if (!ref_header_seen) {
        ref_header_seen = 1
        if ($1 != "crate") { printf "ERROR: base-ref (%s) baseline header must start with \"crate\"\n", ref_label > "/dev/stderr"; parse_err = 1; exit 1 }
        ref_nf = NF
        for (i = 2; i <= NF; i++) {
          if (!($i in expected_cat)) {
            printf "ERROR: base-ref (%s) baseline category \"%s\" is missing from check-model-boundary.sh (categories cannot be deleted or renamed)\n", ref_label, $i > "/dev/stderr"
            parse_err = 1; exit 1
          }
          if ($i in seen_ref_hdr) {
            printf "ERROR: duplicate base-ref (%s) baseline category: %s\n", ref_label, $i > "/dev/stderr"
            parse_err = 1; exit 1
          }
          seen_ref_hdr[$i] = 1; in_ref_cat[$i] = 1; ref_col[i] = $i
        }
        next
      }
      if (NF != ref_nf || ($1 in ref_crate)) {
        printf "ERROR: malformed or duplicate base-ref (%s) baseline row: %s\n", ref_label, $1 > "/dev/stderr"
        parse_err = 1; exit 1
      }
      cr = $1; ref_crate[cr] = 1; all_crates[cr] = 1
      for (i = 2; i <= NF; i++) {
        if ($i !~ /^[0-9]+$/) {
          printf "ERROR: non-integer base-ref (%s) baseline count for %s/%s: %s\n", ref_label, cr, ref_col[i], $i > "/dev/stderr"
          parse_err = 1; exit 1
        }
        ref_base[cr, ref_col[i]] = $i + 0
      }
      next
    }

    # Parse checked-in PR / working-tree baseline TSV.
    FILENAME == pr_file {
      if ($0 ~ /^[ \t]*#/ || $0 ~ /^[ \t]*$/) next
      if (!pr_header_seen) {
        pr_header_seen = 1
        if ($1 != "crate") { printf "ERROR: baseline header must start with \"crate\"\n" > "/dev/stderr"; parse_err = 1; exit 1 }
        pr_nf = NF
        for (i = 2; i <= NF; i++) {
          if (!($i in expected_cat) || ($i in seen_pr_hdr)) {
            printf "ERROR: invalid or duplicate baseline category: %s\n", $i > "/dev/stderr"
            parse_err = 1; exit 1
          }
          seen_pr_hdr[$i] = 1; pr_col[i] = $i
        }
        for (i = 1; i <= n_cats; i++) {
          if (!(cats[i] in seen_pr_hdr)) {
            printf "ERROR: baseline header missing category: %s (run --update-baseline)\n", cats[i] > "/dev/stderr"
            parse_err = 1; exit 1
          }
        }
        next
      }
      if (NF != pr_nf || ($1 in pr_crate)) {
        printf "ERROR: malformed or duplicate baseline row: %s\n", $1 > "/dev/stderr"
        parse_err = 1; exit 1
      }
      cr = $1; pr_crate[cr] = 1; all_crates[cr] = 1
      for (i = 2; i <= NF; i++) {
        if ($i !~ /^[0-9]+$/) {
          printf "ERROR: non-integer baseline count for %s/%s: %s\n", cr, pr_col[i], $i > "/dev/stderr"
          parse_err = 1; exit 1
        }
        pr_base[cr, pr_col[i]] = $i + 0
      }
      next
    }

    # Scan grep -HE stream: <abs_models>/<crate>/src/...:<content>
    {
      tail = substr($0, prefix_len + 1)
      colon = index(tail, ":")
      if (colon <= 1) next
      rel = substr(tail, 1, colon - 1)
      line = substr(tail, colon + 1)
      if (rel != prev_rel) {
        prev_rel = rel; block_depth = 0
        slash = index(rel, "/")
        crate = (slash > 0) ? substr(rel, 1, slash - 1) : rel
        act_crate[crate] = 1; all_crates[crate] = 1
      }
      if (block_depth == 0 && index(line, "/*") == 0) {
        if (line ~ /^[ \t]*\/\//) next
        code = (index(line, "//") == 0) ? line : strip_comments(line)
      } else {
        code = strip_comments(line)
      }
      if (code == "") next

      if (index(code, "vram_budget") > 0)
        act[crate, "vram_budget"] += count_ident(code, "(with_optional_vram_budget_bytes|with_vram_budget_bytes|with_vram_budget|cpu_with_vram_budget|vram_budget_bytes)")
      if (index(code, "chunked") > 0)
        act[crate, "chunked"] += count_prefix_ident(code, "chunked[ \t]*\\(")
      if (code ~ /(StepGraph|GraphKey|geometry_hash|block_graph_spec)/)
        act[crate, "graph_capture"] += count_ident(code, "(StepGraph|GraphKey|geometry_hash|block_graph_spec)")
      if (code ~ /(resolve_lane|from_table_for_lane|prepare_int8_input)/)
        act[crate, "quant_lane"] += count_ident(code, "(resolve_lane|from_table_for_lane|prepare_int8_input)")
      if (code ~ /(dry_run_step|is_dry_run)/)
        act[crate, "dry_run"] += count_ident(code, "(dry_run_step|is_dry_run)")
      if (code ~ /(deactivate_vmm_plans|deactivate_plan|resume_plan)/)
        act[crate, "plan_lifecycle"] += count_ident(code, "(deactivate_vmm_plans|deactivate_plan|resume_plan)")
      if (index(code, "run_vae_with_oom_retry") > 0)
        act[crate, "oom_retry"] += count_ident(code, "run_vae_with_oom_retry")
      if (code ~ /(\.|::)(reclaim|trim_|evict_)/)
        act[crate, "engine_reclaim_trim"] += count_raw(code, "(\\.|::)(reclaim_own_vmm_weights_up_to|reclaim_own_vmm_weights_deficit|reclaim_own_vmm_weights|reclaim|trim_device_graph_mempool|trim_graph_slots|trim_for_vae|trim_graphs|evict_idle|evict_vram)[ \t]*\\(")
      if (index(code, "feature") > 0)
        act[crate, "cfg_backend"] += count_raw(code, "feature[ \t]*=[ \t]*\"(cuda|metal)\"")
      if (index(code, "std::env") > 0)
        act[crate, "std_env"] += count_ident(code, "std::env")
      if (code ~ /(\.|::)(release_ephemeral_buffers|release_idle_run_leases|release_cudnn_scratch|release_weight_group)/)
        act[crate, "engine_release"] += count_raw(code, "(\\.|::)(release_ephemeral_buffers_reporting|release_ephemeral_buffers|release_idle_run_leases|release_cudnn_scratch|release_weight_group_if_token|release_weight_group)[ \t]*\\(")
    }

    END {
      if (parse_err) exit 1
      if (mode == "update") {
        n_cr = 0
        for (cr in act_crate) { n_cr++; sorted_cr[n_cr] = cr }
        sort_arr(sorted_cr, n_cr)
        printf "crate"
        for (i = 1; i <= n_cats; i++) printf "\t%s", cats[i]
        printf "\n"
        for (j = 1; j <= n_cr; j++) {
          cr = sorted_cr[j]; printf "%s", cr
          for (i = 1; i <= n_cats; i++) printf "\t%d", act[cr, cats[i]] + 0
          printf "\n"
        }
        exit 0
      }

      if (!pr_header_seen) { printf "ERROR: baseline file has no header row\n" > "/dev/stderr"; exit 1 }
      has_ref = (ref_file != "")
      if (has_ref && !ref_header_seen) { printf "ERROR: base-ref (%s) baseline file has no header row\n", ref_label > "/dev/stderr"; exit 1 }

      n_all = 0
      for (cr in all_crates) { n_all++; sorted_all[n_all] = cr }
      sort_arr(sorted_all, n_all)

      tampers = 0; regressions = 0; unlowered = 0; stale_crates = 0; ratcheted = 0; grand_total = 0
      for (j = 1; j <= n_all; j++) {
        cr = sorted_all[j]
        if ((cr in pr_crate) && !(cr in act_crate)) {
          stale_crates++
          stale_msg[stale_crates] = sprintf("  FAIL (stale crate): %s is listed in baseline but no longer exists under crates/models/", cr)
        }
        for (i = 1; i <= n_cats; i++) {
          cat = cats[i]
          a = act[cr, cat] + 0
          p = pr_base[cr, cat] + 0
          b = ref_base[cr, cat] + 0
          cat_total[cat] += a; grand_total += a
          ref_enforced = (has_ref && (cat in in_ref_cat))

          if (ref_enforced && p > b) {
            tampers++
            note = !(cr in ref_crate) ? ", new crate must start at 0" : ""
            tamper_msg[tampers] = sprintf("  FAIL (baseline raise): %s  %s: PR baseline %d > %s baseline %d (+%d%s) [%s]", cr, cat, p, ref_label, b, p - b, note, desc[cat])
          }

          if (ref_enforced && a > b) {
            regressions++
            note = !(cr in ref_crate) ? ", new crate must start at 0" : ""
            reg_msg[regressions] = sprintf("  FAIL (regression vs %s): %s  %s: live %d > %s baseline %d (+%d%s) [%s]", ref_label, cr, cat, a, ref_label, b, a - b, note, desc[cat])
          } else if (a > p) {
            regressions++
            note = !(cr in pr_crate) ? ", new crate must start at 0" : ""
            reg_msg[regressions] = sprintf("  FAIL (regression): %s  %s: live %d > baseline %d (+%d%s) [%s]", cr, cat, a, p, a - p, note, desc[cat])
          }

          if (a < p) {
            unlowered++
            unlow_msg[unlowered] = sprintf("  FAIL (unlowered drop): %s  %s: live %d < baseline %d (-%d)", cr, cat, a, p, p - a)
          } else if (ref_enforced && a == p && a < b) {
            ratcheted++
            ratch_msg[ratcheted] = sprintf("  %s  %s: %d -> %d (-%d vs %s)", cr, cat, b, a, b - a, ref_label)
          }
        }
      }

      summary = ""
      for (i = 1; i <= n_cats; i++) summary = summary (i > 1 ? " " : "") cats[i] "=" (cat_total[cats[i]] + 0)

      if (tampers > 0 || regressions > 0 || unlowered > 0 || stale_crates > 0) {
        if (tampers > 0) {
          printf "ERROR: PR baseline exceeds authoritative %s baseline (GEMINI-NEXT-2.md §3.6):\n", ref_label > "/dev/stderr"
          for (r = 1; r <= tampers; r++) printf "%s\n", tamper_msg[r] > "/dev/stderr"
          printf "Baselines may only stay equal or decrease; PRs may never raise their own limits.\n" > "/dev/stderr"
        }
        if (regressions > 0) {
          printf "ERROR: Model-crate boundary regression(s) detected (HANDOFF.md §4 / BOUNDARY-FOR-GEMINI.md):\n" > "/dev/stderr"
          for (r = 1; r <= regressions; r++) printf "%s\n", reg_msg[r] > "/dev/stderr"
          printf "Platform plumbing belongs in strassen-dev-core / strassen-dev-api, not crates/models/*.\n" > "/dev/stderr"
        }
        if (unlowered > 0 || stale_crates > 0) {
          printf "ERROR: Unlowered debt drop(s) detected — ratchet baseline down with `bash scripts/ci/check-model-boundary.sh --update-baseline`:\n" > "/dev/stderr"
          for (r = 1; r <= stale_crates; r++) printf "%s\n", stale_msg[r] > "/dev/stderr"
          for (r = 1; r <= unlowered; r++) printf "%s\n", unlow_msg[r] > "/dev/stderr"
        }
        printf "Total remaining debt: %d (%s)\n", grand_total, summary > "/dev/stderr"
        exit 1
      }

      if (has_ref) {
        new_cats = ""
        for (i = 1; i <= n_cats; i++) {
          if (!(cats[i] in in_ref_cat)) new_cats = new_cats (new_cats != "" ? ", " : "") cats[i]
        }
        printf "Model-crate boundary check OK (0 regressions, 0 unlowered drops; %d crates scanned; base-ref: %s)\n", n_scanned + 0, ref_label
        if (new_cats != "") {
          printf "Note: new category column(s) absent in %s (%s); enforced strictly against checked-in baseline.\n", ref_label, new_cats
        }
      } else {
        printf "Model-crate boundary check OK (0 regressions, 0 unlowered drops; %d crates scanned)\n", n_scanned + 0
      }
      printf "Total remaining debt: %d (%s)\n", grand_total, summary
      if (ratcheted > 0) {
        printf "Ratcheted debt reductions vs %s:\n", ref_label
        for (r = 1; r <= ratcheted; r++) printf "%s\n", ratch_msg[r]
      }
    }
    ' "${awk_inputs[@]}" || rc=$?

  if [[ -n "$REF_BASELINE_TMP" && -f "$REF_BASELINE_TMP" ]]; then
    rm -f -- "$REF_BASELINE_TMP"
    REF_BASELINE_TMP=""
  fi
  return "$rc"
}

write_baseline() {
  local models_dir="$1" baseline_file="$2" scanned
  scanned="$(run_guard update "$models_dir" "")"
  cat >"$baseline_file" <<'EOF'
# Model-Crate Boundary Ratcheting Baseline (HANDOFF.md §4 & BOUNDARY-FOR-GEMINI.md)
# Owner decision (2026-12-20): model-specific expert knowledge lives in the model crate;
# general-purpose platform plumbing lives in strassen-dev-core / strassen-dev-api.
#
# Scope: every crate under crates/models/*/src/**/*.rs (comments stripped).
# Ratchet rule: counts may only stay equal or decrease toward 0; new crates start at 0.
# Both regressions AND unlowered drops fail CI; PRs are checked against origin/$GITHUB_BASE_REF.
# Regenerate after lowering debt: bash scripts/ci/check-model-boundary.sh --update-baseline
EOF
  printf '%s\n' "$scanned" >>"$baseline_file"
}

run_self_test() {
  SELF_TEST_TMP="$(mktemp -d)"
  local models="$SELF_TEST_TMP/crates/models" baseline="$SELF_TEST_TMP/baseline.tsv" out rc
  mkdir -p "$models/alpha/src" "$models/beta/src"

  cat >"$models/alpha/src/lib.rs" <<'EOF'
pub fn f() {
    let _ = engine.vram_budget_bytes();
    let _ = ctx.chunked(8, 2, |_, _| {});
    let _ = StepGraph::new(true);
    let _ = resolve_lane();
    let _ = engine.is_dry_run();
    blocks.deactivate_plan();
    run_vae_with_oom_retry();
    let _ = engine.reclaim_own_vmm_weights();
    #[cfg(feature = "cuda")]
    let _ = std::env::var("X");
    engine.release_ephemeral_buffers();
}
EOF
  printf 'pub fn clean_forward() -> usize { 42 }\n' >"$models/beta/src/lib.rs"

  # 1. Generate baseline and verify unchanged counts pass via CLI entrypoint (isolated from caller PR env).
  GITHUB_BASE_REF="" GITHUB_ACTIONS="" "$SCRIPT_PATH" --update-baseline --models-dir "$models" --baseline "$baseline" >/dev/null
  rc=0; out="$(GITHUB_BASE_REF="" GITHUB_ACTIONS="" "$SCRIPT_PATH" --check --models-dir "$models" --baseline "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (unchanged): rc=$rc out=$out" >&2; return 1; }

  # 2. Single-line, multi-line, and nested comments must not trigger false positives.
  cat >>"$models/beta/src/lib.rs" <<'EOF'
// vram_budget_bytes is_dry_run StepGraph std::env #[cfg(feature = "cuda")] .release_ephemeral_buffers()
/* nested /*
   chunked( resolve_lane deactivate_plan run_vae_with_oom_retry .reclaim(
   .release_idle_run_leases() .release_cudnn_scratch() .release_weight_group("x")
   */
   vram_budget_bytes
*/
EOF
  rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (comments): rc=$rc out=$out" >&2; return 1; }

  # 3. Adding 1 occurrence of ANY of the 11 banned categories fails (exit 1) naming exact crate & category.
  local -a cat_names=(
    vram_budget
    chunked
    graph_capture
    quant_lane
    dry_run
    plan_lifecycle
    oom_retry
    engine_reclaim_trim
    cfg_backend
    std_env
    engine_release
  )
  local -a cat_snippets=(
    'let _ = engine.vram_budget_bytes();'
    'ctx.chunked(4, 2, |_, _| {});'
    'let _ = GraphKey::builder(0, 1);'
    'let _ = prepare_int8_input();'
    'if engine.is_dry_run() {}'
    'blocks.resume_plan();'
    'run_vae_with_oom_retry();'
    'let _ = engine.trim_for_vae();'
    '#[cfg(feature = "metal")] fn m() {}'
    'let _ = std::env::temp_dir();'
    'engine.release_ephemeral_buffers();'
  )
  local idx cat
  for idx in "${!cat_names[@]}"; do
    cat="${cat_names[$idx]}"
    printf 'pub fn extra() { %s }\n' "${cat_snippets[$idx]}" >"$models/beta/src/extra.rs"
    rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
    rm -f "$models/beta/src/extra.rs"
    if [[ "$rc" -ne 1 || "$out" != *"beta"* || "$out" != *"$cat"* ]]; then
      echo "SELF-TEST FAIL (category $cat): rc=$rc out=$out" >&2; return 1
    fi
  done

  # 4. All 4 new release_* platform calls (plus variants) are individually caught under engine_release.
  local -a release_snippets=(
    'engine.release_ephemeral_buffers();'
    'let _ = engine.release_ephemeral_buffers_reporting();'
    'let _ = ctx.release_idle_run_leases();'
    'let _ = engine.release_cudnn_scratch();'
    'let _ = engine.release_weight_group("vae");'
    'let _ = engine.release_weight_group_if_token("vae", 7);'
  )
  local snip
  for snip in "${release_snippets[@]}"; do
    printf 'pub fn rel() { %s }\n' "$snip" >"$models/beta/src/rel.rs"
    rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
    rm -f "$models/beta/src/rel.rs"
    if [[ "$rc" -ne 1 || "$out" != *"beta"* || "$out" != *"engine_release"* ]]; then
      echo "SELF-TEST FAIL (release pattern '$snip'): rc=$rc out=$out" >&2; return 1
    fi
  done

  # 5. Brand-new crate passes when clean (0 counts) and fails when >0.
  mkdir -p "$models/gamma/src"
  printf 'pub fn pure() -> i32 { 1 }\n' >"$models/gamma/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (clean new crate): rc=$rc out=$out" >&2; return 1; }
  printf 'pub fn bad() { let _ = engine.with_vram_budget(1, 0); }\n' >"$models/gamma/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"gamma"* && "$out" == *"vram_budget"* ]] || { echo "SELF-TEST FAIL (dirty new crate): rc=$rc out=$out" >&2; return 1; }
  rm -rf "$models/gamma"

  # 6. Leaving an unlowered drop FAILS loudly with --update-baseline instruction; ratcheting it PASSES.
  grep -v 'vram_budget_bytes' "$models/alpha/src/lib.rs" >"$models/alpha/src/lib.rs.tmp"
  mv "$models/alpha/src/lib.rs.tmp" "$models/alpha/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"alpha"* && "$out" == *"vram_budget"* && "$out" == *"--update-baseline"* ]] || {
    echo "SELF-TEST FAIL (unlowered drop must fail): rc=$rc out=$out" >&2; return 1
  }
  write_baseline "$models" "$baseline"
  rc=0; out="$(run_guard check "$models" "$baseline" "" 1 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (post-ratchet): rc=$rc out=$out" >&2; return 1; }

  # 7. Base-ref enforcement via real git repo (both --base-ref and shallow-clone GITHUB_BASE_REF):
  #    - PR raising BOTH live count and checked-in baseline MUST FAIL.
  #    - PR raising ONLY checked-in baseline MUST FAIL.
  #    - PR legitimately lowering count and ratcheting baseline MUST PASS.
  local bare="$SELF_TEST_TMP/origin.git" repo="$SELF_TEST_TMP/repo" shallow="$SELF_TEST_TMP/shallow"
  git init --bare -q "$bare"
  git -c init.defaultBranch=rc/0.30.0 init -q "$repo"
  git -C "$repo" remote add origin "file://$bare"
  mkdir -p "$repo/crates/models/alpha/src" "$repo/scripts/ci"
  cat >"$repo/crates/models/alpha/src/lib.rs" <<'EOF'
pub fn f() {
    let _ = engine.vram_budget_bytes();
    engine.release_ephemeral_buffers();
}
EOF
  write_baseline "$repo/crates/models" "$repo/scripts/ci/model-boundary-baseline.tsv"
  git -C "$repo" add .
  git -C "$repo" -c user.name=Test -c user.email=test@example.com -c commit.gpgsign=false commit -q -m "base"
  git -C "$repo" push -q origin rc/0.30.0
  git -C "$repo" checkout -q -b pr-branch

  # 7a. PR raises live count AND regenerates its own baseline to match: --base-ref catches BOTH!
  printf 'pub fn more() { let _ = engine.release_cudnn_scratch(); }\n' >"$repo/crates/models/alpha/src/more.rs"
  write_baseline "$repo/crates/models" "$repo/scripts/ci/model-boundary-baseline.tsv"
  rc=0; out="$(GITHUB_BASE_REF="" GITHUB_ACTIONS="" "$SCRIPT_PATH" --check \
    --models-dir "$repo/crates/models" \
    --baseline "$repo/scripts/ci/model-boundary-baseline.tsv" \
    --base-ref origin/rc/0.30.0 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"baseline raise"* && "$out" == *"alpha"* && "$out" == *"engine_release"* ]] || {
    echo "SELF-TEST FAIL (base-ref raise count+baseline): rc=$rc out=$out" >&2; return 1
  }

  # 7b. Shallow clone (simulating actions/checkout fetch-depth: 1) + GITHUB_BASE_REF auto-fetches origin/$GITHUB_BASE_REF!
  git -C "$repo" add .
  git -C "$repo" -c user.name=Test -c user.email=test@example.com -c commit.gpgsign=false commit -q -m "sneaky raise"
  git -C "$repo" push -q origin pr-branch
  git clone -q --depth=1 --branch pr-branch "file://$bare" "$shallow"
  rc=0; out="$(GITHUB_BASE_REF="rc/0.30.0" GITHUB_ACTIONS="true" "$SCRIPT_PATH" --check \
    --models-dir "$shallow/crates/models" \
    --baseline "$shallow/scripts/ci/model-boundary-baseline.tsv" 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"baseline raise"* && "$out" == *"origin/rc/0.30.0"* ]] || {
    echo "SELF-TEST FAIL (shallow GITHUB_BASE_REF auto-fetch tamper catch): rc=$rc out=$out" >&2; return 1
  }

  # 7c. PR keeps live code unchanged but manually pads baseline upward: MUST FAIL.
  rm -f "$repo/crates/models/alpha/src/more.rs"
  rc=0; out="$(GITHUB_BASE_REF="rc/0.30.0" GITHUB_ACTIONS="true" "$SCRIPT_PATH" --check \
    --models-dir "$repo/crates/models" \
    --baseline "$repo/scripts/ci/model-boundary-baseline.tsv" 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"baseline raise"* && "$out" == *"unlowered drop"* ]] || {
    echo "SELF-TEST FAIL (manual baseline pad): rc=$rc out=$out" >&2; return 1
  }

  # 7d. PR legitimately removes a call and ratchets its baseline down: MUST PASS against base-ref!
  printf 'pub fn f() { engine.release_ephemeral_buffers(); }\n' >"$repo/crates/models/alpha/src/lib.rs"
  write_baseline "$repo/crates/models" "$repo/scripts/ci/model-boundary-baseline.tsv"
  rc=0; out="$(GITHUB_BASE_REF="rc/0.30.0" GITHUB_ACTIONS="true" "$SCRIPT_PATH" --check \
    --models-dir "$repo/crates/models" \
    --baseline "$repo/scripts/ci/model-boundary-baseline.tsv" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 && "$out" == *"Ratcheted debt reductions vs origin/rc/0.30.0"* && "$out" == *"vram_budget"* ]] || {
    echo "SELF-TEST FAIL (base-ref legitimate ratchet): rc=$rc out=$out" >&2; return 1
  }

  echo "check-model-boundary --self-test OK (all 11 categories + release_* + base-ref + unlowered-drop + shallow-fetch verified)."
}

case "$MODE" in
  check) run_guard check "$MODELS_DIR" "$BASELINE_FILE" "$BASE_REF" "$NO_BASE_REF" ;;
  update) write_baseline "$MODELS_DIR" "$BASELINE_FILE"; echo "Updated model-crate boundary baseline: $BASELINE_FILE" ;;
  self-test) run_self_test ;;
esac
