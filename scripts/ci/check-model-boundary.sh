#!/usr/bin/env bash
# Model-Crate Boundary Ratcheting CI Guard (HANDOFF.md §4 & BOUNDARY-FOR-GEMINI.md).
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
# Scans every crate under crates/models/*/src/**/*.rs (comments stripped) for 10 banned
# platform-plumbing categories and compares per-(crate, category) counts against the
# checked-in ratcheting baseline (scripts/ci/model-boundary-baseline.tsv).
set -euo pipefail
export LC_ALL=C

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODE="check"
MODELS_DIR="${REPO_ROOT}/crates/models"
BASELINE_FILE="${REPO_ROOT}/scripts/ci/model-boundary-baseline.tsv"
SELF_TEST_TMP=""

cleanup_self_test() { [[ -n "$SELF_TEST_TMP" && -d "$SELF_TEST_TMP" ]] && rm -rf -- "$SELF_TEST_TMP"; }

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/ci/check-model-boundary.sh [--check] [--models-dir DIR] [--baseline FILE]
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
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

# Prefilter every line with block-comment delimiters (/* or */) or any trigger token for the
# 10 banned categories; mathematically equivalent to full-file scanning at ~10x speed.
PREFILTER_REGEX='(/\*|\*/|vram_budget|chunked|StepGraph|GraphKey|geometry_hash|block_graph_spec|resolve_lane|from_table_for_lane|prepare_int8_input|dry_run_step|is_dry_run|deactivate_vmm_plans|deactivate_plan|resume_plan|run_vae_with_oom_retry|reclaim|trim_|evict_|feature|std::env)'

run_guard() {
  local mode="$1" models_dir="$2" baseline_file="$3"
  [[ -d "$models_dir" ]] || { echo "ERROR: models directory does not exist: $models_dir" >&2; return 1; }
  if [[ "$mode" == "check" && ! -f "$baseline_file" ]]; then
    echo "ERROR: baseline file missing: $baseline_file (run --update-baseline)" >&2
    return 1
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
  [[ "$mode" == "check" ]] && awk_inputs=("$baseline_file" -)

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
      n_cats = 10
      for (i = 1; i <= n_cats; i++) expected_cat[cats[i]] = 1
      base_header_seen = 0; parse_err = 0; prev_rel = ""; block_depth = 0
    }

    # Parse baseline TSV when reading the baseline file (FILENAME != "-").
    FILENAME != "-" {
      if ($0 ~ /^[ \t]*#/ || $0 ~ /^[ \t]*$/) next
      if (!base_header_seen) {
        base_header_seen = 1
        if ($1 != "crate") { printf "ERROR: baseline header must start with \"crate\"\n" > "/dev/stderr"; parse_err = 1; exit 1 }
        base_nf = NF
        for (i = 2; i <= NF; i++) {
          if (!($i in expected_cat) || ($i in seen_hdr)) {
            printf "ERROR: invalid or duplicate baseline category: %s\n", $i > "/dev/stderr"
            parse_err = 1; exit 1
          }
          seen_hdr[$i] = 1; base_col[i] = $i
        }
        for (i = 1; i <= n_cats; i++) {
          if (!(cats[i] in seen_hdr)) {
            printf "ERROR: baseline header missing category: %s\n", cats[i] > "/dev/stderr"
            parse_err = 1; exit 1
          }
        }
        next
      }
      if (NF != base_nf || ($1 in base_crate)) {
        printf "ERROR: malformed or duplicate baseline row: %s\n", $1 > "/dev/stderr"
        parse_err = 1; exit 1
      }
      cr = $1; base_crate[cr] = 1; all_crates[cr] = 1
      for (i = 2; i <= NF; i++) {
        if ($i !~ /^[0-9]+$/) {
          printf "ERROR: non-integer baseline count for %s/%s: %s\n", cr, base_col[i], $i > "/dev/stderr"
          parse_err = 1; exit 1
        }
        base[cr, base_col[i]] = $i + 0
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

      if (!base_header_seen) { printf "ERROR: baseline file has no header row\n" > "/dev/stderr"; exit 1 }
      n_all = 0
      for (cr in all_crates) { n_all++; sorted_all[n_all] = cr }
      sort_arr(sorted_all, n_all)

      regressions = 0; reductions = 0; grand_total = 0
      for (j = 1; j <= n_all; j++) {
        cr = sorted_all[j]; is_new = !(cr in base_crate)
        for (i = 1; i <= n_cats; i++) {
          cat = cats[i]; a = act[cr, cat] + 0; b = base[cr, cat] + 0
          cat_total[cat] += a; grand_total += a
          if (a > b) {
            regressions++
            note = is_new ? ", new crate must start at 0" : ""
            reg_msg[regressions] = sprintf("  FAIL: %s  %s: %d > baseline %d (+%d%s) [%s]", cr, cat, a, b, a - b, note, desc[cat])
          } else if (a < b) {
            reductions++
            red_msg[reductions] = sprintf("  %s  %s: %d < baseline %d (-%d)", cr, cat, a, b, b - a)
          }
        }
      }

      summary = ""
      for (i = 1; i <= n_cats; i++) summary = summary (i > 1 ? " " : "") cats[i] "=" (cat_total[cats[i]] + 0)

      if (regressions > 0) {
        printf "ERROR: Model-crate boundary regression(s) detected (HANDOFF.md §4 / BOUNDARY-FOR-GEMINI.md):\n" > "/dev/stderr"
        for (r = 1; r <= regressions; r++) printf "%s\n", reg_msg[r] > "/dev/stderr"
        printf "Total remaining debt: %d (%s)\n", grand_total, summary > "/dev/stderr"
        printf "Platform plumbing belongs in strassen-dev-core / strassen-dev-api, not crates/models/*.\n" > "/dev/stderr"
        exit 1
      }

      printf "Model-crate boundary check OK (0 regressions; %d crates scanned)\n", n_scanned + 0
      printf "Total remaining debt: %d (%s)\n", grand_total, summary
      if (reductions > 0) {
        printf "Ratchetable debt reductions (lower baseline with `bash scripts/ci/check-model-boundary.sh --update-baseline`):\n"
        for (r = 1; r <= reductions; r++) printf "%s\n", red_msg[r]
      }
    }
    ' "${awk_inputs[@]}"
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
# Regenerate after lowering debt: bash scripts/ci/check-model-boundary.sh --update-baseline
EOF
  printf '%s\n' "$scanned" >>"$baseline_file"
}

run_self_test() {
  SELF_TEST_TMP="$(mktemp -d)"
  trap cleanup_self_test EXIT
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
}
EOF
  printf 'pub fn clean_forward() -> usize { 42 }\n' >"$models/beta/src/lib.rs"

  # 1. Generate baseline and verify unchanged counts pass via CLI entrypoint.
  "$SCRIPT_PATH" --update-baseline --models-dir "$models" --baseline "$baseline" >/dev/null
  rc=0; out="$("$SCRIPT_PATH" --check --models-dir "$models" --baseline "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (unchanged): rc=$rc out=$out" >&2; return 1; }

  # 2. Single-line, multi-line, and nested comments must not trigger false positives.
  cat >>"$models/beta/src/lib.rs" <<'EOF'
// vram_budget_bytes is_dry_run StepGraph std::env #[cfg(feature = "cuda")]
/* nested /*
   chunked( resolve_lane deactivate_plan run_vae_with_oom_retry .reclaim(
   */
   vram_budget_bytes
*/
EOF
  rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (comments): rc=$rc out=$out" >&2; return 1; }

  # 3. Adding 1 occurrence of ANY banned category fails (exit 1) naming exact crate & category.
  local -a cat_names=(vram_budget chunked graph_capture quant_lane dry_run plan_lifecycle oom_retry engine_reclaim_trim cfg_backend std_env)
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
  )
  local idx cat
  for idx in "${!cat_names[@]}"; do
    cat="${cat_names[$idx]}"
    printf 'pub fn extra() { %s }\n' "${cat_snippets[$idx]}" >"$models/beta/src/extra.rs"
    rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
    rm -f "$models/beta/src/extra.rs"
    if [[ "$rc" -ne 1 || "$out" != *"beta"* || "$out" != *"$cat"* ]]; then
      echo "SELF-TEST FAIL (category $cat): rc=$rc out=$out" >&2; return 1
    fi
  done

  # 4. Brand-new crate passes when clean (0 counts) and fails when >0.
  mkdir -p "$models/gamma/src"
  printf 'pub fn pure() -> i32 { 1 }\n' >"$models/gamma/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "SELF-TEST FAIL (clean new crate): rc=$rc out=$out" >&2; return 1; }
  printf 'pub fn bad() { let _ = engine.with_vram_budget(1, 0); }\n' >"$models/gamma/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 1 && "$out" == *"gamma"* && "$out" == *"vram_budget"* ]] || { echo "SELF-TEST FAIL (dirty new crate): rc=$rc out=$out" >&2; return 1; }
  rm -rf "$models/gamma"

  # 5. Reducing a count passes and reports the reduction; --update-baseline ratchets it cleanly.
  grep -v 'vram_budget_bytes' "$models/alpha/src/lib.rs" >"$models/alpha/src/lib.rs.tmp"
  mv "$models/alpha/src/lib.rs.tmp" "$models/alpha/src/lib.rs"
  rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 && "$out" == *"alpha"* && "$out" == *"vram_budget"* && "$out" == *"--update-baseline"* ]] || { echo "SELF-TEST FAIL (reduction): rc=$rc out=$out" >&2; return 1; }
  write_baseline "$models" "$baseline"
  rc=0; out="$(run_guard check "$models" "$baseline" 2>&1)" || rc=$?
  [[ "$rc" -eq 0 && "$out" != *"Ratchetable debt reductions"* ]] || { echo "SELF-TEST FAIL (post-ratchet): rc=$rc out=$out" >&2; return 1; }

  echo "check-model-boundary --self-test OK (all 10 categories + unchanged/comments/new-crate/reduction/ratchet verified)."
}

case "$MODE" in
  check) run_guard check "$MODELS_DIR" "$BASELINE_FILE" ;;
  update) write_baseline "$MODELS_DIR" "$BASELINE_FILE"; echo "Updated model-crate boundary baseline: $BASELINE_FILE" ;;
  self-test) run_self_test ;;
esac
