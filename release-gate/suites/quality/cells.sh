# Suite `quality`: objective image/edit quality & cozy-eval parity regression gate.
# Exercises representative first-party built-in workflows on deterministic seeds, checks signal integrity (no
# blank/flat/corrupt decodes or 2-px dot grid) via quality.py + suites/quality/check.py, and invokes native
# `cozy-eval score` / `cozy-eval compare` whenever a valid cozy-eval results layout is produced.
QUALITY_DIR=$OUT/cozy-eval
mkdir -p "$QUALITY_DIR/results"

cell quality-sdxl "$(pkg sdxl generate)" prompt="$SCENE, natural daylight, sharp detail, photo" megapixels:=1 steps:=20 guidance:=7 seed:=$((R + 801))
cell quality-klein "$(pkg flux.3-klein generate_turbo)" prompt="$CHAR, outdoor portrait, natural lighting" prompt_upsampling:=true seed:=$((R + 802))
cell quality-qwen2 "$(pkg qwen-image-2 generate_turbo)" prompt="This is a sharp studio product photo of $OBJECT on stone, studio lighting" megapixels:=1 seed:=$((R + 803))

for qc in quality-sdxl quality-klein quality-qwen2; do
  [ -f "$qc.number" ] || continue
  qs=$(run_get "$OUT" "$qc" .status)
  [ "$qs" = completed ] || expect "$qc" FAIL "run $(cat "$qc.number") $qs: $(run_get "$OUT" "$qc" '(.reason.code // "") + " " + (.reason.message // "")' | head -c 240)"
  qf=$(output "$qc" 'png|webp|jpg')
  if [ "$qs" = completed ] && { [ -z "$qf" ] || [ ! -f "$qf" ]; }; then
    expect "$qc-output" FAIL "completed run $(cat "$qc.number") produced no image output"
  fi
done

COZY_EVAL_BIN=${COZY_EVAL_BIN:-$(command -v cozy-eval 2>/dev/null || true)}
if [ -n "$COZY_EVAL_BIN" ] && [ -x "$COZY_EVAL_BIN" ]; then
  cozy_eval_dataset=${COZY_EVAL_DATASET:-}
  cozy_eval_manifest=${COZY_EVAL_MANIFEST:-}
  cozy_eval_tracks=${COZY_EVAL_TRACKS:-t2i}
  manifest_ok=0
  manifest_args=()
  if [ -n "$cozy_eval_dataset" ]; then
    manifest_args=(--dataset "$cozy_eval_dataset")
    manifest_ok=1
    if [ -n "$cozy_eval_manifest" ]; then
      if [ -f "$cozy_eval_manifest" ]; then
        manifest_args+=(--manifest "$cozy_eval_manifest")
      else
        manifest_ok=0
        expect quality-cozy-eval FAIL "COZY_EVAL_MANIFEST not found: $cozy_eval_manifest"
      fi
    fi
  elif [ -n "$cozy_eval_manifest" ]; then
    if [ -f "$cozy_eval_manifest" ]; then
      manifest_args=(--manifest "$cozy_eval_manifest")
      manifest_ok=1
    else
      expect quality-cozy-eval FAIL "COZY_EVAL_MANIFEST not found: $cozy_eval_manifest"
    fi
  elif [ "${QUALITY_COZY_EVAL:-0}" = 1 ]; then
    expect quality-cozy-eval FAIL "QUALITY_COZY_EVAL=1 requires COZY_EVAL_DATASET (e.g. fidika/dpg-bench@1.0.0) or COZY_EVAL_MANIFEST"
  fi
  if [ "$manifest_ok" = 1 ] && [ "${QUALITY_COZY_EVAL:-0}" = 1 ]; then
    cozy_eval_models=${COZY_EVAL_MODELS:-sdxl,flux-3-klein,qwen-image-2-turbo}
    cozy_eval_items=${COZY_EVAL_ITEMS:-}
    cozy_eval_proj=${QUALITY_DIR}/proj
    run_args=(run "${manifest_args[@]}" --tracks "$cozy_eval_tracks" --models "$cozy_eval_models" --machine "$M" --seed "$R" --cozy-bin "$CLI" --project-dir "$cozy_eval_proj" --results-dir "$QUALITY_DIR/results")
    [ -z "$cozy_eval_items" ] || run_args+=(--items "$cozy_eval_items")
    if ! "$COZY_EVAL_BIN" "${run_args[@]}" > "$QUALITY_DIR/cozy-eval-run.log" 2>&1; then
      expect quality-cozy-eval FAIL "cozy-eval run exited non-zero: $(tail -c 300 "$QUALITY_DIR/cozy-eval-run.log" | tr '\n' ' ')"
    fi
  fi
  if [ "$manifest_ok" = 1 ] && find "$QUALITY_DIR/results" -mindepth 3 -maxdepth 3 -type f \( -name '*.png' -o -name '*.mp4' \) | grep -q .; then
    score_args=(score "${manifest_args[@]}" --tracks "$cozy_eval_tracks" --results-dir "$QUALITY_DIR/results" --out-dir "$QUALITY_DIR" --no-sheets --gpu "$SKU" --seed "$R")
    if "$COZY_EVAL_BIN" "${score_args[@]}" > "$QUALITY_DIR/cozy-eval.log" 2>&1; then
      expect quality-cozy-eval PASS "cozy-eval score wrote $QUALITY_DIR/scores.json"
      if [ -f "$B/cozy-eval-scores.json" ]; then
        if "$COZY_EVAL_BIN" compare --baseline "$B/cozy-eval-scores.json" --candidate "$QUALITY_DIR/scores.json" --fail-on-regression > "$QUALITY_DIR/compare.log" 2>&1; then
          expect quality-cozy-eval-compare PASS "cozy-eval compare matched baseline"
        else
          expect quality-cozy-eval-compare FAIL "cozy-eval compare detected regression: $(tail -c 300 "$QUALITY_DIR/compare.log" | tr '\n' ' ')"
        fi
      fi
    else
      expect quality-cozy-eval FAIL "cozy-eval score failed: $(tail -c 300 "$QUALITY_DIR/cozy-eval.log" | tr '\n' ' ')"
    fi
  else
    log "quality: no cozy-eval results layout produced; relying on quality.py + suite quality check"
  fi
else
  log "quality: cozy-eval binary not present on runner PATH; relying on quality.py + suite quality check"
fi
