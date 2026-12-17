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
if [ -z "$COZY_EVAL_BIN" ] || [ ! -x "$COZY_EVAL_BIN" ]; then
  expect quality-cozy-eval FAIL "cozy-eval binary not found or not executable on runner PATH (COZY_EVAL_BIN=${COZY_EVAL_BIN:-unset})"
else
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
  else
    expect quality-cozy-eval FAIL "quality suite requires COZY_EVAL_DATASET (e.g. fidika/dpg-bench@1.0.0) or COZY_EVAL_MANIFEST"
  fi
  if [ "$manifest_ok" = 1 ] && [ "${QUALITY_COZY_EVAL:-1}" = 1 ]; then
    cozy_eval_models=${COZY_EVAL_MODELS:-sdxl,flux-3-klein,qwen-image-2-turbo}
    cozy_eval_items=${COZY_EVAL_ITEMS:-}
    cozy_eval_proj=${QUALITY_DIR}/proj
    run_args=(run "${manifest_args[@]}" --tracks "$cozy_eval_tracks" --models "$cozy_eval_models" --machine "$M" --seed "$R" --cozy-bin "$CLI" --project-dir "$cozy_eval_proj" --results-dir "$QUALITY_DIR/results")
    [ -z "$cozy_eval_items" ] || run_args+=(--items "$cozy_eval_items")
    if ! "$COZY_EVAL_BIN" "${run_args[@]}" > "$QUALITY_DIR/cozy-eval-run.log" 2>&1; then
      expect quality-cozy-eval FAIL "cozy-eval run exited non-zero: $(tail -c 300 "$QUALITY_DIR/cozy-eval-run.log" | tr '\n' ' ')"
    fi
  fi
  if [ "$manifest_ok" = 1 ]; then
    if ! find "$QUALITY_DIR/results" -mindepth 3 -maxdepth 3 -type f \( -name '*.png' -o -name '*.mp4' \) | grep -q .; then
      expect quality-cozy-eval FAIL "cozy-eval produced no media results under $QUALITY_DIR/results"
    else
      score_args=(score "${manifest_args[@]}" --tracks "$cozy_eval_tracks" --results-dir "$QUALITY_DIR/results" --out-dir "$QUALITY_DIR" --no-sheets --gpu "$SKU" --seed "$R" --cozy-bin "$CLI")
      if [ -n "${COZY_EVAL_VLM_URL:-}" ]; then
        score_args+=(--vlm-url "$COZY_EVAL_VLM_URL")
        [ -z "${COZY_EVAL_VLM_MODEL:-}" ] || score_args+=(--vlm-model "$COZY_EVAL_VLM_MODEL")
      else
        score_args+=(--vlm-machine "${COZY_EVAL_VLM_MACHINE:-$M}")
        [ -z "${COZY_EVAL_VLM_TARGET:-}" ] || score_args+=(--vlm-target "$COZY_EVAL_VLM_TARGET")
      fi
      [ -z "${COZY_EVAL_VLM_PRESET:-}" ] || score_args+=(--vlm-preset "$COZY_EVAL_VLM_PRESET")
      [ -z "${COZY_EVAL_DINOV2_WEIGHTS:-}" ] || score_args+=(--dinov2-weights "$COZY_EVAL_DINOV2_WEIGHTS")
      [ -z "${COZY_EVAL_CLIP_VISION_MODEL:-}" ] || score_args+=(--clip-vision-model "$COZY_EVAL_CLIP_VISION_MODEL")

      if "$COZY_EVAL_BIN" "${score_args[@]}" > "$QUALITY_DIR/cozy-eval.log" 2>&1; then
        score_verdict=$(jq -r '.gate.verdict // "MISSING"' "$QUALITY_DIR/scores.json" 2>/dev/null || echo "UNREADABLE")
        if [ "$score_verdict" != "PASS" ]; then
          expect quality-cozy-eval FAIL "cozy-eval score verdict=$score_verdict (must be PASS): $(jq -r '(.gate.reasons // []) | join("; ")' "$QUALITY_DIR/scores.json" 2>/dev/null | head -c 300)"
        else
          expect quality-cozy-eval PASS "cozy-eval score verdict=PASS ($QUALITY_DIR/scores.json)"
        fi
        if [ ! -f "$B/cozy-eval-scores.json" ]; then
          expect quality-cozy-eval-compare FAIL "cozy-eval baseline missing: $B/cozy-eval-scores.json"
        else
          if "$COZY_EVAL_BIN" compare --baseline "$B/cozy-eval-scores.json" --candidate "$QUALITY_DIR/scores.json" --out-json "$QUALITY_DIR/compare.json" --fail-on-regression > "$QUALITY_DIR/compare.log" 2>&1; then
            cmp_verdict=$(jq -r '.verdict // "MISSING"' "$QUALITY_DIR/compare.json" 2>/dev/null || echo "UNREADABLE")
            if [ "$cmp_verdict" = "PASS" ]; then
              expect quality-cozy-eval-compare PASS "cozy-eval compare verdict=PASS"
            else
              expect quality-cozy-eval-compare FAIL "cozy-eval compare non-PASS verdict=$cmp_verdict: $(tail -c 300 "$QUALITY_DIR/compare.log" | tr '\n' ' ')"
            fi
          else
            cmp_verdict=$(jq -r '.verdict // "ERROR"' "$QUALITY_DIR/compare.json" 2>/dev/null || echo "ERROR")
            expect quality-cozy-eval-compare FAIL "cozy-eval compare failed (verdict=$cmp_verdict): $(tail -c 300 "$QUALITY_DIR/compare.log" | tr '\n' ' ')"
          fi
        fi
      else
        expect quality-cozy-eval FAIL "cozy-eval score failed: $(tail -c 300 "$QUALITY_DIR/cozy-eval.log" | tr '\n' ' ')"
      fi
    fi
  fi
fi
