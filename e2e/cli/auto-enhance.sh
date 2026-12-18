#!/usr/bin/env bash
# e2e/cli/auto-enhance.sh — Red/green POSIX/bash E2E cell for automatic prompt enhancement
# (cl-1425, cl-1426, cl-1428, ev-024; Owner decision (2026-12-18)).
#
# Usage:
#   COZY=/path/to/cozy bash e2e/cli/auto-enhance.sh [scratch-dir]
#
# Runs against a running Calcifer instance using an isolated temporary scratch project.
# Zero VLM calls, zero model downloads, zero GPU rentals, zero Python.
set -euo pipefail

COZY="${COZY:-cozy}"
SCRATCH_BASE="${1:-${TMPDIR:-/tmp}}"
WORK="$(mktemp -d "${SCRATCH_BASE%/}/auto-enhance.XXXXXXXX")"
PROJECT="$WORK/scratch-project"
PROJECT_ID=""
ADDR=""
TOKEN=""

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

step() {
  printf '==> %s\n' "$*"
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "missing required command: $1"
}

find_calcifer_holder() {
  local p
  if [ -n "${COZY_HOME:-}" ]; then
    for p in \
      "$COZY_HOME/run/calcifer.lock.holder" \
      "$COZY_HOME/calcifer/calcifer.lock.holder"; do
      if [ -f "$p" ]; then
        printf '%s\n' "$p"
        return 0
      fi
    done
    return 1
  fi
  for p in \
    "${XDG_RUNTIME_DIR:+$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder}" \
    "$HOME/.cozy/run/calcifer.lock.holder" \
    "$HOME/.cozy/calcifer/calcifer.lock.holder"; do
    if [ -n "$p" ] && [ -f "$p" ]; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  return 1
}

cleanup() {
  local rc=$?
  if [ -n "$PROJECT_ID" ] && [ -n "$ADDR" ] && [ -n "$TOKEN" ]; then
    curl -sS -o /dev/null -X DELETE \
      -H "Authorization: Bearer $TOKEN" \
      "http://$ADDR/v1/projects/$PROJECT_ID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
  exit "$rc"
}
trap cleanup EXIT

require_cmd "$COZY"
require_cmd curl
require_cmd jq

api_get() {
  local path="$1"
  local out="$WORK/resp.json"
  local code
  code="$(curl -sS -o "$out" -w '%{http_code}' \
    -H "Authorization: Bearer $TOKEN" \
    "http://$ADDR$path")"
  [ "$code" = "200" ] || fail "GET $path returned HTTP $code: $(cat "$out")"
  cat "$out"
}

api_get_status() {
  local path="$1"
  local out="$2"
  curl -sS -o "$out" -w '%{http_code}' \
    -H "Authorization: Bearer $TOKEN" \
    "http://$ADDR$path"
}

api_post_status() {
  local path="$1"
  local body="$2"
  local out="$3"
  curl -sS -o "$out" -w '%{http_code}' \
    -X POST \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "$body" \
    "http://$ADDR$path"
}

api_patch() {
  local path="$1"
  local body="$2"
  local out="$WORK/patch.json"
  local code
  code="$(curl -sS -o "$out" -w '%{http_code}' \
    -X PATCH \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "$body" \
    "http://$ADDR$path")"
  [ "$code" = "200" ] || fail "PATCH $path returned HTTP $code: $(cat "$out")"
  cat "$out"
}

assert_jq() {
  local json="$1"
  local expr="$2"
  local msg="$3"
  printf '%s\n' "$json" | jq -e "$expr" >/dev/null 2>&1 || fail "$msg (payload: $json)"
}

# ---------------------------------------------------------------------------
# (a) CLI help surfaces --rewriter and --no-enhance (alias --raw)
# ---------------------------------------------------------------------------
step "(a) verify cozy run --help and cozy render --help expose --rewriter, --no-enhance, --raw"
RUN_HELP="$("$COZY" run --help 2>&1)"
printf '%s\n' "$RUN_HELP" | grep -q -- '--rewriter' || fail "cozy run --help missing --rewriter"
printf '%s\n' "$RUN_HELP" | grep -q -- '--no-enhance' || fail "cozy run --help missing --no-enhance"
printf '%s\n' "$RUN_HELP" | grep -q -- '--raw' || fail "cozy run --help missing --raw alias"

RENDER_HELP="$("$COZY" render --help 2>&1)"
printf '%s\n' "$RENDER_HELP" | grep -q -- '--rewriter' || fail "cozy render --help missing --rewriter"
printf '%s\n' "$RENDER_HELP" | grep -q -- '--no-enhance' || fail "cozy render --help missing --no-enhance"
printf '%s\n' "$RENDER_HELP" | grep -q -- '--raw' || fail "cozy render --help missing --raw alias"

# ---------------------------------------------------------------------------
# Create isolated scratch project & discover live Calcifer
# ---------------------------------------------------------------------------
step "create isolated scratch project and discover live Calcifer"
NEW_JSON="$("$COZY" --json new "$PROJECT" --unencrypted --no-open)"

HOLDER="$(find_calcifer_holder)" || fail "could not locate running Calcifer lock holder (calcifer.lock.holder)"
ADDR="$(jq -er '.address' "$HOLDER")" || fail "missing address in $HOLDER"
TOKEN="$(jq -er '.token' "$HOLDER")" || fail "missing token in $HOLDER"

PROJECT_ID="$(printf '%s\n' "$NEW_JSON" | jq -r '.id // .project.id // empty')"
if [ -z "$PROJECT_ID" ]; then
  PROJECTS_LIST="$(api_get "/v1/projects")"
  PROJECT_ID="$(printf '%s\n' "$PROJECTS_LIST" | jq -r --arg p "$PROJECT" '.projects[]? | select(.path == $p) | .id' | head -n 1)"
fi
[ -n "$PROJECT_ID" ] || fail "could not determine project ID for $PROJECT (cozy new output: $NEW_JSON)"
PROJECT_ID="$(jq -nr --arg id "$PROJECT_ID" '$id | @uri')"

# Seed all test nodes cleanly via `cozy apply` inside the isolated scratch project.
(
  cd "$PROJECT"
  "$COZY" --json apply -f - >/dev/null <<'JSON'
{
  "mh3_img": {
    "minimax-h3-image/generate": {
      "instructions": "ceramic mug on a wooden cafe table at dawn"
    }
  },
  "ph3_img": {
    "p-h3-image/generate": {
      "instructions": "red bicycle leaning against a stone wall"
    }
  },
  "ideo_img": {
    "ideogram-4-6/image": {
      "instructions": "retro travel poster reading \"ALPINE EXPRESS\""
    }
  },
  "qwen_img": {
    "qwen-image-2/image": {
      "instructions": "minimalist botanical illustration of a fern"
    }
  },
  "mh3_vid": {
    "minimax-h3/generate": {
      "summary": "A steam train crosses a misty stone viaduct at sunrise.",
      "beats": [
        { "duration": 5, "description": "Wide tracking shot following the locomotive." }
      ]
    }
  },
  "sdxl_img": {
    "sdxl/image": {
      "instructions": "cyberpunk ramen stall in pouring rain"
    }
  },
  "edit_timeline": {
    "cozy/edit": {
      "fps": 24,
      "resolution": "720p",
      "timeline": { "tracks": [] }
    }
  },
  "auto_box": {
    "kind": "image",
    "cozy/auto": {
      "instructions": "portrait of an astronomer in an observatory"
    }
  },
  "vlm_box": {
    "qwen4/write": {
      "instructions": "summarize three bullet points about clouds"
    }
  }
}
JSON
)

# ---------------------------------------------------------------------------
# (b) prompt-context reports exact eligibility & auto-selected enhancer mode
# ---------------------------------------------------------------------------
step "(b) verify prompt-context enhancement routing for native, qwen4-fallback, and ineligible tools"

for entry in \
  "mh3_img:instructions:minimax-h3-image/generate" \
  "ph3_img:instructions:p-h3-image/generate" \
  "ideo_img:instructions:ideogram-4-6/image" \
  "qwen_img:instructions:qwen-image-2/image"; do
  box="${entry%%:*}"
  rest="${entry#*:}"
  field="${rest%%:*}"
  label="${rest#*:}"
  ctx="$(api_get "/v1/projects/$PROJECT_ID/assets/$box/prompt-context?field=$field")"
  assert_jq "$ctx" \
    '.enhancement.eligible == true and .enhancement.mode == "native" and .enhancement.auto_rewriter == "native"' \
    "$label ($box) must report eligible=true, mode=native, auto_rewriter=native"
done

for entry in \
  "mh3_vid:summary:minimax-h3/generate" \
  "sdxl_img:instructions:sdxl/image"; do
  box="${entry%%:*}"
  rest="${entry#*:}"
  field="${rest%%:*}"
  label="${rest#*:}"
  ctx="$(api_get "/v1/projects/$PROJECT_ID/assets/$box/prompt-context?field=$field")"
  assert_jq "$ctx" \
    '.enhancement.eligible == true and .enhancement.mode == "qwen4" and .enhancement.auto_rewriter == "qwen4"' \
    "$label ($box) must report eligible=true, mode=qwen4, auto_rewriter=qwen4"
done

# Non-generative / utility tools are ineligible.
# `cozy/edit` has no prompt field (prompt-context refuses prompt_field_invalid and speculative
# rewrite refuses rewriter_ineligible); prompt-bearing ineligible tools (`cozy/auto`, `qwen4/write`)
# report eligible=false and mode="ineligible" directly on prompt-context.
EDIT_CTX_OUT="$WORK/edit_ctx.json"
EDIT_CTX_CODE="$(api_get_status "/v1/projects/$PROJECT_ID/assets/edit_timeline/prompt-context?field=instructions" "$EDIT_CTX_OUT")"
[ "$EDIT_CTX_CODE" = "400" ] || fail "cozy/edit prompt-context should return HTTP 400, got $EDIT_CTX_CODE: $(cat "$EDIT_CTX_OUT")"
assert_jq "$(cat "$EDIT_CTX_OUT")" '(.error.code // .code) == "prompt_field_invalid"' "cozy/edit prompt-context must fail with prompt_field_invalid"

EDIT_RW_OUT="$WORK/edit_rw.json"
EDIT_RW_CODE="$(api_post_status "/v1/projects/$PROJECT_ID/rewrite" '{"asset":"edit_timeline","prompt":"cut clip","speculative":true}' "$EDIT_RW_OUT")"
[ "$EDIT_RW_CODE" = "400" ] || fail "cozy/edit speculative rewrite should return HTTP 400, got $EDIT_RW_CODE: $(cat "$EDIT_RW_OUT")"
assert_jq "$(cat "$EDIT_RW_OUT")" '(.error.code // .code) == "rewriter_ineligible"' "cozy/edit speculative rewrite must refuse with rewriter_ineligible"

for box in auto_box vlm_box; do
  ctx="$(api_get "/v1/projects/$PROJECT_ID/assets/$box/prompt-context?field=instructions")"
  assert_jq "$ctx" \
    '.enhancement.eligible == false and .enhancement.mode == "ineligible"' \
    "$box must report eligible=false, mode=ineligible"
done

# ---------------------------------------------------------------------------
# (c) rewriter: "off" disables enhancement and refuses POST /rewrite with rewriter_disabled
# ---------------------------------------------------------------------------
step "(c) verify rewriter=off switches mode to off and refuses POST /rewrite with rewriter_disabled (0 VLM calls)"
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" '{"fields":{"rewriter":"off"}}' >/dev/null

ctx_off="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_off" \
  '.enhancement.eligible == true and .enhancement.choice == "off" and .enhancement.mode == "off"' \
  "mh3_img with rewriter=off must report choice=off, mode=off"

RW_OFF_OUT="$WORK/rw_off.json"
RW_OFF_CODE="$(api_post_status "/v1/projects/$PROJECT_ID/rewrite" '{"asset":"mh3_img","field":"instructions","prompt":"ceramic mug on a wooden cafe table at dawn"}' "$RW_OFF_OUT")"
[ "$RW_OFF_CODE" = "400" ] || fail "POST /rewrite with rewriter=off should return HTTP 400, got $RW_OFF_CODE: $(cat "$RW_OFF_OUT")"
assert_jq "$(cat "$RW_OFF_OUT")" '(.error.code // .code) == "rewriter_disabled"' "POST /rewrite with rewriter=off must refuse with rewriter_disabled"

# ---------------------------------------------------------------------------
# (d) rewriter: "qwen4" override on native tool; rewriter: "native" on sdxl fails loudly
# ---------------------------------------------------------------------------
step "(d) verify rewriter=qwen4 override on minimax-h3-image and rewriter=native refusal on sdxl"
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" '{"fields":{"rewriter":"qwen4"}}' >/dev/null
ctx_q4="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_q4" \
  '.enhancement.eligible == true and .enhancement.choice == "qwen4" and .enhancement.mode == "qwen4" and .enhancement.auto_rewriter == "native"' \
  "mh3_img with rewriter=qwen4 must report mode=qwen4 while auto_rewriter stays native"

# Requesting rewriter="native" on sdxl/image must fail loudly with rewriter_unsupported (never silent fallback).
SDXL_RW_OUT="$WORK/sdxl_native_rw.json"
SDXL_RW_CODE="$(api_post_status "/v1/projects/$PROJECT_ID/rewrite" '{"asset":"sdxl_img","field":"instructions","prompt":"cyberpunk ramen stall in pouring rain","rewriter":"native"}' "$SDXL_RW_OUT")"
[ "$SDXL_RW_CODE" = "400" ] || fail "POST /rewrite with rewriter=native on sdxl/image should return HTTP 400, got $SDXL_RW_CODE: $(cat "$SDXL_RW_OUT")"
assert_jq "$(cat "$SDXL_RW_OUT")" '(.error.code // .code) == "rewriter_unsupported"' "rewriter=native on sdxl/image must fail loudly with rewriter_unsupported"

# Also verify setting rewriter="native" on the sdxl_img box itself refuses POST /rewrite with rewriter_unsupported.
api_patch "/v1/projects/$PROJECT_ID/assets/sdxl_img" '{"fields":{"rewriter":"native"}}' >/dev/null
SDXL_BOX_RW_OUT="$WORK/sdxl_box_native_rw.json"
SDXL_BOX_RW_CODE="$(api_post_status "/v1/projects/$PROJECT_ID/rewrite" '{"asset":"sdxl_img","field":"instructions","prompt":"cyberpunk ramen stall in pouring rain"}' "$SDXL_BOX_RW_OUT")"
[ "$SDXL_BOX_RW_CODE" = "400" ] || fail "POST /rewrite on sdxl_img with saved rewriter=native should return HTTP 400, got $SDXL_BOX_RW_CODE: $(cat "$SDXL_BOX_RW_OUT")"
assert_jq "$(cat "$SDXL_BOX_RW_OUT")" '(.error.code // .code) == "rewriter_unsupported"' "saved rewriter=native on sdxl/image must fail loudly with rewriter_unsupported"

# ---------------------------------------------------------------------------
# (e) updating prompt or rewriter changes basis, invalidating stale enhanced draft
# ---------------------------------------------------------------------------
step "(e) verify updating prompt or rewriter changes basis and invalidates stale enhanced draft"
# Reset mh3_img back to default (auto/native).
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" '{"fields":{"rewriter":null}}' >/dev/null

ASSET_BEFORE="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img")"
BASIS_1="$(printf '%s\n' "$ASSET_BEFORE" | jq -er '.asset.basis')" || fail "missing .asset.basis on mh3_img: $ASSET_BEFORE"

# Stamp an active enhanced draft matching BASIS_1 and verify it is in force.
ENH_1_BODY="$(jq -nc --arg b "$BASIS_1" '{
  fields: {
    enhanced: {
      "minimax-h3-image/generate": {
        prompt: "Enhanced ceramic mug bathed in warm golden morning light on weathered oak",
        active: true,
        basis: $b,
        rewriter: "native"
      }
    }
  }
}')"
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" "$ENH_1_BODY" >/dev/null

ctx_fresh="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_fresh" \
  '.source == "enhanced" and .effective.prompt == "Enhanced ceramic mug bathed in warm golden morning light on weathered oak"' \
  "fresh enhanced draft matching basis must be active and effective"

# 1. Updating the node's prompt must change basis and invalidate the stale enhanced draft.
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" '{"fields":{"instructions":"cobalt blue teapot on a marble counter at sunset"}}' >/dev/null
ASSET_AFTER_PROMPT="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img")"
BASIS_2="$(printf '%s\n' "$ASSET_AFTER_PROMPT" | jq -er '.asset.basis')" || fail "missing .asset.basis after prompt edit"
[ "$BASIS_2" != "$BASIS_1" ] || fail "updating prompt must change basis (stayed $BASIS_1)"

ctx_stale_prompt="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_stale_prompt" \
  '.source == "original" and .effective.prompt == "cobalt blue teapot on a marble counter at sunset"' \
  "prompt update must invalidate stale saved enhanced draft"

# 2. Re-stamp enhanced draft with BASIS_2, then change rewriter ("auto" -> "qwen4"):
#    basis must change again and invalidate the stale enhanced draft.
ENH_2_BODY="$(jq -nc --arg b "$BASIS_2" '{
  fields: {
    enhanced: {
      "minimax-h3-image/generate": {
        prompt: "Enhanced cobalt blue teapot gleaming on veined white marble at golden hour",
        active: true,
        basis: $b,
        rewriter: "native"
      }
    }
  }
}')"
api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" "$ENH_2_BODY" >/dev/null

ctx_fresh_2="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_fresh_2" \
  '.source == "enhanced" and .effective.prompt == "Enhanced cobalt blue teapot gleaming on veined white marble at golden hour"' \
  "re-stamped enhanced draft matching BASIS_2 must be active"

api_patch "/v1/projects/$PROJECT_ID/assets/mh3_img" '{"fields":{"rewriter":"qwen4"}}' >/dev/null
ASSET_AFTER_REWRITER="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img")"
BASIS_3="$(printf '%s\n' "$ASSET_AFTER_REWRITER" | jq -er '.asset.basis')" || fail "missing .asset.basis after rewriter change"
[ "$BASIS_3" != "$BASIS_2" ] || fail "updating rewriter must change basis (stayed $BASIS_2)"

ctx_stale_rewriter="$(api_get "/v1/projects/$PROJECT_ID/assets/mh3_img/prompt-context?field=instructions")"
assert_jq "$ctx_stale_rewriter" \
  '.source == "original" and .effective.prompt == "cobalt blue teapot on a marble counter at sunset" and .enhancement.mode == "qwen4"' \
  "rewriter change must invalidate stale saved enhanced draft"

printf 'auto-enhance E2E OK (project=%s basis: %s -> %s -> %s)\n' "$PROJECT_ID" "${BASIS_1:0:12}" "${BASIS_2:0:12}" "${BASIS_3:0:12}"
