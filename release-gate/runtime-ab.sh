# runtime-ab.sh, a --cells hook (`-f cells=release-gate/runtime-ab.sh`): the varena/executor change matrix
# (no row > 5% worse) comparing a candidate `cozy` binary/version (`$AB_CAND`, defaulting to `$COZY_CAND` / `$CLI`)
# against a base `cozy` binary/version (`$AB_BASE`, with optional `$AB_BASE_SHA`) on one pod, cold then warm,
# uncapped and at 8 and 6 GiB, A B B A. Uses `cozy machine update --engine` (cl-1359: runtime ships embedded
# inside `cozy`) and checks `.status.engine_sha256` so gates measure the exact `cozy` binary users run.
AB_BASE_SPEC=${AB_BASE:-}
AB_BASE_SHA=${AB_BASE_SHA:-}
AB_CAND_SPEC=${AB_CAND:-${COZY_CAND:-${CLI:-}}}
AB_CAND_SHA=${AB_CAND_SHA:-${WANT_COZY_SHA:-}}
if [ -z "$AB_CAND_SPEC" ] || [ -z "$AB_BASE_SPEC" ]; then
  expect runtime-ab FAIL "needs candidate cozy binary/version (\$AB_CAND or \$COZY_CAND) and AB_BASE=<base cozy binary|version> (plus AB_BASE_SHA=<sha256> when matching a release version)"
  return 0
fi
if [ -f "$AB_CAND_SPEC" ] && [ -z "$AB_CAND_SHA" ]; then
  AB_CAND_SHA=$(sha256sum "$AB_CAND_SPEC" | cut -d' ' -f1)
fi
if [ -f "$AB_BASE_SPEC" ] && [ -z "$AB_BASE_SHA" ]; then
  AB_BASE_SHA=$(sha256sum "$AB_BASE_SPEC" | cut -d' ' -f1)
fi
if [ -n "$AB_BASE_SHA" ] && [ -n "$AB_CAND_SHA" ] && [ "$AB_BASE_SHA" = "$AB_CAND_SHA" ]; then
  expect runtime-ab FAIL "base and candidate cozy digests are identical ($AB_CAND_SHA)"
  return 0
fi
ONLY=
AB_PASS=0
# ab_on <cozy spec> <expected engine sha256 or empty> <GiB|off>: restart onto `cozy` (embedded runtime) under that VRAM cap.
ab_on() {
  local want=0 show backend sha lim i line before_ms
  [ -n "$(pod_derived "$CLI" "$M" reset)" ] || { log "runtime-ab: no derived-state reset on $M (an --ssh rental)"; return 1; }
  [ "$3" = off ] || want=$(($3 << 30))
  if [ -e "$1" ] && declare -F ensure_local_dev >/dev/null 2>&1; then ensure_local_dev; fi
  before_ms=$("$CLI" --json machine show "$M" 2> /dev/null | jq -r '.status.started_at_ms // 0')
  "$CLI" --json machine update "$M" --engine "$1" --gpu-memory-limit "$([ "$3" = off ] && echo off || echo "${3}GiB")" -y \
    > ab-update.json 2> ab-update.log || { log "runtime-ab: update to $1 at $3: $(tail -c 300 ab-update.log | tr '\n' ' ')"; return 1; }
  for i in $(seq 36); do
    show=$("$CLI" --json machine show "$M" 2> /dev/null)
    backend=$(jq -r '.status.executor_backend // ""' <<< "$show")
    sha=$(jq -r '.status.engine_sha256 // .status.executor_sha256 // ""' <<< "$show")
    started=$(jq -r '.status.started_at_ms // 0' <<< "$show")
    lim=$(jq -r '[.status.gpus[]? | .memory_limit_bytes // 0 | tostring] | unique | join(",")' <<< "$show")
    if [ "$backend" = strassen ] && [ "$lim" = "$want" ] && [ "$started" -gt "${before_ms:-0}" ] 2>/dev/null && { [ -z "$2" ] || [ "$sha" = "$2" ]; }; then
      line=$(pod_derived "$CLI" "$M" settle); printf '%s\t%s\n' "$*" "$line" >> ab-derived.tsv
      pod_derived_zero "$line" && return 0
      log "runtime-ab: $* starts with derived state it did not make: ${line:-no census}"; return 1
    fi
    sleep 5
  done
  log "runtime-ab: machine show says backend=${backend:-?} engine_sha256=${sha:-?} cap=${lim:-?} (expected strassen sha=${2:-any} cap=$want)"
  return 1
}
ab_model() {
  local m=$1 n=$2 sfx=$3 i v s
  local -a when=("at dusk" "in light rain" "under clear skies")
  for i in 0 1 2; do
    [ "$i" != 2 ] || [ "$m" = sdxl ] || continue
    [ "$i" != 2 ] || sleep 30
    v=${when[$i]}
    case $m in
      sdxl) s=$((R + 700 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg sdxl generate)" prompt="A brass astrolabe on a sailor's chart table $v, warm lamplight" \
          megapixels:=1 steps:=20 guidance:=7 seed:=$s ;;
      klein) s=$((R + 710 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg flux.3-klein generate_turbo)" prompt="A ceramic teapot on a windowsill $v, studio photo" \
          prompt_upsampling:=true seed:=$s ;;
      qwen4mp) s=$((R + 720 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg qwen-image-2 generate)" prompt="A vintage tram crossing a cobbled square $v, fine architectural detail" \
          megapixels:=4 prompt_upsampling:=true seed:=$s ;;
      h3) s=$((R + 730 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg minimax-h3 generate)" \
          "beats:=[{\"description\":\"[Shot 1]\\nA paper boat drifts down a rain-filled gutter past glowing shop windows $v. The camera follows at street level as drops ripple the water.\",\"duration\":15}]" \
          soundscape="Rain on pavement, distant traffic." turbo:=true seed:=$s ;;
      ideogram) s=$((R + 740 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg ideogram-4-6 generate)" prompt="A bakery storefront $v with a painted sign that reads FRESH BREAD, photograph" \
          megapixels:=1 aspect_ratio=1:1 seed:=$s ;;
      ph3) s=$((R + 750 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg p-h3-image generate)" references:="[{\"name\":\"photo\",\"image\":\"$REF\"}]" \
          instructions="<photo> $v, the sky turned deep orange, everything else kept" seed:=$s ;;
    esac
  done
}
ab_arm() {
  if ab_on "$1" "$2" "$3"; then ab_model "$4" "$5" "$6"; else expect "$5$6" FAIL "$1 did not go on at $3"; fi
}
log "runtime-ab: cozy base $AB_BASE_SPEC (${AB_BASE_SHA:0:12}) against candidate $AB_CAND_SPEC (${AB_CAND_SHA:0:12})"
for lvl in off 8 6; do
  for m in h3 qwen4mp sdxl klein ideogram ph3; do
    [ "$m" != ideogram ] && [ "$m" != ph3 ] || [ "$lvl" = off ] || continue
    [ "$m" != h3 ] || [ "$lvl" != 6 ] || continue
    [[ " ${AB_DONE:-} " != *" $m-$lvl "* ]] || continue
    AB_PASS=0 b=''; ab_arm "$AB_BASE_SPEC" "$AB_BASE_SHA" "$lvl" "$m" "ab-$m-$lvl$b" -released; ab_arm "$AB_CAND_SPEC" "$AB_CAND_SHA" "$lvl" "$m" "ab-$m-$lvl$b" ''
    AB_PASS=1 b=-b; ab_arm "$AB_CAND_SPEC" "$AB_CAND_SHA" "$lvl" "$m" "ab-$m-$lvl$b" ''; ab_arm "$AB_BASE_SPEC" "$AB_BASE_SHA" "$lvl" "$m" "ab-$m-$lvl$b" -released
  done
done
AB_PASS=0
