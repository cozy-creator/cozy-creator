# varena-ab.sh, a --cells hook: A B B A varena matrix for paired Rust cozy (`--engine`) and Strassen (`--strassen`)
# builds on one pod. Refuses retired `AB_BASE_TENSORFS`/`AB_TENSORFS` Python wheels cleanly.
# By hand on a pod:
#   AB_BASE_ENGINE=<cozy> AB_BASE_STRASSEN=<strassen tar.gz|dir|tag> AB_ENGINE=<cozy> AB_STRASSEN=<strassen tar.gz|dir|tag> \
#     gate.sh <SKU> --on <pod> --suite inputs --only varena-ab --establish --cells release-gate/varena-ab.sh
if [ -n "${AB_BASE_TENSORFS:-}${AB_TENSORFS:-}" ]; then
  expect varena-ab FAIL "AB_BASE_TENSORFS / AB_TENSORFS are retired; set AB_BASE_STRASSEN and AB_STRASSEN instead"
  return 0
fi
ONLY=
AB_PASS=0
ab_digest() { [ -f "$1" ] && sha256sum "$1" | cut -d' ' -f1 || echo ""; }
ab_version() { "$1" --version 2>/dev/null | awk '{print $2}'; }
for f in "${AB_BASE_ENGINE:-}" "${AB_ENGINE:-}"; do
  [ -f "$f" ] || { expect varena-ab FAIL "needs AB_BASE_ENGINE and AB_ENGINE binaries (${f:-unset})"; return 0; }
done
for s in "${AB_BASE_STRASSEN:-}" "${AB_STRASSEN:-}"; do
  [ -n "$s" ] || { expect varena-ab FAIL "needs AB_BASE_STRASSEN and AB_STRASSEN (tag, .tar.gz, or dir)"; return 0; }
done
chmod +x "$AB_BASE_ENGINE" "$AB_ENGINE"
AB_PACK=$OUT/varena-ab
mkdir -p "$AB_PACK"
ab_prepare_strassen() {
  local label=$1 spec=$2
  if [ -d "$spec" ]; then
    local tar=$AB_PACK/strassen-$label.tar.gz
    "$HERE/wheels.sh" --pack-strassen "$spec" "$tar" >/dev/null || return 1
    echo "$tar"
  else
    echo "$spec"
  fi
}
AB_BASE_ENG=$AB_BASE_ENGINE
AB_CAND_ENG=$AB_ENGINE
AB_BASE_SS=$(ab_prepare_strassen base "$AB_BASE_STRASSEN") || { expect varena-ab FAIL "cannot pack AB_BASE_STRASSEN directory $AB_BASE_STRASSEN"; return 0; }
AB_CAND_SS=$(ab_prepare_strassen cand "$AB_STRASSEN") || { expect varena-ab FAIL "cannot pack AB_STRASSEN directory $AB_STRASSEN"; return 0; }
AB_BASE_VER=$(ab_version "$AB_BASE_ENG")
AB_CAND_VER=$(ab_version "$AB_CAND_ENG")
for vcheck in "$AB_BASE_VER" "$AB_CAND_VER"; do
  [ -n "$vcheck" ] || { expect varena-ab FAIL "cozy --version returned empty string"; return 0; }
done
AB_BASE_ES=$(ab_digest "$AB_BASE_SS")
AB_CAND_ES=$(ab_digest "$AB_CAND_SS")
if [ "$AB_BASE_VER" = "$AB_CAND_VER" ] && [ "$AB_BASE_ES" = "$AB_CAND_ES" ] && [ "$AB_BASE_SS" = "$AB_CAND_SS" ]; then
  expect varena-ab FAIL "base and candidate Engine+Strassen pairs are identical"; return 0
fi
ab_on() {
  local eng=$1 ss=$2 want_v=$3 want_es=$4 cap_arg=$5 want=0 show v eb ss_sha lim started before_ms i line
  [ -n "$(pod_derived "$CLI" "$M" reset)" ] || { log "varena-ab: no derived-state reset on $M (an --ssh rental)"; return 1; }
  [ "$cap_arg" = off ] || want=$((cap_arg << 30))
  if { [ -e "$eng" ] || [ -e "$ss" ]; } && declare -F ensure_local_dev >/dev/null 2>&1; then ensure_local_dev; fi
  before_ms=$("$CLI" --json machine show "$M" 2> /dev/null | jq -r '.status.started_at_ms // 0')
  "$CLI" --json machine update "$M" --engine "$eng" --strassen "$ss" --gpu-memory-limit "$([ "$cap_arg" = off ] && echo off || echo "${cap_arg}GiB")" -y \
    > ab-update.json 2> ab-update.log || { log "varena-ab: update to $want_v/$ss at $cap_arg: $(tail -c 300 ab-update.log | tr '\n' ' ')"; return 1; }
  ss_sha=$(jq -sr '[.[] | select((.strassen_sha256? // "") != "") | .strassen_sha256] | last // ""' ab-update.json 2>/dev/null || true)
  for i in $(seq 36); do
    show=$("$CLI" --json machine show "$M" 2> /dev/null)
    v=$(jq -r '.status.version // ""' <<< "$show")
    eb=$(jq -r '.status.executor_backend // ""' <<< "$show")
    started=$(jq -r '.status.started_at_ms // 0' <<< "$show")
    lim=$(jq -r '[.status.gpus[]? | .memory_limit_bytes // 0 | tostring] | unique | join(",")' <<< "$show")
    if [ "$v" = "$want_v" ] && [ "$eb" = strassen ] && [ "$lim" = "$want" ] && [ "$started" -gt "${before_ms:-0}" ] 2>/dev/null && { [ -z "$want_es" ] || [ "$ss_sha" = "$want_es" ]; }; then
      line=$(pod_derived "$CLI" "$M" settle); printf '%s\t%s\n' "$*" "$line" >> ab-derived.tsv
      pod_derived_zero "$line" && return 0
      log "varena-ab: $* starts with derived state it did not make: ${line:-no census}"; return 1
    fi
    sleep 5
  done
  log "varena-ab: machine show says ${v:-?}/${eb:-?}:strassen_sha256=${ss_sha:-?} at ${lim:-?} bytes, expected $want_v/strassen:${want_es:-any} at $want"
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
          prompt_upsampling:=false seed:=$s ;;
      qwen4mp) s=$((R + 720 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg qwen-image-2 generate)" prompt="A vintage tram crossing a cobbled square $v, fine architectural detail" \
          megapixels:=4 prompt_upsampling:=false seed:=$s ;;
      h3) s=$((R + 730 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg minimax-h3 generate)" \
          "beats:=[{\"description\":\"[Shot 1]\\nA paper boat drifts down a rain-filled gutter past glowing shop windows $v. The camera follows at street level as drops ripple the water.\",\"duration\":15}]" \
          soundscape="Rain on pavement, distant traffic." turbo:=true seed:=$s ;;
      ideogram) s=$((R + 740 + i + 100 * AB_PASS))
        cell "$n-$i$sfx" "$(pkg ideogram-4-6 generate)" \
          prompt="A bakery storefront $v with a painted sign that reads FRESH BREAD, photograph" \
          megapixels:=1 aspect_ratio=1:1 steps:=12 seed:=$s ;;
    esac
  done
}
ab_arm() {
  local which=$1 cap=$2 m=$3 cell=$4 sfx=$5
  if [ "$which" = base ]; then
    if ab_on "$AB_BASE_ENG" "$AB_BASE_SS" "$AB_BASE_VER" "$AB_BASE_ES" "$cap"; then
      ab_model "$m" "$cell" "$sfx"
    else
      expect "$cell$sfx" FAIL "$AB_BASE_VER/$AB_BASE_SS did not go on at $cap"
    fi
  else
    if ab_on "$AB_CAND_ENG" "$AB_CAND_SS" "$AB_CAND_VER" "$AB_CAND_ES" "$cap"; then
      ab_model "$m" "$cell" "$sfx"
    else
      expect "$cell$sfx" FAIL "$AB_CAND_VER/$AB_CAND_SS did not go on at $cap"
    fi
  fi
}
log "varena-ab: base $AB_BASE_ENG ($AB_BASE_SS) vs candidate $AB_CAND_ENG ($AB_CAND_SS)"
for lvl in off 8 6; do
  for m in h3 qwen4mp sdxl klein ideogram; do
    [ "$m" != ideogram ] || [ "$lvl" = off ] || continue
    [[ " ${AB_SKIP:-} " != *" ab-$m-$lvl "* ]] || continue
    AB_PASS=0 b=''; ab_arm base "$lvl" "$m" "ab-$m-$lvl$b" -released; ab_arm cand "$lvl" "$m" "ab-$m-$lvl$b" ''
    AB_PASS=1 b=-b; ab_arm cand "$lvl" "$m" "ab-$m-$lvl$b" ''; ab_arm base "$lvl" "$m" "ab-$m-$lvl$b" -released
  done
done
AB_PASS=0
for arm in released candidate candidate-b released-b; do
  AB_PASS=0 b=''; [[ $arm != *-b ]] || AB_PASS=1 b=-b
  if [ "${arm%-b}" = candidate ]; then
    sfx=''
    ab_on "$AB_CAND_ENG" "$AB_CAND_SS" "$AB_CAND_VER" "$AB_CAND_ES" off || { expect "ab-peers-$arm" FAIL "did not go on"; continue; }
  else
    sfx=-released
    ab_on "$AB_BASE_ENG" "$AB_BASE_SS" "$AB_BASE_VER" "$AB_BASE_ES" off || { expect "ab-peers-$arm" FAIL "did not go on"; continue; }
  fi
  for m in sdxl qwen4mp ideogram; do ab_model "$m" "ab-peers$b-$m" "$sfx"; done
done
AB_PASS=0
