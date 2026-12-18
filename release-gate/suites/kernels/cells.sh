# Suite `kernels`: native Rust Strassen CUDA kernel inventory and real GPU launch verification on this card (cl-1393).
# Queries the embedded runtime's kernel catalog (`cozy __cozy_runtime --kernels --arch <sm> --json`) without retired
# Python `cozy_runtime.bench` local code, and exercises native CUDA kernels through real `cozy run` built-in routes.
# Paul 11-04: "prior to a release, all of our kernels should be exercised at least once".
kernels_arch_for() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
    *sm121*|*12.1*) echo sm121 ;;
    *50[0-9][0-9]*|*rtx-pro-6000*|*blackwell-workstation*|*sm120*|*12.0*) echo sm120 ;;
    *b300*|*sm103*|*10.3*) echo sm103 ;;
    *b200*|*sm100*|*10.0*) echo sm100 ;;
    *h100*|*h200*|*hopper*|*sm90*|*9.0*) echo sm90 ;;
    *40[0-9][0-9]*|*l40*|*l4*|*ada*|*sm89*|*8.9*) echo sm89 ;;
    *a100*|*sm80*|*8.0*) echo sm80 ;;
    *30[0-9][0-9]*|*a40*|*a10*|*a6000*|*ampere*|*sm86*|*8.6*) echo sm86 ;;
    *) echo sm120 ;;
  esac
}

expect kernels-static SKIP "unified Rust Strassen runtime (${es:-${SS_NAME:-strassen}}) uses native CUDA kernels; no Python cozy_runtime wheel"

kernels_family=$("$CLI" --json machine show "$M" 2>/dev/null | jq -r '.status.gpus[0].family // .status.gpus[0].name // empty' || true)
kernels_arch=$(kernels_arch_for "${SKU} ${kernels_family}")
if "${REAL_CLI:-$CLI}" __cozy_runtime --kernels --arch "$kernels_arch" --json > "$OUT/kernels-inventory.json" 2> "$OUT/kernels-inventory.err" &&
   jq -e '.supported_on_arch > 0 and (.kernels | type == "array") and (.kernels | length == .supported_on_arch)' "$OUT/kernels-inventory.json" >/dev/null 2>&1; then
  expect kernels-inventory PASS "$(jq -r '"\(.target_arch) (\(.sidecar_filename)): \(.supported_on_arch)/\(.total_kernels) native kernels, est. \(.estimated_sidecar_mib) MiB"' "$OUT/kernels-inventory.json")"
else
  expect kernels-inventory FAIL "native kernel inventory failed for $kernels_arch: $(tail -c 240 "$OUT/kernels-inventory.err" 2>/dev/null | tr '\n' ' ')"
fi

# Exercise the native CUDA kernel stack on $M through real built-in `cozy run` paths (no retired Python drive package).
if [ -z "$ONLY" ] || [[ $ONLY == *",kernel-smoke-sdxl,"* ]]; then
  cell kernel-smoke-sdxl "$(pkg sdxl generate)" prompt="A brass astrolabe on a wooden desk, studio lighting" \
    megapixels:=1 steps:=8 guidance:=7 seed:=$((R + 401)) --gpus=1
fi
# The largest a public function accepts, through it: Regenerate-2K at 1440p from a plate the length of H3's longest shot.
# It reached 2^31 elements on one GPU, and the h3 suite's 5 s regen cells hid that for four releases. One card a gate, on
# 24 GB or more: about 30 min. Only `--only kernels-largest` runs it where a plain inventory pass is what's asked for.
if [[ $ONLY == *",kernels-largest,"* ]]; then
  nice -n 19 ffmpeg -v error -y -f lavfi -i testsrc2=size=1344x768:rate=24:duration=15 -c:v libx264 -pix_fmt yuv420p kernels-plate.mp4
  cell kernels-largest "$(pkg minimax-h3 upscale)" to=1440p --gpus=1 \
    video="$(box kernels_plate "$OUT/kernels-plate.mp4" "a test pattern with a moving sweep and a running timecode")"
fi
