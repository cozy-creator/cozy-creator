#!/usr/bin/env bash
# Build the universal Apple Silicon Metal kernel library (`strassen_kernels_apple.metallib`)
# from `kernels.metal` + `ggml_bridge.metal` + unmodified upstream MIT `ggml-metal` (`b13235`).
#
# Usage:
#   crates/strassen-kernels/scripts/build_metallib.sh [--llama-cpp-dir <path>] [output_path]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CRATE_DIR}/../.." && pwd)"
METAL_DIR="${CRATE_DIR}/csrc/metal"
SRC="${METAL_DIR}/kernels.metal"
LLAMA_CPP_DIR="${STRASSEN_LLAMA_CPP_DIR:-}"
OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-cpp-dir) LLAMA_CPP_DIR="${2:?missing --llama-cpp-dir value}"; shift 2 ;;
        --llama-cpp-dir=*) LLAMA_CPP_DIR="${1#*=}"; shift ;;
        --out|-o) OUT="${2:?missing --out value}"; shift 2 ;;
        -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "error: unknown option: $1" >&2; exit 2 ;;
        *) [[ -z "${OUT}" ]] || { echo "error: unexpected arg: $1" >&2; exit 2; }; OUT="$1"; shift ;;
    esac
done
OUT="${OUT:-${METAL_DIR}/strassen_kernels_apple.metallib}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${REPO_ROOT}/third_party/llama.cpp}"

expected_commit="$(awk '/^\[pins\.llama_cpp\]/{s=1;next} /^\[/{s=0;next} s && /^[[:space:]]*commit[[:space:]]*=/{v=$0;sub(/^[^=]*=[[:space:]]*"/,"",v);sub(/".*$/,"",v);print tolower(v);exit}' "${CRATE_DIR}/UPSTREAM-PINS.toml")"
[[ "${expected_commit}" =~ ^[0-9a-f]{40}$ ]] || { echo "error: invalid [pins.llama_cpp].commit in UPSTREAM-PINS.toml" >&2; exit 1; }
pin_commit="$(sed -nE 's/^[[:space:]]*commit=([0-9a-fA-F]{40})[[:space:]]*$/\1/p' "${REPO_ROOT}/crates/llm/llama.pin" | head -n 1 | tr 'A-F' 'a-f')"
[[ "${pin_commit}" == "${expected_commit}" ]] || { echo "error: UPSTREAM-PINS.toml (${expected_commit}) != crates/llm/llama.pin (${pin_commit:-<missing>})" >&2; exit 1; }
[[ -f "${SRC}" && -d "${LLAMA_CPP_DIR}" ]] || { echo "error: missing ${SRC} or llama.cpp checkout ${LLAMA_CPP_DIR}" >&2; exit 1; }
LLAMA_CPP_DIR="$(cd "${LLAMA_CPP_DIR}" && pwd)"
GGML_SRC="${LLAMA_CPP_DIR}/ggml/src"
GGML_INC="${LLAMA_CPP_DIR}/ggml/include"
GGML_METAL="${GGML_SRC}/ggml-metal"
GGML_KERNELS="${GGML_METAL}/kernels"
[[ -f "${GGML_METAL}/ggml-metal-impl.h" && -f "${GGML_SRC}/ggml-common.h" ]] || { echo "error: missing ggml-metal headers under ${LLAMA_CPP_DIR}" >&2; exit 1; }
if [[ -e "${LLAMA_CPP_DIR}/.git" ]]; then
    actual_commit="$(git -c "safe.directory=${LLAMA_CPP_DIR}" -C "${LLAMA_CPP_DIR}" rev-parse HEAD | tr 'A-F' 'a-f')"
    [[ "${actual_commit}" == "${expected_commit}" ]] || { echo "error: llama.cpp HEAD (${actual_commit}) != pinned (${expected_commit})" >&2; exit 1; }
fi
if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: build_metallib.sh requires macOS with Xcode Metal toolchain (xcrun)" >&2
    exit 1
fi

xcrun clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror \
    -isystem "${GGML_SRC}" -isystem "${GGML_INC}" -isystem "${GGML_METAL}" "${METAL_DIR}/ggml_metal_abi_check.cpp"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/strassen-metallib.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT
AIR_A7="${TMP_DIR}/strassen_kernels_apple7.air"
AIR_A9="${TMP_DIR}/strassen_kernels_apple9.air"
mkdir -p "$(dirname "${OUT}")"

echo "[strassen-metal] compiling ${SRC} -> ${AIR_A7} (MSL 3.1 Apple7/8+ common + simdgroup_matrix, -O2)"
xcrun -sdk macosx metal -std=metal3.1 -O2 -c "${SRC}" -o "${AIR_A7}"
LINK_INPUTS=("${AIR_A7}")
GGML_BF16_FLAGS=()
if xcrun -sdk macosx metal -std=metal3.1 -O2 -DSTRASSEN_METAL_NATIVE_BF16=1 -DSTRASSEN_METAL_A9_ONLY=1 \
    -c "${SRC}" -o "${AIR_A9}" 2>/dev/null; then
    echo "[strassen-metal] compiled Apple9+ native bfloat slice -> ${AIR_A9} (MSL 3.1 + GGML_METAL_HAS_BF16)"
    LINK_INPUTS+=("${AIR_A9}")
    GGML_BF16_FLAGS=(-DGGML_METAL_HAS_BF16=1)
else
    echo "[strassen-metal] note: Xcode toolchain lacks bfloat simdgroup_matrix; universal metallib will use Apple7/8+ simdgroup_float8x8 BF16 path"
fi

xcrun -sdk macosx metal -std=metal3.1 -O2 -c "${METAL_DIR}/ggml_bridge.metal" -o "${TMP_DIR}/ggml_bridge.air"
LINK_INPUTS+=("${TMP_DIR}/ggml_bridge.air")
for rel in \
    mul_mv.metal mul_mv_mma.metal mul_mm.metal quantize.metal \
    fa_aux.metal fa_f16.metal fa_f32.metal fa_f8_e4m3.metal \
    fa_q4_0.metal fa_q4_1.metal fa_q5_0.metal fa_q5_1.metal fa_q8_0.metal \
    fa_vec_f16.metal fa_vec_f32.metal fa_vec_f8_e4m3.metal \
    fa_vec_q4_0.metal fa_vec_q4_1.metal fa_vec_q5_0.metal fa_vec_q5_1.metal fa_vec_q8_0.metal \
    gated_delta_net.metal ssm.metal rope.metal argsort.metal; do
    [[ -f "${GGML_KERNELS}/${rel}" ]] || { echo "error: missing upstream ggml-metal source: ${GGML_KERNELS}/${rel}" >&2; exit 1; }
    air="${TMP_DIR}/ggml_${rel%.metal}.air"
    xcrun -sdk macosx metal -std=metal3.1 -O2 ${GGML_BF16_FLAGS[@]+"${GGML_BF16_FLAGS[@]}"} \
        -I "${GGML_SRC}" -I "${GGML_METAL}" -I "${GGML_KERNELS}" -c "${GGML_KERNELS}/${rel}" -o "${air}"
    LINK_INPUTS+=("${air}")
done

echo "[strassen-metal] linking ${#LINK_INPUTS[@]} AIR modules -> ${OUT}"
xcrun -sdk macosx metallib "${LINK_INPUTS[@]}" -o "${OUT}"

SYM_DUMP="${TMP_DIR}/symbols.txt"
xcrun -sdk macosx metal-nm "${OUT}" > "${SYM_DUMP}" 2>/dev/null || LC_ALL=C strings "${OUT}" > "${SYM_DUMP}"
for sym in \
    gemm_simdgroup_f16 flash_attention_simdgroup_f16 strassen_ggml_dequant_q8_1_f32 strassen_ggml_quantize_q8_1 \
    strassen_ggml_rms_norm_q8_1 strassen_ggml_add_rms_norm_q8_1 strassen_ggml_set_kv_max strassen_ggml_kv_scatter_dense \
    strassen_ggml_kv_scatter_q8_0 strassen_ggml_kv_scatter_q4_0 strassen_ggml_qsa_sparse_mask strassen_ggml_ssm_conv_state_f32 \
    mul_f32 unary_f32 l2_normalize_rows_f32 gdn_decay_gate_f32 moe_weighted_sum_f32 ple_gather_conv_f32 argmax_f32 copy_strided_u8 \
    kernel_mul_mv_q4_K_f32 kernel_mul_mv_id_q4_K_f32 kernel_mul_mm_q4_K_f32 kernel_mul_mm_id_q4_K_f32 \
    kernel_flash_attn_ext_vec_f16_dk128_dv128 kernel_flash_attn_ext_vec_q8_0_dk128_dv128 kernel_flash_attn_ext_vec_reduce \
    kernel_gated_delta_net_f32_4 kernel_ssm_conv_f32_f32_4 kernel_rope_neox_f32 kernel_get_rows_q4_K kernel_topk_moe_f32 kernel_argsort_f32_i32_desc; do
    grep -Fq "${sym}" "${SYM_DUMP}" || { echo "error: linked metallib missing required symbol: ${sym}" >&2; exit 1; }
done
ls -lh "${OUT}"
