#!/usr/bin/env bash
# Offline FFI binding generator for `cozy-llm` (`crates/llm/src/ffi_gen.rs`).
#
# Runs `bindgen` against real `llama.cpp` `b13235` headers (with
# `crates/llm/patches/0001-ggml-cuda-external-device-memory.patch` applied) so
# `Cargo.toml` and `build.rs` remain 100% free of `bindgen` / `libclang` build
# dependencies while `crates/llm/src/ffi_gen.rs` carries checked-in,
# layout-tested C-ABI bindings.
#
# Usage:
#   crates/llm/scripts/gen_llama_ffi.sh
#   LLAMA_SRC_DIR=/path/to/llama-b13235 crates/llm/scripts/gen_llama_ffi.sh
#
# Environment variables:
#   LLAMA_SRC_DIR   Existing llama.cpp b13235 checkout (cloned to a temp dir if unset)
#   BINDGEN         Path to `bindgen` CLI binary (default: `bindgen` on PATH)
#   LIBCLANG_PATH   Directory containing `libclang*.so` / `libclang.dylib` (auto-detected if unset)

set -euo pipefail

LLAMA_REPO="https://github.com/ggml-org/llama.cpp.git"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WRAPPER_H="${CRATE_DIR}/csrc/bindgen_wrapper.h"
PATCH_CUDA="${CRATE_DIR}/patches/0001-ggml-cuda-external-device-memory.patch"
OUT_RS="${CRATE_DIR}/src/ffi_gen.rs"
PIN_FILE="${CRATE_DIR}/llama.pin"

if [[ ! -f "${PIN_FILE}" ]]; then
  echo "error: missing llama.cpp pin file: ${PIN_FILE}" >&2
  exit 1
fi
LLAMA_TAG="$(sed -n 's/^tag=//p' "${PIN_FILE}" | head -n 1 | tr -d '\r')"
LLAMA_COMMIT="$(sed -n 's/^commit=//p' "${PIN_FILE}" | head -n 1 | tr -d '\r')"
if [[ -z "${LLAMA_TAG}" || ! "${LLAMA_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "error: invalid ${PIN_FILE} (expected tag=... and 40-hex commit=...)" >&2
  exit 1
fi

verify_llama_pin() {
  local dir="$1"
  local actual
  actual="$(git -C "${dir}" rev-parse HEAD 2>/dev/null || true)"
  if [[ "${actual}" != "${LLAMA_COMMIT}" ]]; then
    echo "error: llama.cpp checkout at ${dir} is at '${actual:-unknown}', expected pinned commit ${LLAMA_COMMIT} (${LLAMA_TAG} from ${PIN_FILE})" >&2
    exit 1
  fi
}

BINDGEN_BIN="${BINDGEN:-bindgen}"
if ! command -v "${BINDGEN_BIN}" >/dev/null 2>&1; then
  echo "error: bindgen CLI not found ('${BINDGEN_BIN}')." >&2
  echo "Install bindgen-cli into a local scratch dir or PATH, e.g.:" >&2
  echo "  cargo install --locked bindgen-cli" >&2
  exit 1
fi

if [[ ! -f "${WRAPPER_H}" ]]; then
  echo "error: missing wrapper header: ${WRAPPER_H}" >&2
  exit 1
fi
if [[ ! -f "${PATCH_CUDA}" ]]; then
  echo "error: missing required CUDA allocator patch: ${PATCH_CUDA}" >&2
  exit 1
fi

# Auto-detect LIBCLANG_PATH on Linux when not explicitly set.
if [[ -z "${LIBCLANG_PATH:-}" ]]; then
  for candidate in \
    /usr/lib/llvm-*/lib \
    /usr/lib/x86_64-linux-gnu \
    /usr/lib/aarch64-linux-gnu \
    /opt/homebrew/opt/llvm/lib \
    /usr/local/opt/llvm/lib; do
    if compgen -G "${candidate}/libclang*.so*" >/dev/null 2>&1 || \
       compgen -G "${candidate}/libclang*.dylib" >/dev/null 2>&1; then
      export LIBCLANG_PATH="${candidate}"
      break
    fi
  done
fi

TMP_DIR=""
cleanup() {
  if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
}
trap cleanup EXIT

SRC_DIR="${1:-${LLAMA_SRC_DIR:-}}"
if [[ -z "${SRC_DIR}" ]]; then
  TMP_DIR="$(mktemp -d -t cozy-llama-bindgen.XXXXXX)"
  SRC_DIR="${TMP_DIR}/llama.cpp"
  echo "==> Cloning llama.cpp at pinned tag ${LLAMA_TAG} (${LLAMA_COMMIT}) into ${SRC_DIR}"
  git clone --depth 1 --branch "${LLAMA_TAG}" "${LLAMA_REPO}" "${SRC_DIR}"
  verify_llama_pin "${SRC_DIR}"
elif [[ -d "${SRC_DIR}/.git" ]]; then
  verify_llama_pin "${SRC_DIR}"
fi

if [[ ! -f "${SRC_DIR}/include/llama.h" || ! -f "${SRC_DIR}/ggml/include/ggml-cuda.h" ]]; then
  echo "error: ${SRC_DIR} does not look like a llama.cpp checkout (missing include/llama.h or ggml/include/ggml-cuda.h)" >&2
  exit 1
fi

# Ensure patch 0001 is applied so `ggml_backend_cuda_allocator` and friends are present.
if ! grep -q "ggml_backend_cuda_set_allocator" "${SRC_DIR}/ggml/include/ggml-cuda.h"; then
  if [[ -n "${TMP_DIR}" ]]; then
    echo "==> Applying $(basename "${PATCH_CUDA}") to temporary checkout"
    git -C "${SRC_DIR}" apply --check "${PATCH_CUDA}"
    git -C "${SRC_DIR}" apply "${PATCH_CUDA}"
  else
    # Never mutate a caller-supplied checkout unexpectedly; patch a temporary header copy instead.
    TMP_DIR="$(mktemp -d -t cozy-llama-bindgen.XXXXXX)"
    echo "==> Patch 0001 not applied in ${SRC_DIR}; staging patched headers in ${TMP_DIR}"
    mkdir -p "${TMP_DIR}/include" "${TMP_DIR}/ggml/include"
    cp -a "${SRC_DIR}/include/." "${TMP_DIR}/include/"
    cp -a "${SRC_DIR}/ggml/include/." "${TMP_DIR}/ggml/include/"
    # Extract only the ggml/include/ggml-cuda.h hunk from patch 0001.
    git -C "${TMP_DIR}" init -q
    git -C "${TMP_DIR}" apply --include="ggml/include/ggml-cuda.h" "${PATCH_CUDA}"
    SRC_DIR="${TMP_DIR}"
  fi
fi

BINDGEN_VERSION="$("${BINDGEN_BIN}" --version)"

CLANG_ARGS=(
  -x c
  -std=c11
  "-I${SRC_DIR}/include"
  "-I${SRC_DIR}/ggml/include"
)

# If libclang is installed without matching clang resource headers (common on Debian/Ubuntu
# where `libclang-N` is installed without `clang-N`), append GCC's built-in C include dir
# (`stddef.h`, `stdbool.h`, `stdint.h`) as a fallback `-isystem` path.
if ! command -v clang >/dev/null 2>&1 && command -v gcc >/dev/null 2>&1; then
  GCC_INC="$(gcc -print-file-name=include 2>/dev/null || true)"
  if [[ -n "${GCC_INC}" && -d "${GCC_INC}" ]]; then
    CLANG_ARGS+=("-isystem" "${GCC_INC}")
  fi
fi

# Explicit allowlists matching every `llama_*`, `ggml_*`, and `gguf_*` symbol used by `crates/llm`.
ALLOW_TYPES=(
  # Opaque handles & typedefs
  ggml_context
  ggml_tensor
  gguf_context
  ggml_backend_buffer
  ggml_backend_buffer_type
  ggml_backend_device
  ggml_backend_buffer_t
  ggml_backend_buffer_type_t
  ggml_backend_dev_t
  llama_model
  llama_context
  llama_vocab
  llama_memory_i
  llama_memory_t
  llama_sampler
  llama_token
  llama_pos
  llama_seq_id
  # Enums
  ggml_type
  gguf_type
  llama_flash_attn_type
  llama_split_mode
  llama_load_mode
  llama_lazy_mode
  llama_context_type
  llama_pooling_type
  llama_attention_type
  llama_rope_scaling_type
  # Callbacks
  ggml_abort_callback
  ggml_backend_sched_eval_callback
  llama_progress_callback
  llama_model_set_tensor_data_t
  # C-ABI structs (each receives auto-generated `bindgen_test_layout_*` unit tests)
  ggml_init_params
  ggml_backend_cuda_allocator
  llama_model_tensor_buft_override
  llama_model_kv_override
  llama_sampler_seq_config
  llama_model_params
  llama_context_params
  llama_batch
  llama_sampler_chain_params
)

ALLOW_FUNCTIONS=(
  # ggml / gguf in-memory metadata & tensor descriptors
  ggml_tensor_overhead
  ggml_init
  ggml_free
  ggml_new_tensor
  ggml_set_name
  ggml_get_name
  ggml_nbytes
  ggml_backend_tensor_set
  ggml_backend_tensor_get
  ggml_backend_cpu_buffer_type
  gguf_init_empty
  gguf_free
  gguf_add_tensor
  gguf_get_n_kv
  gguf_get_n_tensors
  gguf_set_val_u8
  gguf_set_val_i8
  gguf_set_val_u16
  gguf_set_val_i16
  gguf_set_val_u32
  gguf_set_val_i32
  gguf_set_val_f32
  gguf_set_val_bool
  gguf_set_val_str
  gguf_set_val_u64
  gguf_set_val_i64
  gguf_set_val_f64
  gguf_set_arr_str
  gguf_set_arr_data
  # llama model & context lifecycle
  llama_backend_init
  llama_backend_free
  llama_model_default_params
  llama_context_default_params
  llama_model_init_from_user
  llama_model_load_from_file
  llama_model_free
  llama_init_from_model
  llama_free
  llama_n_ctx
  llama_n_batch
  llama_model_get_vocab
  llama_model_n_ctx_train
  llama_model_n_embd
  llama_model_n_layer
  llama_model_size
  llama_model_n_params
  llama_model_desc
  llama_get_memory
  llama_memory_clear
  # tokenization, batching, decode, sampling
  llama_vocab_n_tokens
  llama_vocab_bos
  llama_vocab_eos
  llama_vocab_eot
  llama_vocab_pad
  llama_tokenize
  llama_token_to_piece
  llama_vocab_is_eog
  llama_batch_init
  llama_batch_free
  llama_batch_get_one
  llama_decode
  llama_get_logits_ith
  llama_set_embeddings
  llama_get_embeddings
  llama_get_embeddings_ith
  llama_get_embeddings_seq
  llama_set_embeddings_layer_inp
  llama_get_embeddings_layer_inp
  llama_synchronize
  llama_sampler_chain_default_params
  llama_sampler_chain_init
  llama_sampler_chain_add
  llama_sampler_init_greedy
  llama_sampler_init_penalties
  llama_sampler_init_top_k
  llama_sampler_init_temp
  llama_sampler_init_top_p
  llama_sampler_init_dist
  llama_sampler_sample
  llama_sampler_accept
  llama_sampler_reset
  llama_sampler_free
  # patched ggml-cuda external device memory hooks (patch 0001)
  ggml_backend_cuda_set_allocator
  ggml_backend_cuda_buffer_type
  ggml_backend_cuda_get_device_count
)

ALLOW_VARS=(
  LLAMA_DEFAULT_SEED
  LLAMA_TOKEN_NULL
  GGML_MAX_DIMS
  GGUF_DEFAULT_ALIGNMENT
)

BINDGEN_ARGS=(
  --rust-target 1.85
  --rust-edition 2024
  --wrap-unsafe-ops
  --no-doc-comments
  --no-prepend-enum-name
  --formatter rustfmt
  --raw-line "// @generated by crates/llm/scripts/gen_llama_ffi.sh — DO NOT EDIT BY HAND."
  --raw-line "// Target: llama.cpp ${LLAMA_TAG} + patches/0001-ggml-cuda-external-device-memory.patch"
  --raw-line "// Generator: ${BINDGEN_VERSION}"
  --raw-line ""
  --raw-line "#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, unreachable_pub, unsafe_code, clippy::all)]"
)

for sym in "${ALLOW_TYPES[@]}"; do
  BINDGEN_ARGS+=(--allowlist-type "^${sym}$")
done
for sym in "${ALLOW_FUNCTIONS[@]}"; do
  BINDGEN_ARGS+=(--allowlist-function "^${sym}$")
done
for sym in "${ALLOW_VARS[@]}"; do
  BINDGEN_ARGS+=(--allowlist-var "^${sym}$")
done

echo "==> Running ${BINDGEN_VERSION} against ${SRC_DIR} -> ${OUT_RS}"
"${BINDGEN_BIN}" "${BINDGEN_ARGS[@]}" -o "${OUT_RS}" "${WRAPPER_H}" -- "${CLANG_ARGS[@]}"

CONST_LAYOUT_CHECKS="$(grep -c '^const _: () = {$' "${OUT_RS}" || true)"
FN_LAYOUT_TESTS="$(grep -c 'fn bindgen_test_layout_' "${OUT_RS}" || true)"
echo "==> Generated ${OUT_RS} ($(wc -l < "${OUT_RS}") lines, ${CONST_LAYOUT_CHECKS} compile-time layout checks, ${FN_LAYOUT_TESTS} runtime layout tests)"
