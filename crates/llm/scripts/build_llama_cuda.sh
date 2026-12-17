#!/usr/bin/env bash
# Reproducibly clone, patch, and build `llama.cpp` at tag `b13235` with CUDA and
# `cozy-llm`'s `varena` external device memory + user-loader optional-tensor patches.
#
# Usage:
#   crates/llm/scripts/build_llama_cuda.sh
#   CMAKE_CUDA_ARCHITECTURES=89 LLAMA_BUILD_ROOT=/w/cozy-llama crates/llm/scripts/build_llama_cuda.sh
#
# Environment variables:
#   LLAMA_BUILD_ROOT          Output parent dir (default: /w/cozy-llama-b13235)
#   CMAKE_CUDA_ARCHITECTURES  CUDA SM target(s), e.g. 89 for RTX 4090, 86;89;90 (default: 89)
#   GGML_CUDA_FA_ALL_QUANTS   Compile all FlashAttention KV quant combos (default: OFF; b13235 default)
#   JOBS                      Parallel build jobs (default: nproc)
#   BUILD_TOOLS               Set 1 to also build llama-cli & llama-server for A/B parity (default: 1)
#   CLEAN_SRC                 Set 1 to reset an existing llama.cpp checkout before patching (default: 0)
#   USE_CCACHE                Set 1 to use ccache as C/CXX/CUDA compiler launcher when installed (default: 0)
#   SKIP_IF_BUILT             Set 1 to skip clone/CMake if required prebuilt libs + headers already exist (default: 0)

set -euo pipefail

LLAMA_REPO="https://github.com/ggml-org/llama.cpp.git"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CRATE_DIR}/../.." && pwd)"
PATCH_DIR="${CRATE_DIR}/patches"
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

BUILD_ROOT="${1:-${LLAMA_BUILD_ROOT:-/w/cozy-llama-${LLAMA_TAG}}}"
SRC_DIR="${BUILD_ROOT}/llama.cpp"
BUILD_DIR="${BUILD_ROOT}/build"
CUDA_ARCH="${CMAKE_CUDA_ARCHITECTURES:-89}"
GGML_CUDA_FA_ALL_QUANTS="${GGML_CUDA_FA_ALL_QUANTS:-OFF}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUILD_TOOLS="${BUILD_TOOLS:-1}"
CLEAN_SRC="${CLEAN_SRC:-0}"
USE_CCACHE="${USE_CCACHE:-0}"
SKIP_IF_BUILT="${SKIP_IF_BUILT:-0}"

check_prebuilt_ready() {
  local lib_dir="${BUILD_DIR}/bin"
  local req_libs=(libllama.so libggml.so libggml-base.so libggml-cpu.so libggml-cuda.so)
  local req_headers=(
    "${SRC_DIR}/include/llama.h"
    "${SRC_DIR}/src/llama-ext.h"
    "${SRC_DIR}/src/llama-arch.h"
    "${SRC_DIR}/ggml/include/ggml.h"
    "${SRC_DIR}/ggml/include/ggml-backend.h"
    "${SRC_DIR}/tools/mtmd/mtmd.h"
    "${SRC_DIR}/tools/mtmd/mtmd-helper.h"
  )
  local lib hdr
  for lib in "${req_libs[@]}"; do
    [[ -e "${lib_dir}/${lib}" ]] || return 1
  done
  if [[ ! -e "${lib_dir}/libmtmd.so" && ! -e "${lib_dir}/libmtmd.a" ]]; then
    return 1
  fi
  for hdr in "${req_headers[@]}"; do
    [[ -f "${hdr}" ]] || return 1
  done
  if [[ "${BUILD_TOOLS}" == "1" ]]; then
    [[ -x "${lib_dir}/llama-cli" && -x "${lib_dir}/llama-server" ]] || return 1
  fi
  return 0
}

if [[ "${SKIP_IF_BUILT}" == "1" ]]; then
  if check_prebuilt_ready; then
    if [[ -d "${SRC_DIR}/.git" ]]; then
      verify_llama_pin "${SRC_DIR}"
    fi
    LIB_DIR="${BUILD_DIR}/bin"
    if [[ -e "${LIB_DIR}/libmtmd.so" ]]; then
      MTMD_LIB="${LIB_DIR}/libmtmd.so"
    else
      MTMD_LIB="${LIB_DIR}/libmtmd.a"
    fi
    echo "==> Prebuilt llama.cpp libraries and headers already present in ${BUILD_ROOT}; skipping clone/CMake build"
    echo "    Shared libraries verified in: ${LIB_DIR}"
    echo "    libmtmd verified at: ${MTMD_LIB}"
    exit 0
  fi
  echo "==> SKIP_IF_BUILT=1 requested, but prebuilt outputs are incomplete; proceeding with full build"
fi

PATCHES=(
  "${PATCH_DIR}/0001-ggml-cuda-external-device-memory.patch"
  "${PATCH_DIR}/0002-llama-user-loader-optional-tensors.patch"
)

for patch in "${PATCHES[@]}"; do
  if [[ ! -f "${patch}" ]]; then
    echo "error: missing required patch: ${patch}" >&2
    exit 1
  fi
done

mkdir -p "${BUILD_ROOT}"

if [[ ! -d "${SRC_DIR}/.git" ]]; then
  if [[ -d "${SRC_DIR}" ]]; then
    echo "==> Removing incomplete non-git source directory at ${SRC_DIR}"
    rm -rf "${SRC_DIR}"
  fi
  echo "==> Cloning llama.cpp at pinned tag ${LLAMA_TAG} (${LLAMA_COMMIT}) into ${SRC_DIR}"
  git clone --branch "${LLAMA_TAG}" --depth 1 "${LLAMA_REPO}" "${SRC_DIR}"
  verify_llama_pin "${SRC_DIR}"
else
  echo "==> Reusing existing llama.cpp checkout at ${SRC_DIR}"
  verify_llama_pin "${SRC_DIR}"
  if [[ "${CLEAN_SRC}" == "1" ]]; then
    git -C "${SRC_DIR}" reset --hard HEAD
    git -C "${SRC_DIR}" clean -fd
  fi
fi

echo "==> Applying cozy-llm patches to ${SRC_DIR}"
for patch in "${PATCHES[@]}"; do
  patch_name="$(basename "${patch}")"
  if git -C "${SRC_DIR}" apply --reverse --check "${patch}" 2>/dev/null; then
    echo "    [skip] ${patch_name} (already applied)"
  else
    git -C "${SRC_DIR}" apply --check "${patch}"
    git -C "${SRC_DIR}" apply "${patch}"
    echo "    [ok]   ${patch_name}"
  fi
done

CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GEN_ARGS=(-G Ninja)
fi

CMAKE_EXTRA_ARGS=()
if [[ "${USE_CCACHE}" == "1" ]]; then
  if command -v ccache >/dev/null 2>&1; then
    echo "==> Enabling ccache compiler launchers (C/CXX/CUDA)"
    CMAKE_EXTRA_ARGS+=(
      -DCMAKE_C_COMPILER_LAUNCHER=ccache
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
    )
  else
    echo "warning: USE_CCACHE=1 set, but ccache is not installed; continuing without ccache" >&2
  fi
fi

TOOLS_FLAG="OFF"
TARGETS=(llama ggml ggml-base ggml-cuda mtmd)
if [[ "${BUILD_TOOLS}" == "1" ]]; then
  TOOLS_FLAG="ON"
  TARGETS+=(llama-cli llama-server)
fi

echo "==> Configuring CMake (CUDA_ARCH=${CUDA_ARCH}, BUILD_TOOLS=${TOOLS_FLAG}, BUILD_MTMD=ON, GGML_CUDA_FA_ALL_QUANTS=${GGML_CUDA_FA_ALL_QUANTS}, USE_CCACHE=${USE_CCACHE})"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  ${CMAKE_GEN_ARGS[@]+"${CMAKE_GEN_ARGS[@]}"} \
  ${CMAKE_EXTRA_ARGS[@]+"${CMAKE_EXTRA_ARGS[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS="${GGML_CUDA_FA_ALL_QUANTS}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_BUILD_TOOLS="${TOOLS_FLAG}" \
  -DLLAMA_BUILD_MTMD=ON

echo "==> Building targets: ${TARGETS[*]} (-j ${JOBS})"
cmake --build "${BUILD_DIR}" -j "${JOBS}" --target "${TARGETS[@]}"

LIB_DIR="${BUILD_DIR}/bin"
if [[ ! -f "${LIB_DIR}/libllama.so" ]]; then
  FOUND_LIB="$(find "${BUILD_DIR}" -maxdepth 3 -name 'libllama.so' -print -quit || true)"
  if [[ -n "${FOUND_LIB}" ]]; then
    LIB_DIR="$(dirname "${FOUND_LIB}")"
  fi
fi

REQUIRED_LIBS=(libllama.so libggml.so libggml-base.so libggml-cuda.so)
for lib in "${REQUIRED_LIBS[@]}"; do
  if [[ ! -e "${LIB_DIR}/${lib}" ]]; then
    echo "error: expected shared library ${LIB_DIR}/${lib} was not produced" >&2
    exit 1
  fi
done

MTMD_LIB=""
if [[ -e "${LIB_DIR}/libmtmd.so" ]]; then
  MTMD_LIB="${LIB_DIR}/libmtmd.so"
elif [[ -e "${LIB_DIR}/libmtmd.a" ]]; then
  MTMD_LIB="${LIB_DIR}/libmtmd.a"
else
  FOUND_MTMD="$(find "${BUILD_DIR}" -maxdepth 4 \( -name 'libmtmd.so' -o -name 'libmtmd.a' \) -print -quit || true)"
  if [[ -n "${FOUND_MTMD}" ]]; then
    MTMD_LIB="${FOUND_MTMD}"
  fi
fi
if [[ -z "${MTMD_LIB}" ]]; then
  echo "error: expected libmtmd.so or libmtmd.a was not produced under ${BUILD_DIR}" >&2
  exit 1
fi

cat <<EOF

==> Build succeeded! Shared libraries verified in: ${LIB_DIR}
    libmtmd verified at: ${MTMD_LIB}

Export these environment variables and build cozy-llm:

  export LLAMA_SRC_DIR="${SRC_DIR}"
  export LLAMA_LIB_DIR="${LIB_DIR}"
  export LD_LIBRARY_PATH="\${LLAMA_LIB_DIR}:\${LD_LIBRARY_PATH:-}"

  cargo build --release -p cozy-llm --features cuda,llama

Run standalone generation / parity benchmark:

  # Zero-GGUF TensorFS checkpoint:
  ./target/release/cozy-llm --generate \\
    --store /path/to/tfs-store --header sha256:<digest> \\
    --prompt "Hello, explain why a lighthouse matters in one sentence." \\
    --max-tokens 64 --temperature 0.0 --json

  # Optional raw GGUF A/B parity test:
  ./target/release/cozy-llm --generate \\
    --gguf /path/to/model.gguf \\
    --prompt "Hello, explain why a lighthouse matters in one sentence." \\
    --max-tokens 64 --temperature 0.0 --json
EOF
