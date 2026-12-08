#!/usr/bin/env bash
# Reproducibly clone, patch, and build `llama.cpp` at tag `b12466` with CUDA and
# `cozy-llm`'s `varena` external device memory + user-loader optional-tensor patches.
#
# Usage:
#   crates/llm/scripts/build_llama_cuda.sh
#   CMAKE_CUDA_ARCHITECTURES=89 LLAMA_BUILD_ROOT=/w/cozy-llama crates/llm/scripts/build_llama_cuda.sh
#
# Environment variables:
#   LLAMA_BUILD_ROOT          Output parent dir (default: /w/cozy-llama-b12466)
#   CMAKE_CUDA_ARCHITECTURES  CUDA SM target(s), e.g. 89 for RTX 4090, 86;89;90 (default: 89)
#   JOBS                      Parallel build jobs (default: nproc)
#   BUILD_TOOLS               Set 1 to also build llama-cli & llama-server for A/B parity (default: 1)
#   CLEAN_SRC                 Set 1 to reset an existing llama.cpp checkout before patching (default: 0)

set -euo pipefail

LLAMA_TAG="b12466"
LLAMA_REPO="https://github.com/ggml-org/llama.cpp.git"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CRATE_DIR}/../.." && pwd)"
PATCH_DIR="${CRATE_DIR}/patches"

BUILD_ROOT="${1:-${LLAMA_BUILD_ROOT:-/w/cozy-llama-${LLAMA_TAG}}}"
SRC_DIR="${BUILD_ROOT}/llama.cpp"
BUILD_DIR="${BUILD_ROOT}/build"
CUDA_ARCH="${CMAKE_CUDA_ARCHITECTURES:-89}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUILD_TOOLS="${BUILD_TOOLS:-1}"
CLEAN_SRC="${CLEAN_SRC:-0}"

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
  echo "==> Cloning llama.cpp at exact tag ${LLAMA_TAG} into ${SRC_DIR}"
  git clone --branch "${LLAMA_TAG}" --depth 1 "${LLAMA_REPO}" "${SRC_DIR}"
else
  echo "==> Reusing existing llama.cpp checkout at ${SRC_DIR}"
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

TOOLS_FLAG="OFF"
TARGETS=(llama ggml ggml-base ggml-cuda mtmd)
if [[ "${BUILD_TOOLS}" == "1" ]]; then
  TOOLS_FLAG="ON"
  TARGETS+=(llama-cli llama-server)
fi

echo "==> Configuring CMake (CUDA_ARCH=${CUDA_ARCH}, BUILD_TOOLS=${TOOLS_FLAG}, BUILD_MTMD=ON)"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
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

VARENA_LIB_DIR="${REPO_ROOT}/target/release"

cat <<EOF

==> Build succeeded! Shared libraries verified in: ${LIB_DIR}
    libmtmd verified at: ${MTMD_LIB}

Export these environment variables and build cozy-llm:

  export LLAMA_SRC_DIR="${SRC_DIR}"
  export LLAMA_LIB_DIR="${LIB_DIR}"
  export VARENA_LIB_DIR="${VARENA_LIB_DIR}"
  export LD_LIBRARY_PATH="\${LLAMA_LIB_DIR}:\${VARENA_LIB_DIR}:\${LD_LIBRARY_PATH:-}"

  RUSTFLAGS="-C prefer-dynamic" cargo build --release -p tensorfs -p varena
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
