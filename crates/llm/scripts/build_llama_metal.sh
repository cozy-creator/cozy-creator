#!/usr/bin/env bash
# Reproducibly clone, patch, and build `llama.cpp` at tag `b13235` with Metal + Accelerate/BLAS
# and `cozy-llm`'s portable user-loader optional-tensor patch on macOS.
#
# Usage:
#   crates/llm/scripts/build_llama_metal.sh
#   LLAMA_BUILD_ROOT=/tmp/cozy-llama-metal crates/llm/scripts/build_llama_metal.sh
#
# Environment variables:
#   LLAMA_BUILD_ROOT   Output parent dir (default: <repo>/target/cozy-llama-metal-b13235)
#   LLAMA_INSTALL_DIR  Installed relocatable dylib dir (default: ${LLAMA_BUILD_ROOT}/lib)
#   JOBS               Parallel build jobs (default: sysctl -n hw.ncpu)
#   BUILD_TOOLS        Set 1 to also build llama-cli & llama-server for A/B parity (default: 1)
#   CLEAN_SRC          Set 1 to reset an existing llama.cpp checkout before patching (default: 0)
#   USE_CCACHE         Set 1 to use ccache as C/CXX/OBJC/OBJCXX compiler launcher when installed (default: 0)
#   SKIP_IF_BUILT      Set 1 to skip clone/CMake if required prebuilt libs + headers already exist (default: 0)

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

BUILD_ROOT="${1:-${LLAMA_BUILD_ROOT:-${REPO_ROOT}/target/cozy-llama-metal-${LLAMA_TAG}}}"
SRC_DIR="${BUILD_ROOT}/llama.cpp"
BUILD_DIR="${BUILD_ROOT}/build"
INSTALL_DIR="${LLAMA_INSTALL_DIR:-${BUILD_ROOT}/lib}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
BUILD_TOOLS="${BUILD_TOOLS:-1}"
CLEAN_SRC="${CLEAN_SRC:-0}"
USE_CCACHE="${USE_CCACHE:-0}"
SKIP_IF_BUILT="${SKIP_IF_BUILT:-0}"

check_prebuilt_ready() {
  local lib_dir="${INSTALL_DIR}"
  local req_libs=(
    libllama.dylib
    libggml.dylib
    libggml-base.dylib
    libggml-cpu.dylib
    libggml-metal.dylib
    libggml-blas.dylib
  )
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
  if [[ ! -e "${lib_dir}/libmtmd.dylib" && ! -e "${lib_dir}/libmtmd.a" ]]; then
    return 1
  fi
  for hdr in "${req_headers[@]}"; do
    [[ -f "${hdr}" ]] || return 1
  done
  if [[ "${BUILD_TOOLS}" == "1" ]]; then
    [[ -x "${BUILD_DIR}/bin/llama-cli" && -x "${BUILD_DIR}/bin/llama-server" ]] || return 1
  fi
  return 0
}

normalize_dylib() {
  local dylib="$1"
  local changed=0
  local cur_id base dep rpath

  cur_id="$(otool -D "${dylib}" | tail -n +2 | head -n 1 | sed 's/^[[:space:]]*//')"
  if [[ -n "${cur_id}" && "${cur_id}" != @rpath/* ]]; then
    base="$(basename "${cur_id}")"
    install_name_tool -id "@rpath/${base}" "${dylib}"
    changed=1
  fi

  while IFS= read -r dep; do
    [[ -z "${dep}" ]] && continue
    case "${dep}" in
      "${BUILD_ROOT}"/* | libllama*.dylib | libmtmd*.dylib | libggml*.dylib | */libllama*.dylib | */libmtmd*.dylib | */libggml*.dylib)
        if [[ "${dep}" != @rpath/* && "${dep}" != @loader_path/* && "${dep}" != @executable_path/* ]]; then
          install_name_tool -change "${dep}" "@rpath/$(basename "${dep}")" "${dylib}"
          changed=1
        fi
        ;;
    esac
  done < <(otool -L "${dylib}" | tail -n +2 | awk '{print $1}')

  local has_loader_rpath=0
  while IFS= read -r rpath; do
    [[ -z "${rpath}" ]] && continue
    if [[ "${rpath}" == "@loader_path" ]]; then
      has_loader_rpath=1
    elif [[ "${rpath}" == "${BUILD_ROOT}"* || "${rpath}" == "${BUILD_DIR}"* ]]; then
      install_name_tool -delete_rpath "${rpath}" "${dylib}"
      changed=1
    fi
  done < <(otool -l "${dylib}" | awk '
    /cmd LC_RPATH/ { found = 1; next }
    found && $1 == "path" {
      sub(/^[[:space:]]*path /, "")
      sub(/ \(offset [0-9]+\)$/, "")
      print
      found = 0
    }
  ')

  if [[ "${has_loader_rpath}" == "0" ]]; then
    install_name_tool -add_rpath "@loader_path" "${dylib}"
    changed=1
  fi

  # Re-sign modified Mach-O dylibs with an ad-hoc signature so Apple Silicon AMFI accepts them.
  if [[ "${changed}" == "1" ]] && command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "${dylib}"
  fi
}

if [[ "${SKIP_IF_BUILT}" == "1" ]]; then
  if check_prebuilt_ready; then
    if [[ -d "${SRC_DIR}/.git" ]]; then
      verify_llama_pin "${SRC_DIR}"
    fi
    if [[ -e "${INSTALL_DIR}/libmtmd.dylib" ]]; then
      MTMD_LIB="${INSTALL_DIR}/libmtmd.dylib"
    else
      MTMD_LIB="${INSTALL_DIR}/libmtmd.a"
    fi
    echo "==> Prebuilt llama.cpp Metal libraries and headers already present in ${BUILD_ROOT}; skipping clone/CMake build"
    echo "    Shared libraries verified in: ${INSTALL_DIR}"
    echo "    libmtmd verified at: ${MTMD_LIB}"
    exit 0
  fi
  echo "==> SKIP_IF_BUILT=1 requested, but prebuilt outputs are incomplete; proceeding with full build"
fi

PATCHES=(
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

echo "==> Applying portable cozy-llm patches to ${SRC_DIR}"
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
    echo "==> Enabling ccache compiler launchers (C/CXX/OBJC/OBJCXX)"
    CMAKE_EXTRA_ARGS+=(
      -DCMAKE_C_COMPILER_LAUNCHER=ccache
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
      -DCMAKE_OBJC_COMPILER_LAUNCHER=ccache
      -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache
    )
  else
    echo "warning: USE_CCACHE=1 set, but ccache is not installed; continuing without ccache" >&2
  fi
fi

TOOLS_FLAG="OFF"
TARGETS=(llama ggml ggml-base ggml-metal ggml-blas mtmd)
if [[ "${BUILD_TOOLS}" == "1" ]]; then
  TOOLS_FLAG="ON"
  TARGETS+=(llama-cli llama-server)
fi

echo "==> Configuring CMake for macOS Metal (BUILD_TOOLS=${TOOLS_FLAG}, BUILD_MTMD=ON, USE_CCACHE=${USE_CCACHE})"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  ${CMAKE_GEN_ARGS[@]+"${CMAKE_GEN_ARGS[@]}"} \
  ${CMAKE_EXTRA_ARGS[@]+"${CMAKE_EXTRA_ARGS[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DCMAKE_MACOSX_RPATH=ON \
  -DCMAKE_INSTALL_RPATH="@loader_path" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_BLAS=ON \
  -DGGML_CUDA=OFF \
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
if [[ ! -e "${LIB_DIR}/libllama.dylib" ]]; then
  FOUND_LIB="$(find "${BUILD_DIR}" -maxdepth 3 -name 'libllama.dylib' -print -quit || true)"
  if [[ -n "${FOUND_LIB}" ]]; then
    LIB_DIR="$(dirname "${FOUND_LIB}")"
  fi
fi

REQUIRED_LIBS=(
  libllama.dylib
  libggml.dylib
  libggml-base.dylib
  libggml-cpu.dylib
  libggml-metal.dylib
  libggml-blas.dylib
)
for lib in "${REQUIRED_LIBS[@]}"; do
  if [[ ! -e "${LIB_DIR}/${lib}" ]]; then
    echo "error: expected shared library ${LIB_DIR}/${lib} was not produced" >&2
    exit 1
  fi
done

MTMD_DIR="${LIB_DIR}"
if [[ ! -e "${MTMD_DIR}/libmtmd.dylib" && ! -e "${MTMD_DIR}/libmtmd.a" ]]; then
  FOUND_MTMD="$(find "${BUILD_DIR}" -maxdepth 4 \( -name 'libmtmd.dylib' -o -name 'libmtmd.a' \) -print -quit || true)"
  if [[ -n "${FOUND_MTMD}" ]]; then
    MTMD_DIR="$(dirname "${FOUND_MTMD}")"
  else
    echo "error: expected libmtmd.dylib or libmtmd.a was not produced under ${BUILD_DIR}" >&2
    exit 1
  fi
fi

echo "==> Installing relocatable dylibs into ${INSTALL_DIR}"
rm -rf "${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}"

shopt -s nullglob
for lib in "${LIB_DIR}"/libllama*.dylib "${LIB_DIR}"/libggml*.dylib "${MTMD_DIR}"/libmtmd*.dylib; do
  cp -P "${lib}" "${INSTALL_DIR}/"
done
if [[ ! -e "${INSTALL_DIR}/libmtmd.dylib" && -e "${MTMD_DIR}/libmtmd.a" ]]; then
  cp "${MTMD_DIR}/libmtmd.a" "${INSTALL_DIR}/"
fi

if command -v install_name_tool >/dev/null 2>&1 && command -v otool >/dev/null 2>&1; then
  for dylib in "${INSTALL_DIR}"/libllama*.dylib "${INSTALL_DIR}"/libmtmd*.dylib "${INSTALL_DIR}"/libggml*.dylib; do
    [[ -L "${dylib}" ]] && continue
    chmod 0755 "${dylib}"
    normalize_dylib "${dylib}"
  done
fi

for lib in "${REQUIRED_LIBS[@]}"; do
  if [[ ! -e "${INSTALL_DIR}/${lib}" ]]; then
    echo "error: installed shared library missing: ${INSTALL_DIR}/${lib}" >&2
    exit 1
  fi
done

if [[ -e "${INSTALL_DIR}/libmtmd.dylib" ]]; then
  MTMD_LIB="${INSTALL_DIR}/libmtmd.dylib"
else
  MTMD_LIB="${INSTALL_DIR}/libmtmd.a"
fi

cat <<EOF

==> Build succeeded! Relocatable Metal dylibs installed in: ${INSTALL_DIR}
    libmtmd verified at: ${MTMD_LIB}

Export these environment variables and build cozy-llama with Metal:

  export LLAMA_SRC_DIR="${SRC_DIR}"
  export LLAMA_LIB_DIR="${INSTALL_DIR}"

  cargo rustc --release -p cozy-llm --bin cozy-llama --features metal,llama -- \\
    -C 'link-arg=-Wl,-rpath,@executable_path' \\
    -C 'link-arg=-Wl,-rpath,@executable_path/../lib' \\
    -C 'link-arg=-Wl,-rpath,@executable_path/../lib/cozy/strassen'

Run standalone generation:

  DYLD_LIBRARY_PATH="\${LLAMA_LIB_DIR}" ./target/release/cozy-llama --generate \\
    --store /path/to/tfs-store --header sha256:<digest> \\
    --prompt "Hello, explain why a lighthouse matters in one sentence." \\
    --max-tokens 64 --temperature 0.0 --json
EOF
