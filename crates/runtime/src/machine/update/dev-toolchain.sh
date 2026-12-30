# Embedded in the dev worker. The CUDA rental image has neither Python nor Cargo.
set -eu
if ! command -v make >/dev/null || ! command -v perl >/dev/null ||
   ! command -v cmake >/dev/null || ! command -v c++ >/dev/null ||
   ! command -v pkg-config >/dev/null || ! command -v curl >/dev/null; then
    if ! command -v apt-get >/dev/null || [ "$(id -u)" != 0 ]; then
        echo 'This dev worker needs curl, cmake, pkg-config, make, perl and a C++ compiler.' >&2
        exit 1
    fi
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -qy --no-install-recommends build-essential cmake pkg-config perl curl
fi
if ! command -v cargo >/dev/null; then
    if [ "$(uname -m)" != x86_64 ]; then
        echo 'Install Rust for this worker architecture before building.' >&2
        exit 1
    fi
    scratch=$(mktemp -d)
    trap 'rm -f "$scratch/rustup-init"; rmdir "$scratch"' EXIT
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 --max-time 120 \
        https://static.rust-lang.org/rustup/archive/1.29.3/x86_64-unknown-linux-gnu/rustup-init \
        -o "$scratch/rustup-init"
    echo "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55  $scratch/rustup-init" | sha256sum -c -
    chmod 700 "$scratch/rustup-init"
    "$scratch/rustup-init" -y --profile minimal --default-toolchain none --no-modify-path
fi
# rustup reads the workspace's pinned rust-toolchain.toml.
cargo -V
