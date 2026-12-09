#!/usr/bin/env bash
# Fast live development loop for an already-running remote GPU machine (zero pod restart for
# Strassen runtime changes). Builds native Strassen binaries from this checkout (locally or on the
# remote pod's fast CPUs with --remote-build) and hot-swaps them through the Engine's authenticated
# `cozy machine update <machine> --strassen` endpoint so drain, idle native executor retirement,
# pre-drain ELF/glibc/--version checks, and per-SM CUDA sidecar protection are always respected.
#
# Usage:
#   scripts/dev-remote.sh <machine> [options]
#
# Options:
#   --once            Build and push once (default)
#   --watch           Watch Strassen/engine crates with watchexec and hot-swap on edit
#   --with-engine     Also build and update the `cozy` Engine binary (triggers Engine restart)
#   --with-llama      Also build and push `cozy-llama` and `libvarena.so`
#   --remote-build    Sync source over `cozy machine ssh` and compile on the remote pod's CPUs,
#                     then push the built artifacts via `cozy machine update --strassen`
#   --debug           Build debug profile (CARGO_PROFILE_DEV_DEBUG=0) for faster link cycles
#   --release         Build release profile (default)
#   --cozy <BIN>      Path to `cozy` CLI binary (default: cozy on PATH)
#   -h, --help        Show this help
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$HOME/.cozy/bin:$PATH"
cd "$root"

say() { printf '%s %s\n' "$(date -Is)" "$*"; }
die() { printf '%s dev-remote: %s\n' "$(date -Is)" "$*" >&2; exit 1; }

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

machine=
mode=once
with_engine=0
with_llama=0
remote_build=0
profile=release
cozy_bin="${COZY_BIN:-cozy}"

while (($#)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --once)
            mode=once
            ;;
        --watch)
            mode=watch
            ;;
        --with-engine)
            with_engine=1
            ;;
        --with-llama)
            with_llama=1
            ;;
        --remote-build)
            remote_build=1
            ;;
        --debug)
            profile=debug
            ;;
        --release)
            profile=release
            ;;
        --cozy)
            shift
            (($#)) || die "--cozy requires a binary path"
            cozy_bin=$1
            ;;
        --*)
            die "unknown option: $1 (try --help)"
            ;;
        *)
            if [[ -z $machine ]]; then
                machine=$1
            else
                die "unexpected extra argument: $1 (machine is already '$machine')"
            fi
            ;;
    esac
    shift
done

[[ -n $machine ]] || { usage >&2; exit 2; }
command -v "$cozy_bin" >/dev/null 2>&1 || die "cannot find '$cozy_bin' on PATH (pass --cozy <path>)"

if [[ $mode == watch ]]; then
    command -v watchexec >/dev/null 2>&1 || die "--watch requires watchexec on PATH"
    watch_args=(
        --watch crates/strassen
        --watch crates/cozy-runtime
        --watch crates/models
        --watch crates/varena
        --watch crates/varena-client
        --watch crates/executor-api
        --watch crates/tensorfs
        --watch Cargo.toml
        --watch Cargo.lock
        --watch rust-toolchain.toml
    )
    ((with_llama)) && watch_args+=(--watch crates/llm)
    ((with_engine)) && watch_args+=(
        --watch crates/engine
        --watch crates/api
        --watch crates/platform
        --watch crates/cli
        --watch crates/calcifer
        --watch crates/cozy
    )
    replay=("$root/scripts/dev-remote.sh" "$machine" --once "--$profile" --cozy "$cozy_bin")
    ((with_engine)) && replay+=(--with-engine)
    ((with_llama)) && replay+=(--with-llama)
    ((remote_build)) && replay+=(--remote-build)
    say "watching checkout for $machine (Ctrl-C to stop)"
    exec watchexec --debounce 500ms --on-busy-update queue --shell none \
        "${watch_args[@]}" \
        --ignore '**/target/**' --ignore '**/node_modules/**' --ignore '**/dist/**' \
        --ignore '**/__pycache__/**' --ignore '**/*.pyc' \
        -- "${replay[@]}"
fi

started=$SECONDS
staging=$(mktemp -d "${TMPDIR:-/tmp}/cozy-dev-remote.XXXXXX")
trap 'rm -rf "$staging"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

build_local() {
    export CARGO_TARGET_DIR="${COZY_DEV_TARGET_DIR:-$root/target/dev-remote}"
    export CARGO_PROFILE_DEV_DEBUG=0
    export CARGO_INCREMENTAL=1
    mkdir -p "$CARGO_TARGET_DIR"

    exec 8>"$CARGO_TARGET_DIR/build.lock"
    flock 8

    local profile_flag=() out_subdir=debug
    if [[ $profile == release ]]; then
        profile_flag=(--release)
        out_subdir=release
    fi
    local jobs="${COZY_DEV_JOBS:-4}"
    local runtime_features=(--features cuda)
    if [[ $(uname -s) == Darwin ]]; then
        runtime_features=()
    fi

    say "building cozy-runtime ($profile) locally from $root"
    cargo build --locked "${profile_flag[@]}" --jobs "$jobs" \
        -p cozy-runtime --bin cozy-runtime "${runtime_features[@]}"

    mkdir -p "$staging/strassen"
    cp "$CARGO_TARGET_DIR/$out_subdir/cozy-runtime" "$staging/strassen/cozy-runtime"
    chmod 0755 "$staging/strassen/cozy-runtime"

    if ((with_llama)); then
        say "building libvarena.so and cozy-llama ($profile) locally"
        cargo rustc --locked "${profile_flag[@]}" --jobs "$jobs" \
            -p varena --lib --features cuda --crate-type cdylib
        cp "$CARGO_TARGET_DIR/$out_subdir/libvarena.so" "$staging/strassen/libvarena.so"
        chmod 0755 "$staging/strassen/libvarena.so"

        local llama_features="cuda"
        if [[ -n ${LLAMA_SRC_DIR:-} && -n ${LLAMA_LIB_DIR:-} ]]; then
            llama_features="cuda,llama"
        fi
        VARENA_LIB_DIR="$CARGO_TARGET_DIR/$out_subdir" \
        cargo rustc --locked "${profile_flag[@]}" --jobs "$jobs" \
            -p cozy-llm --bin cozy-llama --features "$llama_features" -- \
            -C 'link-arg=-Wl,--disable-new-dtags' \
            -C 'link-arg=-Wl,-rpath,$ORIGIN' \
            -C 'link-arg=-Wl,-rpath,$ORIGIN/../lib/cozy/strassen'
        cp "$CARGO_TARGET_DIR/$out_subdir/cozy-llama" "$staging/strassen/cozy-llama"
        chmod 0755 "$staging/strassen/cozy-llama"
    fi

    if ((with_engine)); then
        say "building cozy Engine ($profile) locally"
        local host_target
        host_target=$(rustc -vV | sed -n 's/^host: //p')
        if [[ -f scripts/prepare-securefs.py ]]; then
            export COZY_SECUREFS_ARCHIVE
            COZY_SECUREFS_ARCHIVE=$(python3 scripts/prepare-securefs.py \
                --target "$host_target" --out-dir "$CARGO_TARGET_DIR/vault-helper")
            export COZY_SECUREFS_REQUIRED=1
        fi
        cargo build --locked "${profile_flag[@]}" --jobs "$jobs" --package cozy
        cp "$CARGO_TARGET_DIR/$out_subdir/cozy" "$staging/cozy"
        chmod 0755 "$staging/cozy"
    fi

    flock -u 8
    exec 8>&-
}

build_remote() {
    local remote_root="${COZY_REMOTE_BUILD_DIR:-/tmp/cozy-dev-remote}"
    local remote_src="$remote_root/src"
    local remote_target="$remote_root/target"
    local remote_stage="$remote_root/stage"
    local out_subdir=debug
    local profile_flag=""
    if [[ $profile == release ]]; then
        out_subdir=release
        profile_flag="--release"
    fi

    say "syncing checkout to $machine:$remote_src via cozy machine ssh"
    # Sync tracked + non-ignored untracked workspace sources (no target/, .git/, node_modules/).
    # Pass paths as shell-escaped positional args so OpenSSH's remote shell never interpolates them.
    local sync_cmd
    sync_cmd=$(printf 'bash -c %q _ %q %q %q' \
        'set -euo pipefail; mkdir -p "$1" "$2" "$3"; rm -rf "$1/crates" "$3" && mkdir -p "$3"; tar -xf - -C "$1"' \
        "$remote_src" "$remote_target" "$remote_stage")
    git ls-files -z --cached --others --exclude-standard \
        | tar --null -T - -cf - \
        | "$cozy_bin" machine ssh "$machine" -- "$sync_cmd"

    say "compiling on $machine ($profile, with_llama=$with_llama, with_engine=$with_engine)"
    local build_cmd
    build_cmd=$(printf 'bash -s -- %q %q %q %q %q %q %q' \
        "$remote_src" "$remote_target" "$remote_stage" "$out_subdir" "$profile_flag" "$with_llama" "$with_engine")
    "$cozy_bin" machine ssh "$machine" -- "$build_cmd" <<'REMOTE_BUILD'
set -euo pipefail
src="$1"
target="$2"
stage="$3"
out_subdir="$4"
profile_flag="$5"
with_llama="$6"
with_engine="$7"

export PATH="$HOME/.cargo/bin:/usr/local/cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=1

command -v cargo >/dev/null 2>&1 || {
    echo "remote pod has no cargo on PATH; install rustup first" >&2
    exit 1
}

cd "$src"
jobs="$(nproc 2>/dev/null || echo 4)"
mkdir -p "$stage/strassen"

cargo build --locked ${profile_flag:+$profile_flag} --jobs "$jobs" \
    -p cozy-runtime --bin cozy-runtime --features cuda
cp "$target/$out_subdir/cozy-runtime" "$stage/strassen/cozy-runtime"
chmod 0755 "$stage/strassen/cozy-runtime"

if [ "$with_llama" = "1" ]; then
    cargo rustc --locked ${profile_flag:+$profile_flag} --jobs "$jobs" \
        -p varena --lib --features cuda --crate-type cdylib
    cp "$target/$out_subdir/libvarena.so" "$stage/strassen/libvarena.so"
    chmod 0755 "$stage/strassen/libvarena.so"

    llama_features="cuda"
    if [ -n "${LLAMA_SRC_DIR:-}" ] && [ -n "${LLAMA_LIB_DIR:-}" ]; then
        llama_features="cuda,llama"
    fi
    VARENA_LIB_DIR="$target/$out_subdir" \
    cargo rustc --locked ${profile_flag:+$profile_flag} --jobs "$jobs" \
        -p cozy-llm --bin cozy-llama --features "$llama_features" -- \
        -C 'link-arg=-Wl,--disable-new-dtags' \
        -C 'link-arg=-Wl,-rpath,$ORIGIN' \
        -C 'link-arg=-Wl,-rpath,$ORIGIN/../lib/cozy/strassen'
    cp "$target/$out_subdir/cozy-llama" "$stage/strassen/cozy-llama"
    chmod 0755 "$stage/strassen/cozy-llama"
fi

if [ "$with_engine" = "1" ]; then
    cargo build --locked ${profile_flag:+$profile_flag} --jobs "$jobs" --package cozy
    cp "$target/$out_subdir/cozy" "$stage/cozy"
    chmod 0755 "$stage/cozy"
fi
REMOTE_BUILD

    say "fetching compiled artifacts from $machine (never modifying live binaries over SSH)"
    local pack_cmd
    pack_cmd=$(printf 'bash -s -- %q' "$remote_stage")
    "$cozy_bin" machine ssh "$machine" -- "$pack_cmd" <<'REMOTE_PACK' \
        | tar -xzf - -C "$staging"
set -euo pipefail
tar -C "$1" -czf - .
REMOTE_PACK
}

if ((remote_build)); then
    build_remote
else
    build_local
fi

update_args=(machine update "$machine" --strassen "$staging/strassen")
if ((with_engine)); then
    [[ -x "$staging/cozy" ]] || die "expected built cozy binary at $staging/cozy"
    update_args+=(--engine "$staging/cozy")
fi

say "hot-swapping $machine via: $cozy_bin ${update_args[*]}"
"$cozy_bin" "${update_args[@]}"
say "$machine updated at $(git rev-parse --short HEAD 2>/dev/null || echo unknown) in $((SECONDS - started))s"
