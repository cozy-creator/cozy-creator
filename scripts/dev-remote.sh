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
#   --remote-build    Dev-only. Send the checkout to an owned dev rental and compile
#                     with its Cargo cache through Cozy (no SSH, incremental dev profile).
#   --engine-only     Build just the remote Engine (also works on a CPU rental)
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
    sed -n '2,22p' "$root/scripts/dev-remote.sh" | sed 's/^# \{0,1\}//'
}

machine=
mode=once
with_engine=0
with_llama=0
remote_build=0
engine_only=0
profile=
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
        --engine-only)
            with_engine=1
            engine_only=1
            remote_build=1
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

if ((remote_build)); then
    ((with_llama == 0)) || die "--with-llama is only available with a local build"
    [[ ${profile:-debug} == debug ]] || die "native remote builds use the incremental debug profile"
    profile=debug
fi
profile=${profile:-release}

if [[ $mode == watch ]]; then
    command -v watchexec >/dev/null 2>&1 || die "--watch requires watchexec on PATH"
    # Engine includes the runtime, so an engine-only build needs model edits too.
    watch_args=(--watch Cargo.toml --watch Cargo.lock --watch rust-toolchain.toml
                --watch crates --watch vendor)
    replay=("$root/scripts/dev-remote.sh" "$machine" --once "--$profile" --cozy "$cozy_bin")
    ((with_engine)) && replay+=(--with-engine)
    ((with_llama)) && replay+=(--with-llama)
    ((remote_build)) && replay+=(--remote-build)
    ((engine_only)) && replay+=(--engine-only)
    say "watching checkout for $machine (Ctrl-C to stop)"
    exec watchexec --debounce 500ms --on-busy-update queue --shell none \
        "${watch_args[@]}" \
        --ignore '**/target/**' --ignore '**/node_modules/**' --ignore '**/dist/**' \
        --ignore '**/__pycache__/**' --ignore '**/*.pyc' \
        -- "${replay[@]}"
fi

if ((remote_build)); then
    args=(machine update "$machine" --remote-build)
    ((engine_only)) || args+=(--strassen "$root")
    ((with_engine)) && args+=(--engine "$root")
    exec "$cozy_bin" "${args[@]}"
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

build_local

update_args=(machine update "$machine" --strassen "$staging/strassen")
if ((with_engine)); then
    [[ -x "$staging/cozy" ]] || die "expected built cozy binary at $staging/cozy"
    update_args+=(--engine "$staging/cozy")
fi

say "hot-swapping $machine via: $cozy_bin ${update_args[*]}"
"$cozy_bin" "${update_args[@]}"
say "$machine updated at $(git rev-parse --short HEAD 2>/dev/null || echo unknown) in $((SECONDS - started))s"
