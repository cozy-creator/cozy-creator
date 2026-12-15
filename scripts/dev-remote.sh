#!/usr/bin/env bash
# Fast live development loop for an already-running remote GPU/CPU machine (zero pod restart for
# Strassen runtime changes). Supports three build/push transports plus remote `cargo test`/`clippy`:
#   1. Keyless Engine control plane (`--source`, default for owned dev rentals): packs a reviewed
#      source snapshot and builds incrementally on the rental via `cozy machine update --source .`
#      with atomic hot-swap and automatic rollback on healthcheck failure.
#   2. SSH escape hatch (`--ssh`, or automatic fallback when an SSH host is given or Engine is
#      down/unreachable/pre-source-build): syncs dirty source over SSH to a warm `CARGO_TARGET_DIR`,
#      compiles on the pod's CPUs, and hot-swaps via `cozy machine update`.
#   3. Local build (`--local`): compiles on this workstation and pushes via `cozy machine update`.
#   4. Remote test runner (`scripts/dev-remote.sh test <machine> [cargo args...]`): syncs the dirty
#      source tree (preserving unchanged mtimes) and runs `cargo test` or `cargo clippy` on the
#      pod's warm `CARGO_TARGET_DIR` without touching laptop RAM.
#
# Usage:
#   scripts/dev-remote.sh <machine|user@host> [options]
#   scripts/dev-remote.sh test <machine|user@host> [--clippy] [--ssh] [--cozy <BIN>] [--] [cargo args...]
#
# Options:
#   --once            Build and push once (default)
#   --watch           Watch checkout crates with watchexec and hot-swap on edit
#   --source          Force keyless Engine control-plane source build (`cozy machine update --source`)
#   --ssh             Explicit SSH transport escape hatch (via `cozy machine ssh` or direct `ssh`)
#   --local           Compile locally on this workstation and push artifacts via `cozy machine update`
#   --remote-build    Alias: use keyless `--source` for owned dev rentals, or SSH with `--ssh`/`--release`/`--with-llama`
#   --with-engine     Also build and update the `cozy` Engine binary (triggers Engine restart)
#   --engine-only     Build just the remote `cozy` Engine binary (works on a CPU rental)
#   --with-llama      Also build and push `cozy-llama` and `libvarena.so` (uses `--ssh` or `--local`)
#   --debug           Build debug profile (CARGO_PROFILE_DEV_DEBUG=0) for faster link cycles
#   --release         Build release profile (uses `--ssh` or `--local`)
#   --cozy <BIN>      Path to `cozy` CLI binary (default: cozy on PATH)
#   -h, --help        Show this help
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$HOME/.cozy/bin:$PATH"
cd "$root"

say() { printf '%s %s\n' "$(date -Is)" "$*"; }
die() { printf '%s dev-remote: %s\n' "$(date -Is)" "$*" >&2; exit 1; }

usage() {
    sed -n '2,32p' "$root/scripts/dev-remote.sh" | sed 's/^# \{0,1\}//'
}

is_ssh_host() {
    [[ $1 == *@* || $1 == *:* ]]
}

# Run a remote command over either direct `ssh` (when COZY_SSH_HOST is set or target is user@host)
# or `cozy machine ssh <machine>`.
run_remote_ssh() {
    local target=$1
    shift
    if [[ -n ${COZY_SSH_HOST:-} ]]; then
        ssh -o BatchMode=yes "$COZY_SSH_HOST" "$@"
    elif is_ssh_host "$target"; then
        ssh -o BatchMode=yes "$target" "$@"
    else
        "$cozy_bin" machine ssh "$target" -- "$@"
    fi
}

# Filter NUL-delimited `git ls-files` paths before piping into `tar`:
# - skip unstaged deletions (paths absent from the worktree so `tar` never aborts), and
# - exclude sensitive local credential filenames so secrets never leave the workstation over SSH.
filter_sync_files() {
    python3 -c '
import os
import sys

def is_sensitive(path: str) -> bool:
    for part in path.replace("\\", "/").split("/"):
        low = part.lower()
        if low in (".ssh", ".aws", ".env") or low.endswith(".env") or low.startswith(".env."):
            return True
        if low.endswith((".pem", ".key")):
            return True
        if low.startswith(("credentials", "secrets", "id_rsa", "id_ed25519")):
            return True
    return False

raw = sys.stdin.buffer.read()
out = bytearray()
for entry in raw.split(b"\0"):
    if not entry:
        continue
    if not os.path.lexists(entry):
        continue
    text = entry.decode("utf-8", errors="surrogateescape")
    if is_sensitive(text):
        continue
    out.extend(entry)
    out.append(0)
sys.stdout.buffer.write(out)
'
}

# Sync tracked + non-ignored untracked workspace sources to `$remote_src` while preserving mtimes
# of unchanged files so incremental Cargo builds/tests stay fast (~20s).
sync_remote_source() {
    local target=$1 remote_src=$2 remote_target=$3 remote_stage=$4
    say "syncing checkout to $target:$remote_src over SSH"
    local sync_cmd
    sync_cmd=$(printf 'bash -c %q _ %q %q %q' \
        'set -euo pipefail
src="$1"; target="$2"; stage="$3"
mkdir -p "$src" "$target" "$stage"
rm -rf "$stage" && mkdir -p "$stage"
if command -v python3 >/dev/null 2>&1; then
    incoming=$(mktemp -d "${TMPDIR:-/tmp}/cozy-sync.XXXXXX")
    trap '\''rm -rf "$incoming"'\'' EXIT
    tar -xf - -C "$incoming"
    python3 - "$incoming" "$src" <<'\''PY'\''
import os, shutil, sys
from pathlib import Path
inc, dst = Path(sys.argv[1]), Path(sys.argv[2])
seen = set()
written = 0
for dirpath, _, filenames in os.walk(inc):
    rel_dir = Path(dirpath).relative_to(inc)
    for name in filenames:
        rel = rel_dir / name
        rel_s = rel.as_posix()
        seen.add(rel_s)
        s = inc / rel
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_symlink():
            target_link = os.readlink(s)
            if not (d.is_symlink() and os.readlink(d) == target_link):
                if d.exists() or d.is_symlink():
                    d.unlink()
                os.symlink(target_link, d)
                written += 1
            continue
        data = s.read_bytes()
        mode = s.stat().st_mode & 0o777
        if d.is_file() and not d.is_symlink():
            st = d.stat()
            if st.st_size == len(data) and (st.st_mode & 0o777) == mode and d.read_bytes() == data:
                continue
        if d.is_symlink() or d.exists():
            d.unlink()
        d.write_bytes(data)
        os.chmod(d, mode)
        written += 1
removed = 0
for tree in ("crates", "vendor", "scripts", "e2e", "web"):
    base = dst / tree
    if not base.is_dir():
        continue
    for dirpath, dirnames, filenames in os.walk(base, topdown=False):
        rel_dir = Path(dirpath).relative_to(dst)
        if any(part in ("target", "node_modules", "dist", ".git") for part in rel_dir.parts):
            continue
        for name in filenames:
            rel = rel_dir / name
            if rel.as_posix() not in seen:
                (dst / rel).unlink()
                removed += 1
print(f"synced source: {written} updated, {removed} removed", flush=True)
PY
else
    rm -rf "$src/crates"
    tar -xf - -C "$src"
fi' \
        "$remote_src" "$remote_target" "$remote_stage")
    git ls-files -z --cached --others --exclude-standard \
        | filter_sync_files \
        | tar --null -T - -cf - \
        | run_remote_ssh "$target" "$sync_cmd"
}

run_remote_test_subcommand() {
    local target=
    local cargo_subcmd=test
    local cargo_args=()
    local passthrough=0

    while (($#)); do
        if ((passthrough)); then
            cargo_args+=("$1")
            shift
            continue
        fi
        case "$1" in
            -h|--help)
                if [[ -z $target ]]; then
                    usage
                    exit 0
                fi
                cargo_args+=("$1")
                ;;
            --clippy)
                cargo_subcmd=clippy
                ;;
            --ssh)
                if (($# > 1)) && is_ssh_host "$2"; then
                    shift
                    export COZY_SSH_HOST="$1"
                fi
                ;;
            --cozy)
                shift
                (($#)) || die "--cozy requires a binary path"
                cozy_bin=$1
                ;;
            --)
                cargo_args+=("--")
                passthrough=1
                ;;
            *)
                if [[ -z $target && $1 != -* ]]; then
                    target=$1
                else
                    cargo_args+=("$1")
                fi
                ;;
        esac
        shift
    done

    [[ -n $target ]] || { usage >&2; exit 2; }
    if [[ -z ${COZY_SSH_HOST:-} ]] && ! is_ssh_host "$target"; then
        command -v "$cozy_bin" >/dev/null 2>&1 || die "cannot find '$cozy_bin' on PATH (pass --cozy <path>)"
    fi

    local started=$SECONDS
    local remote_root="${COZY_REMOTE_BUILD_DIR:-/tmp/cozy-dev-remote}"
    local remote_src="$remote_root/src"
    local remote_target="$remote_root/target"
    local remote_stage="$remote_root/stage"

    sync_remote_source "$target" "$remote_src" "$remote_target" "$remote_stage"

    if ((${#cargo_args[@]} == 0)); then
        if [[ $cargo_subcmd == clippy ]]; then
            cargo_args=(--workspace --all-targets)
        else
            cargo_args=(-p api -p platform -p engine --lib --tests)
        fi
    fi

    local has_locked=0
    local arg
    for arg in "${cargo_args[@]}"; do
        if [[ $arg == -- ]]; then
            break
        fi
        if [[ $arg == --locked || $arg == --offline ]]; then
            has_locked=1
            break
        fi
    done
    local final_args=()
    if ((!has_locked)); then
        final_args+=(--locked)
    fi
    final_args+=("${cargo_args[@]}")

    say "running cargo $cargo_subcmd on $target: cargo $cargo_subcmd ${final_args[*]}"
    local remote_cmd
    remote_cmd=$(printf 'bash -s -- %q %q %q %q' "$remote_src" "$remote_target" "$cargo_subcmd" "${COZY_DEV_JOBS:-}")
    for arg in "${final_args[@]}"; do
        remote_cmd+=" $(printf '%q' "$arg")"
    done
    run_remote_ssh "$target" "$remote_cmd" <<'REMOTE_TEST'
set -euo pipefail
src="$1"
target="$2"
subcmd="$3"
jobs_override="$4"
shift 4

export PATH="$HOME/.cargo/bin:/usr/local/cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=1

command -v cargo >/dev/null 2>&1 || {
    echo "remote pod has no cargo on PATH; install rustup first" >&2
    exit 1
}

cd "$src"
jobs="${jobs_override:-$(nproc 2>/dev/null || echo 4)}"
exec cargo "$subcmd" --jobs "$jobs" "$@"
REMOTE_TEST
    say "remote cargo $cargo_subcmd on $target passed in $((SECONDS - started))s"
}

cozy_bin="${COZY_BIN:-cozy}"
if (($#)) && [[ $1 == test ]]; then
    shift
    run_remote_test_subcommand "$@"
    exit 0
fi

machine=
mode=once
transport=auto
with_engine=0
engine_only=0
with_llama=0
remote_build_flag=0
profile=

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
        --source)
            transport=source
            ;;
        --ssh)
            transport=ssh
            if (($# > 1)) && is_ssh_host "$2"; then
                shift
                export COZY_SSH_HOST="$1"
            fi
            ;;
        --local)
            transport=local
            ;;
        --with-engine)
            with_engine=1
            ;;
        --engine-only)
            with_engine=1
            engine_only=1
            ;;
        --with-llama)
            with_llama=1
            ;;
        --remote-build)
            remote_build_flag=1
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
if [[ $transport != ssh ]] || { [[ -z ${COZY_SSH_HOST:-} ]] && ! is_ssh_host "$machine"; }; then
    command -v "$cozy_bin" >/dev/null 2>&1 || die "cannot find '$cozy_bin' on PATH (pass --cozy <path>)"
fi

# Resolve transport selection cleanly:
# - Explicit `--source` forces keyless Engine control plane (debug profile, no llama).
# - Explicit `--ssh` or an SSH host (`user@host` / `COZY_SSH_HOST`) uses SSH transport.
# - Explicit `--local` compiles on this workstation.
# - `auto` defaults to keyless `--source` for owned dev rentals when compatible, and falls back
#   automatically to SSH when Engine is down/unreachable, lacks `remote_build`, or when `--release`
#   or `--with-llama` is requested.
if [[ $transport == source ]]; then
    ((with_llama == 0)) || die "--with-llama requires --ssh or --local (keyless --source builds cozy and cozy-runtime)"
    [[ ${profile:-debug} == debug ]] || die "keyless --source builds use the incremental debug profile (use --ssh or --local for --release)"
    profile=debug
elif [[ $transport == auto ]]; then
    if [[ -n ${COZY_SSH_HOST:-} ]] || is_ssh_host "$machine"; then
        transport=ssh
    elif ((with_llama)) || [[ $profile == release ]]; then
        transport=ssh
    fi
fi

if [[ $mode == watch ]]; then
    command -v watchexec >/dev/null 2>&1 || die "--watch requires watchexec on PATH"
    watch_args=(
        --watch Cargo.toml
        --watch Cargo.lock
        --watch rust-toolchain.toml
        --watch crates
        --watch vendor
    )
    replay=("$root/scripts/dev-remote.sh" "$machine" --once --cozy "$cozy_bin")
    [[ -n $profile ]] && replay+=("--$profile")
    case "$transport" in
        source) replay+=(--source) ;;
        ssh)    replay+=(--ssh) ;;
        local)  replay+=(--local) ;;
    esac
    ((remote_build_flag)) && replay+=(--remote-build)
    ((with_engine)) && replay+=(--with-engine)
    ((engine_only)) && replay+=(--engine-only)
    ((with_llama)) && replay+=(--with-llama)
    say "watching checkout for $machine (Ctrl-C to stop)"
    exec watchexec --debounce 500ms --on-busy-update queue --shell none \
        "${watch_args[@]}" \
        --ignore '**/target/**' --ignore '**/node_modules/**' --ignore '**/dist/**' \
        --ignore '**/__pycache__/**' --ignore '**/*.pyc' \
        -- "${replay[@]}"
fi

run_keyless_source_update() {
    local args=(machine update "$machine" --source "$root")
    if ((engine_only)); then
        args+=(--engine "$root")
    elif ((with_engine == 0)); then
        args+=(--strassen "$root")
    fi
    say "updating $machine via keyless Engine control plane: $cozy_bin ${args[*]}"
    exec "$cozy_bin" "${args[@]}"
}

# Check whether an owned rental is reachable and advertises `remote_build` for keyless `--source`.
rental_supports_source() {
    local out
    out=$("$cozy_bin" --json machine show "$machine" 2>/dev/null) || return 1
    python3 -c '
import json, sys
lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
if not lines:
    sys.exit(1)
doc = json.loads(lines[-1])
status = doc.get("status") or {}
ok = (
    doc.get("kind") == "rental"
    and doc.get("state") == "ready"
    and not doc.get("unreachable")
    and bool(status.get("dev"))
    and ("remote_build" in (status.get("capabilities") or []) or bool(status.get("remote_build")))
    and status.get("phase") == "ready"
)
sys.exit(0 if ok else 1)
' <<<"$out"
}

if [[ $transport == source ]]; then
    run_keyless_source_update
elif [[ $transport == auto ]]; then
    if rental_supports_source; then
        run_keyless_source_update
    fi
    say "$machine is not ready for keyless --source (Engine unreachable, down, or pre-source-build); falling back to SSH transport"
    transport=ssh
fi

profile=${profile:-release}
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

    if ((!engine_only)); then
        say "building cozy-runtime ($profile) locally from $root"
        cargo build --locked "${profile_flag[@]}" --jobs "$jobs" \
            -p cozy-runtime --bin cozy-runtime "${runtime_features[@]}"

        mkdir -p "$staging/strassen"
        cp "$CARGO_TARGET_DIR/$out_subdir/cozy-runtime" "$staging/strassen/cozy-runtime"
        chmod 0755 "$staging/strassen/cozy-runtime"
    fi

    if ((with_llama)); then
        say "building libvarena.so and cozy-llama ($profile) locally"
        mkdir -p "$staging/strassen"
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

build_remote_ssh() {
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

    sync_remote_source "$machine" "$remote_src" "$remote_target" "$remote_stage"

    say "compiling on $machine ($profile, engine_only=$engine_only, with_llama=$with_llama, with_engine=$with_engine)"
    local build_cmd
    build_cmd=$(printf 'bash -s -- %q %q %q %q %q %q %q %q' \
        "$remote_src" "$remote_target" "$remote_stage" "$out_subdir" "$profile_flag" "$with_llama" "$with_engine" "$engine_only")
    run_remote_ssh "$machine" "$build_cmd" <<'REMOTE_BUILD'
set -euo pipefail
src="$1"
target="$2"
stage="$3"
out_subdir="$4"
profile_flag="$5"
with_llama="$6"
with_engine="$7"
engine_only="$8"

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

if [ "$engine_only" != "1" ]; then
    mkdir -p "$stage/strassen"
    cargo build --locked ${profile_flag:+$profile_flag} --jobs "$jobs" \
        -p cozy-runtime --bin cozy-runtime --features cuda
    cp "$target/$out_subdir/cozy-runtime" "$stage/strassen/cozy-runtime"
    chmod 0755 "$stage/strassen/cozy-runtime"
fi

if [ "$with_llama" = "1" ]; then
    mkdir -p "$stage/strassen"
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
    if [ -f scripts/prepare-securefs.py ] && command -v python3 >/dev/null 2>&1; then
        host_target=$(rustc -vV | sed -n 's/^host: //p')
        COZY_SECUREFS_ARCHIVE=$(python3 scripts/prepare-securefs.py \
            --target "$host_target" --out-dir "$target/vault-helper")
        export COZY_SECUREFS_ARCHIVE COZY_SECUREFS_REQUIRED=1
    fi
    cargo build --locked ${profile_flag:+$profile_flag} --jobs "$jobs" --package cozy
    cp "$target/$out_subdir/cozy" "$stage/cozy"
    chmod 0755 "$stage/cozy"
fi
REMOTE_BUILD

    say "fetching compiled artifacts from $machine (never modifying live binaries over SSH)"
    local pack_cmd
    pack_cmd=$(printf 'bash -s -- %q' "$remote_stage")
    run_remote_ssh "$machine" "$pack_cmd" <<'REMOTE_PACK' \
        | tar -xzf - -C "$staging"
set -euo pipefail
tar -C "$1" -czf - .
REMOTE_PACK
}

if [[ $transport == ssh ]]; then
    build_remote_ssh
else
    build_local
fi

if is_ssh_host "$machine"; then
    say "compiled artifacts remain on $machine under ${COZY_REMOTE_BUILD_DIR:-/tmp/cozy-dev-remote}/stage (direct SSH host '$machine' has no Cozy machine name for control-plane hot-swap; pass a Cozy rental name with COZY_SSH_HOST=$machine to hot-swap automatically)"
    exit 0
fi

update_args=(machine update "$machine")
if ((!engine_only)); then
    update_args+=(--strassen "$staging/strassen")
fi
if ((with_engine)); then
    [[ -x "$staging/cozy" ]] || die "expected built cozy binary at $staging/cozy"
    update_args+=(--engine "$staging/cozy")
fi

say "hot-swapping $machine via: $cozy_bin ${update_args[*]}"
if ! "$cozy_bin" "${update_args[@]}"; then
    die "control-plane hot-swap failed for $machine (if Engine is down/crashed, built binaries remain on the pod under ${COZY_REMOTE_BUILD_DIR:-/tmp/cozy-dev-remote}/stage for SSH recovery)"
fi
say "$machine updated at $(git rev-parse --short HEAD 2>/dev/null || echo unknown) in $((SECONDS - started))s"
