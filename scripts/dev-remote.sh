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
#   --remote-build    Alias: use keyless `--source` for owned dev rentals, or SSH with `--ssh`/`--release`
#   --with-engine     Also build and update the `cozy` Engine binary (triggers Engine restart)
#   --engine-only     Build just the remote `cozy` Engine binary (works on a CPU rental)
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
    sed -n '2,31p' "$root/scripts/dev-remote.sh" | sed 's/^# \{0,1\}//'
}

is_ssh_host() {
    [[ $1 == *@* || $1 == *:* ]]
}

# Resolve the checkout's full git commit SHA so remote SSH/source builds without `.git`
# still stamp `api::COMMIT` (`engine_commit`, `status.commit`, `+g<sha8>`) and `STRASSEN_GIT_SHA`.
resolve_local_commit() {
    local candidate
    for candidate in "${COZY_COMMIT:-}" "${COZY_GIT_SHA:-}"; do
        case "$candidate" in
            ""|[Uu][Nn][Kk][Nn][Oo][Ww][Nn]) ;;
            *) printf '%s\n' "$candidate"; return 0 ;;
        esac
    done
    candidate=$(git -C "$root" rev-parse HEAD 2>/dev/null || true)
    if [[ -z $candidate && -f $root/COZY_COMMIT ]]; then
        candidate=$(tr -d '[:space:]' < "$root/COZY_COMMIT" 2>/dev/null || true)
    fi
    case "$candidate" in
        ""|[Uu][Nn][Kk][Nn][Oo][Ww][Nn]) ;;
        *) printf '%s\n' "$candidate" ;;
    esac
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
    local had_nocasematch=0
    if shopt -q nocasematch; then
        had_nocasematch=1
    fi
    shopt -s nocasematch
    local entry rest part sensitive
    while IFS= read -r -d '' entry; do
        [[ -n "$entry" ]] || continue
        [[ -e "$entry" || -L "$entry" ]] || continue
        rest="${entry//\\//}"
        sensitive=0
        while :; do
            part="${rest%%/*}"
            case "$part" in
                .ssh|.aws|.env|*.env|.env.*|*.pem|*.key|credentials*|secrets*|id_rsa*|id_ed25519*)
                    sensitive=1
                    break
                    ;;
            esac
            [[ "$rest" == */* ]] || break
            rest="${rest#*/}"
        done
        ((sensitive)) || printf '%s\0' "$entry"
    done
    ((had_nocasematch)) || shopt -u nocasematch
}

# Sync tracked + non-ignored untracked workspace sources to `$remote_src` while preserving mtimes
# of unchanged files so incremental Cargo builds/tests stay fast (~20s). Also stamps
# `$remote_src/COZY_COMMIT` so remote compiles without `.git` always record the real commit SHA.
sync_remote_source() {
    local target=$1 remote_src=$2 remote_target=$3 remote_stage=$4
    local commit
    commit=$(resolve_local_commit)
    say "syncing checkout to $target:$remote_src over SSH"

    local use_rsync=0
    if command -v rsync >/dev/null 2>&1; then
        local prep_cmd prep_out
        prep_cmd=$(printf 'bash -c %q _ %q %q %q' \
            'set -euo pipefail
src="$1"; target="$2"; stage="$3"
mkdir -p "$src" "$target" "$stage"
rm -rf "$stage" && mkdir -p "$stage"
if command -v rsync >/dev/null 2>&1; then
    printf "COZY_HAS_RSYNC=1\n"
else
    printf "COZY_HAS_RSYNC=0\n"
fi' \
            "$remote_src" "$remote_target" "$remote_stage")
        prep_out=$(run_remote_ssh "$target" "$prep_cmd")
        if [[ "$prep_out" == *COZY_HAS_RSYNC=1* ]]; then
            use_rsync=1
        fi
    fi

    if ((use_rsync)); then
        local sync_ssh_host=""
        if [[ -n ${COZY_SSH_HOST:-} ]]; then
            sync_ssh_host="$COZY_SSH_HOST"
        elif is_ssh_host "$target"; then
            sync_ssh_host="$target"
        fi
        (
            sync_tmp="${TMPDIR:-/tmp}"
            [[ "$sync_tmp" == *[[:space:]]* ]] && sync_tmp="/tmp"
            sync_stage=$(mktemp -d "$sync_tmp/cozy-sync-local.XXXXXX")
            trap 'chmod -R u+w "$sync_stage" 2>/dev/null || true; rm -rf "$sync_stage"' EXIT
            mkdir -p "$sync_stage/tree"
            git ls-files -z --cached --others --exclude-standard \
                | filter_sync_files \
                | tar --null -T - -cf - \
                | tar -xf - -C "$sync_stage/tree"
            if [[ -n "$commit" ]]; then
                printf '%s' "$commit" > "$sync_stage/tree/COZY_COMMIT"
                chmod 0644 "$sync_stage/tree/COZY_COMMIT"
            fi
            cat > "$sync_stage/rsh.sh" <<'RSH_WRAPPER'
#!/usr/bin/env bash
shift
if [[ -n "${COZY_SYNC_SSH_HOST:-}" ]]; then
    exec ssh -o BatchMode=yes "$COZY_SYNC_SSH_HOST" "$@"
else
    exec "$COZY_SYNC_BIN" machine ssh "$COZY_SYNC_TARGET" -- "$@"
fi
RSH_WRAPPER
            chmod 0700 "$sync_stage/rsh.sh"
            # -rlpz is -a without --times/--owner/--group/--devices so unchanged remote files keep
            # their existing mtimes for incremental Cargo builds, while --checksum catches edits.
            COZY_SYNC_SSH_HOST="$sync_ssh_host" \
            COZY_SYNC_BIN="$cozy_bin" \
            COZY_SYNC_TARGET="$target" \
            rsync -rlpz --checksum --delete --stats \
                --exclude='target/' --exclude='node_modules/' --exclude='dist/' --exclude='.git/' \
                -e "$sync_stage/rsh.sh" \
                "$sync_stage/tree/" "remote:${remote_src}/" \
                | awk '
                    /^Number of (regular )?files transferred:/ {
                        sub(/^[^:]*:[[:space:]]*/, ""); sub(/[[:space:]].*$/, ""); gsub(/,/, ""); tx = $0
                    }
                    /^Number of deleted files:/ {
                        sub(/^[^:]*:[[:space:]]*/, ""); sub(/[[:space:]].*$/, ""); gsub(/,/, ""); del = $0
                    }
                    END { printf "synced source: %s updated, %s removed\n", (tx == "" ? "0" : tx), (del == "" ? "0" : del) }
                '
        )
        return 0
    fi

    local sync_cmd
    sync_cmd=$(printf 'bash -c %q _ %q %q %q %q' \
        'set -euo pipefail
src="$1"; target="$2"; stage="$3"; commit="$4"
mkdir -p "$src" "$target" "$stage"
rm -rf "$stage" && mkdir -p "$stage"
rm -rf "$src/crates"
tar -xf - -C "$src"
if [ -n "$commit" ]; then
    printf "%s" "$commit" > "$src/COZY_COMMIT"
fi' \
        "$remote_src" "$remote_target" "$remote_stage" "$commit")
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

    local commit
    commit=$(resolve_local_commit)
    say "running cargo $cargo_subcmd on $target: cargo $cargo_subcmd ${final_args[*]}"
    local remote_cmd
    remote_cmd=$(printf 'bash -s -- %q %q %q %q %q' "$remote_src" "$remote_target" "$cargo_subcmd" "${COZY_DEV_JOBS:-}" "$commit")
    for arg in "${final_args[@]}"; do
        remote_cmd+=" $(printf '%q' "$arg")"
    done
    run_remote_ssh "$target" "$remote_cmd" <<'REMOTE_TEST'
set -euo pipefail
src="$1"
target="$2"
subcmd="$3"
jobs_override="$4"
commit="$5"
shift 5

export PATH="$HOME/.cargo/bin:/usr/local/cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=1
if [ -n "$commit" ]; then
    export COZY_COMMIT="$commit"
    export COZY_GIT_SHA="$commit"
fi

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
# - Explicit `--source` forces keyless Engine control plane (debug profile).
# - Explicit `--ssh` or an SSH host (`user@host` / `COZY_SSH_HOST`) uses SSH transport.
# - Explicit `--local` compiles on this workstation.
# - `auto` defaults to keyless `--source` for owned dev rentals when compatible, and falls back
#   automatically to SSH when Engine is down/unreachable, lacks `remote_build`, or when `--release`
#   is requested.
if [[ $transport == source ]]; then
    [[ ${profile:-debug} == debug ]] || die "keyless --source builds use the incremental debug profile (use --ssh or --local for --release)"
    profile=debug
elif [[ $transport == auto ]]; then
    if [[ -n ${COZY_SSH_HOST:-} ]] || is_ssh_host "$machine"; then
        transport=ssh
    elif [[ $profile == release ]]; then
        transport=ssh
    fi
fi

if [[ $mode == watch ]]; then
    command -v watchexec >/dev/null 2>&1 || die "--watch requires watchexec on PATH"
    watch_args=(
        --watch Cargo.toml
        --watch Cargo.lock
        --watch rust-toolchain.toml
        --watch .cargo
        --watch crates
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
    say "watching checkout for $machine (Ctrl-C to stop)"
    exec watchexec --debounce 500ms --on-busy-update queue --shell none \
        "${watch_args[@]}" \
        --ignore '**/target/**' --ignore '**/node_modules/**' --ignore '**/dist/**' \
        --ignore '**/__pycache__/**' --ignore '**/*.pyc' \
        -- "${replay[@]}"
fi

run_keyless_source_update() {
    local args=(machine update "$machine" --source "$root" --engine "$root")
    say "updating $machine via keyless Engine control plane: $cozy_bin ${args[*]}"
    exec "$cozy_bin" "${args[@]}"
}

# Check whether an owned rental is reachable and advertises `remote_build` for keyless `--source`.
rental_supports_source() {
    local out
    out=$("$cozy_bin" --json machine show "$machine" 2>/dev/null) || return 1
    jq -se '
        def truthy: . != null and . != false and . != 0 and . != "" and . != [] and . != {};
        length > 0 and (
            .[-1] |
            type == "object" and
            .kind == "rental" and
            .state == "ready" and
            ((.unreachable | truthy) | not) and
            ((.status // {}) |
                type == "object" and
                (.dev | truthy) and
                (((.capabilities // []) | (type == "array" and any(. == "remote_build"))) or (.remote_build | truthy)) and
                .phase == "ready"
            )
        )
    ' >/dev/null 2>&1 <<<"$out" || return 1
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

    local profile_flag=() feature_flag=() out_subdir=debug
    if [[ $profile == release ]]; then
        profile_flag=(--release)
        if [[ -z "${COZY_KERNEL_PINS_FILE:-}" ]]; then
            feature_flag=(--features dev-unpinned-kernels)
        fi
        out_subdir=release
    fi
    local jobs="${COZY_DEV_JOBS:-4}"

    local commit
    commit=$(resolve_local_commit)
    if [[ -n $commit ]]; then
        export COZY_COMMIT="$commit"
        export COZY_GIT_SHA="$commit"
    fi

    say "building unified cozy binary with embedded runtime ($profile) locally from $root"
    local host_target
    host_target=$(rustc -vV | sed -n 's/^host: //p')
    if [[ -f scripts/prepare-securefs.sh ]]; then
        export COZY_SECUREFS_ARCHIVE
        COZY_SECUREFS_ARCHIVE=$(bash scripts/prepare-securefs.sh \
            --target "$host_target" --out-dir "$CARGO_TARGET_DIR/vault-helper")
        export COZY_SECUREFS_REQUIRED=1
    fi
    cargo build --locked "${profile_flag[@]}" "${feature_flag[@]}" --jobs "$jobs" --package cozy --bin cozy
    cp "$CARGO_TARGET_DIR/$out_subdir/cozy" "$staging/cozy"
    chmod 0755 "$staging/cozy"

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

    local commit
    commit=$(resolve_local_commit)
    say "compiling on $machine ($profile, engine_only=$engine_only, with_engine=$with_engine)"
    local build_cmd
    build_cmd=$(printf 'bash -s -- %q %q %q %q %q %q %q %q' \
        "$remote_src" "$remote_target" "$remote_stage" "$out_subdir" "$profile_flag" "$with_engine" "$engine_only" "$commit")
    run_remote_ssh "$machine" "$build_cmd" <<'REMOTE_BUILD'
set -euo pipefail
src="$1"
target="$2"
stage="$3"
out_subdir="$4"
profile_flag="$5"
with_engine="$6"
engine_only="$7"
commit="$8"

export PATH="$HOME/.cargo/bin:/usr/local/cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=1
if [ -n "$commit" ]; then
    export COZY_COMMIT="$commit"
    export COZY_GIT_SHA="$commit"
fi

command -v cargo >/dev/null 2>&1 || {
    echo "remote pod has no cargo on PATH; install rustup first" >&2
    exit 1
}

cd "$src"
jobs="$(nproc 2>/dev/null || echo 4)"

if [ -f scripts/prepare-securefs.sh ]; then
    host_target=$(rustc -vV | sed -n 's/^host: //p')
    COZY_SECUREFS_ARCHIVE=$(bash scripts/prepare-securefs.sh \
        --target "$host_target" --out-dir "$target/vault-helper")
    export COZY_SECUREFS_ARCHIVE COZY_SECUREFS_REQUIRED=1
fi
extra_features=""
if [ -n "$profile_flag" ] && [ -z "${COZY_KERNEL_PINS_FILE:-}" ]; then
    extra_features="--features dev-unpinned-kernels"
fi
cargo build --locked ${profile_flag:+$profile_flag} ${extra_features:+$extra_features} --jobs "$jobs" --package cozy --bin cozy
cp "$target/$out_subdir/cozy" "$stage/cozy"
chmod 0755 "$stage/cozy"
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

[[ -x "$staging/cozy" ]] || die "expected built cozy binary at $staging/cozy"
update_args=(machine update "$machine" --engine "$staging/cozy")

say "hot-swapping $machine via: $cozy_bin ${update_args[*]}"
if ! "$cozy_bin" "${update_args[@]}"; then
    die "control-plane hot-swap failed for $machine (if Engine is down/crashed, built binaries remain on the pod under ${COZY_REMOTE_BUILD_DIR:-/tmp/cozy-dev-remote}/stage for SSH recovery)"
fi
say "$machine updated at $(git rev-parse --short HEAD 2>/dev/null || echo unknown) in $((SECONDS - started))s"
