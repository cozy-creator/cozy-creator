#!/usr/bin/env bash
# Keep the local Cozy on this checkout's RC branch (cl-1029): follow the branch's head, install its newest build, restart Calcifer
# once it is idle, and say when local's engine (which Calcifer moves to the installed cozy once this computer is at rest) runs
# it too. The builds are GitHub's (rc-dev.yaml); only a checkout with edits of its own under crates/ is compiled here (cl-1593).
# Requires watchexec, pnpm, jq, curl, and the pinned Rust toolchain.
# When Calcifer serves the page from the checkout's Vite (`dev = true` and `[calcifer] development_web`), an edit under web/ is on
# screen at once, builds nothing and restarts nothing.
# Run with --once to compile and install this checkout, --update to do what it calls for now, --follow for the follower alone. The
# default follows and watches until stopped.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export CARGO_TARGET_DIR="${COZY_DEV_TARGET_DIR:-$root/target/dev-local}"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=1
mkdir -p "$CARGO_TARGET_DIR"
cd "$root"

say() { printf '%s %s\n' "$(date -Is)" "$*"; }

# True when Calcifer serves the page from Vite: it reads these two keys of ~/.cozy/config.toml at its start, as this does at its own
# (crates/calcifer/src/serve.rs). After changing them, restart Calcifer and this.
vite() {
    local cfg="${1:-$HOME/.cozy/config.toml}"
    [[ -r "$cfg" ]] || return 1
    awk '
      function trim(s) {
        sub(/^[ \t]+/, "", s)
        sub(/[ \t]+$/, "", s)
        return s
      }
      function strip_comment(s,    i, ch, in_dq, in_sq, esc) {
        in_dq = 0; in_sq = 0; esc = 0
        for (i = 1; i <= length(s); i++) {
          ch = substr(s, i, 1)
          if (in_dq) {
            if (esc) { esc = 0 }
            else if (ch == "\\") { esc = 1 }
            else if (ch == "\"") { in_dq = 0 }
          } else if (in_sq) {
            if (ch == "\047") { in_sq = 0 }
          } else {
            if (ch == "\"") { in_dq = 1 }
            else if (ch == "\047") { in_sq = 1 }
            else if (ch == "#") { return substr(s, 1, i - 1) }
          }
        }
        return s
      }
      function non_empty_string_val(v) {
        if (v ~ /^"([^"\\]|\\.)*"$/) {
          return length(v) > 2
        }
        if (v ~ /^\047[^\047]*\047$/) {
          return length(v) > 2
        }
        return 0
      }
      BEGIN { section = ""; dev = 0; dev_web = 0 }
      {
        sub(/\r$/, "")
        line = trim(strip_comment($0))
        if (line == "") next
        if (line ~ /^\[\[.*\]\]$/) {
          section = "__array__"
          next
        }
        if (line ~ /^\[[^\[\]]+\]$/) {
          section = trim(substr(line, 2, length(line) - 2))
          next
        }
        eq = index(line, "=")
        if (eq == 0) next
        key = trim(substr(line, 1, eq - 1))
        val = trim(substr(line, eq + 1))
        if (section == "" && key == "dev") {
          dev = (val == "true") ? 1 : 0
        } else if ((section == "calcifer" && key == "development_web") || (section == "" && key == "calcifer.development_web")) {
          dev_web = non_empty_string_val(val)
        }
      }
      END { exit (dev && dev_web) ? 0 : 1 }
    ' "$cfg"
}

sources=(crates Cargo.toml Cargo.lock rust-toolchain.toml)
vite || sources+=(web)
# What this checkout is compiled from that its RC doesn't have, by file: edits, committed or not. None: GitHub's builds serve it.
# A merge by hand writes the files first, then the index and HEAD: until it's done they'd all look like edits.
edits() {
    local branch lock
    lock=$(git rev-parse --git-path index.lock)
    # A lock that a killed git left holds nothing up.
    while [[ -e $lock ]] && pgrep -x git > /dev/null; do sleep 0.2; done
    branch=$(git symbolic-ref --short -q HEAD) && [[ $branch == rc/* ]] && git rev-parse -q --verify "origin/$branch" > /dev/null \
        || { printf '%s\n' "a checkout that isn't on an RC's branch"; return; }
    git diff --quiet "origin/$branch" -- "${sources[@]}" \
        || git diff --name-only "$(git merge-base HEAD "origin/$branch")" -- "${sources[@]}" || return
    git ls-files --others --exclude-standard -- "${sources[@]}"
}
# The commit of GitHub's newest finished build of this RC: follow_once fetches the tag that rc-dev.yaml moves to it.
published() { git rev-parse -q --verify "refs/cozy/rc-$(git symbolic-ref --short -q HEAD | sed 's#^rc/##')^{commit}"; }

# One look at the branch's head (git can't tell us it moved: one fetch a minute): true when the checkout fast-forwarded to it.
# Only on an rc/* branch, never past a local commit; uncommitted edits come along. Merges in quick succession land as one: it
# waits for the branch to hold still for COZY_DEV_FOLLOW_SETTLE_S, then takes the newest head. A release renames the RC
# (rc/0.25.0 -> rc/0.26.0): it follows the newest rc/X.Y.Z that contains its commit.
skipped=
skip() { [[ $1 == "$skipped" ]] || say "follow: $1"; skipped=$1; return 1; }
# Carried edits go back on the commit the follow started from; if they can't, they stay in $carried and it says so.
put_back() {
    if ! { git reset -q --keep "$was" && git apply "$carried"; }; then
        say "follow: uncommitted edits in ${overlap[*]} couldn't go back; they are in $carried (git apply -3 it)"; return 1
    fi
    rm -f "$carried"
}
follow_once() {
    local branch head heads next newest was carried overlap=()
    carried=$(git rev-parse --path-format=absolute --git-path cozy-dev-local-carried.patch)
    [[ ! -e $carried ]] \
        || { skip "uncommitted edits from a follow cut short are in $carried: git apply -3 it, then delete it"; return 1; }
    branch=$(git symbolic-ref --short -q HEAD) || { skip "not on a branch"; return 1; }
    [[ $branch == rc/* ]] || { skip "on $branch, not an rc/* branch"; return 1; }
    if ! git fetch -q origin "$branch" "+refs/tags/rc-${branch#rc/}*:refs/cozy/rc-${branch#rc/}*" 2> /dev/null; then
        heads=$(git ls-remote --heads origin 'rc/*' 2> /dev/null) || { skip "origin can't be reached; cozy stays as it is"; return 1; }
        newest=$(sed -n 's#.*refs/heads/\(rc/[0-9]*\.[0-9]*\.[0-9]*\)$#\1#p' <<< "$heads" | sort -V | tail -1)
        [[ -n $newest && $newest != "$branch" ]] && git fetch -q origin "$newest" && git merge-base --is-ancestor HEAD "origin/$newest" \
            || { skip "origin has no $branch, and no newer RC holds this commit"; return 1; }
        git branch -m "$branch" "$newest" && git branch -q -u "origin/$newest" || return 1
        say "follow: $branch was released; following $newest"
        branch=$newest
    fi
    head=$(git rev-parse "origin/$branch")
    [[ $head != "$(git rev-parse HEAD)" ]] || { skipped=; return 1; }
    git merge-base --is-ancestor HEAD "$head" || { skip "the checkout has commits origin/$branch lacks"; return 1; }
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        sleep "${COZY_DEV_FOLLOW_SETTLE_S:-30}"
        git fetch -q origin "$branch" 2> /dev/null || break
        next=$(git rev-parse "origin/$branch")
        [[ $next != "$head" ]] || break
        head=$next
    done
    # Never under a build reading the tree.
    exec 7>"$CARGO_TARGET_DIR/build.lock"
    flock 7
    was=$(git rev-parse --short HEAD)
    # Uncommitted edits, staged or not, in files the branch changed are carried over three-way (as `git stash` would, without the
    # shared stash): one already merged applies as nothing; one that conflicts leaves the checkout as it was and names the files.
    # Until they are back they wait in $carried, which a follow cut short leaves for the next to name.
    mapfile -t overlap < <(git diff --name-only HEAD "$head" | grep -Fxf <(git diff --name-only HEAD) || true)
    if ((${#overlap[@]})); then
        git diff --binary HEAD -- "${overlap[@]}" > "$carried" \
            || { rm -f "$carried"; exec 7>&-; skip "couldn't save the edits in ${overlap[*]}"; return 1; }
        git restore -q --source=HEAD --staged --worktree -- "${overlap[@]}" \
            || { put_back; exec 7>&-; skip "couldn't set aside the edits in ${overlap[*]}"; return 1; }
    fi
    if ! git merge -q --ff-only "$head"; then
        ((${#overlap[@]})) && put_back
        exec 7>&-; skip "couldn't fast-forward to origin/$branch (git says why above)"; return 1
    fi
    if ((${#overlap[@]})); then
        if ! git apply -3 "$carried" 2> /dev/null || [[ -n $(git diff --name-only --diff-filter=U) ]]; then
            # A file the branch deleted matches nothing here; then nothing was applied either.
            git restore -q --source=HEAD --staged --worktree -- "${overlap[@]}" 2> /dev/null; put_back; exec 7>&-
            skip "origin/$branch conflicts with uncommitted edits in ${overlap[*]}: it follows once those are resolved"; return 1
        fi
        git reset -q -- "${overlap[@]}"; rm -f "$carried"
    fi
    exec 7>&-
    skipped=
    local moved
    moved="$branch $was -> $(git rev-parse --short HEAD) ($(git rev-list --count "$was..HEAD") commits)"
    say "follow: $moved${overlap[*]:+, carrying uncommitted edits in ${overlap[*]}}"
}

# The installed cozy: the one its home records.
installed="$HOME/.local/bin/cozy"
if [[ -f "$HOME/.cozy/installed" ]]; then
    recorded=$(tr -d '\r\n' < "$HOME/.cozy/installed")
    if [[ -n "$recorded" && -f "$recorded" && "$recorded" != "$HOME/.cozy/bin/cozy" ]]; then
        installed="$recorded"
    elif [[ ! -f "$installed" && -f "$HOME/.cozy/bin/cozy" ]]; then
        installed="$HOME/.cozy/bin/cozy"
    fi
elif [[ ! -f "$installed" && -f "$HOME/.cozy/bin/cozy" ]]; then
    installed="$HOME/.cozy/bin/cozy"
fi
install_dir=$(dirname "$installed")

# Says once that cozy is behind the checkout, whose newest commits GitHub hasn't built: it still builds them, or that failed.
waited=
waiting() {
    local built line=
    built=$(published) || built=
    if [[ -z $built ]] || ! { git merge-base --is-ancestor HEAD "$built" || git diff --quiet "$built" HEAD -- "${sources[@]}" web; }; then
        line="follow: GitHub has no finished build of $(git rev-parse --short HEAD) yet; this stays $("$installed" --version 2> /dev/null || echo "the cozy that is installed")"
    fi
    [[ -z $line || $line == "$waited" ]] || say "$line"
    waited=$line
}

if [[ ${1:-} == --follow ]]; then
    while :; do
        follow_once || true
        # Edits are watchexec's to compile.
        if mine=$(edits) && [[ -z $mine ]]; then
            "$root/scripts/dev-local.sh" --update || true
            waiting || true
        fi
        sleep "${COZY_DEV_FOLLOW_EVERY_S:-60}"
    done
fi

if [[ ${1:-} != --once && ${1:-} != --update ]]; then
    "$root/scripts/dev-local.sh" --follow &
    page=()
    vite || page=(--watch web)
    exec watchexec --debounce 500ms --on-busy-update queue --shell none \
        --watch crates "${page[@]}" --watch scripts/dev-local.sh \
        --watch scripts/prepare-securefs.sh --watch scripts/restart-calcifer-when-idle.sh \
        --watch Cargo.toml --watch Cargo.lock --watch rust-toolchain.toml \
        --ignore '**/target/**' --ignore '**/node_modules/**' --ignore '**/dist/**' \
        --ignore '**/__pycache__/**' --ignore '**/*.pyc' \
        -- "$root/scripts/dev-local.sh" --update
fi

mkdir -p "$install_dir"
staged=
trap 'rm -f "$staged"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The second name of the build last taken from GitHub: while it's the installed file's too, GitHub's build is what's installed. Its version
# doesn't say so: a build compiled here can say the same one, and may hold edits dropped since.
github="$install_dir/.cozy-github"
# Whether GitHub's build of commit $1 is to replace the installed cozy, which is from commit $at: it wasn't refused before, and it isn't
# from before that commit (the next build holds it too). One of the same code replaces a build compiled here.
refused="$CARGO_TARGET_DIR/refused-build"
wanted() {
    [[ ! -s $refused || $1 != "$(cat "$refused")"* ]] || return 1
    git merge-base --is-ancestor "$1" "$at" 2> /dev/null || return 0
    [[ ! $installed -ef $github ]] && git diff --quiet "$1" "$at" -- "${sources[@]}" web
}
# Puts GitHub's newest build of the RC at $staged, its commit in $taken: the installed cozy fetches it and checks its signature,
# checksum and version. $staged stays empty when that build isn't wanted. False: the installed cozy can't fetch it.
taken=
# What the last fetch couldn't get: the build's commit and the address. It's asked for that alone until it answers, as a fetch is 266 MB.
away="$CARGO_TARGET_DIR/build-away"
still_away() {
    local commit url
    { read -r commit url < "$away"; } 2> /dev/null && [[ $commit == "$1" && -n $url ]] || return 1
    ! curl -gfsIL --max-time 30 -o /dev/null "$url"
}
take_published() {
    local built have at out code=0 missing
    have=$("$installed" --version 2> /dev/null) || return 1
    # A release is newer than every build of its own RC.
    [[ $have != "cozy $(git symbolic-ref --short HEAD | sed 's#^rc/##')" ]] || return 0
    built=$(published) || return 0
    at=${have##*+g}
    at=$(git rev-parse -q --verify "$at^{commit}") || at=${have##*+g}
    wanted "$built" || return 0
    [[ $("$installed" update --help 2> /dev/null) == *--to* ]] || return 1
    if still_away "$built"; then exit 7; fi
    # What a fetch cut short left. $staged lies beside the installed file, whose folder says where the GPU kernels go.
    rm -f "$install_dir"/.cozy-????????????-*.part "$install_dir"/.cozy-update-*
    staged=$(mktemp -u "$install_dir/.cozy-dev.XXXXXX")
    out=$(low_prio "$installed" update --rc "$(git symbolic-ref --short HEAD | tr / -)" --to "$staged" 2>&1) || code=$?
    # 7: GitHub or the network is away (api::error::exit_code). Said once for as long as it lasts.
    missing="$built $(sed -n "s/.*couldn't download \([^ ]*\):.*/\1/p" <<< "$out" | head -1)"
    if ((code == 7)) && [[ $(cat "$away" 2> /dev/null) == "$missing" ]]; then exit 7; fi
    rm -f "$away"
    printf '%s\n' "$out"
    if ((code == 7)); then
        printf '%s\n' "$missing" > "$away"
        say "GitHub's build of ${built:0:8} can't be fetched now; this stays $have"
        exit 7
    elif ((code)); then
        printf '%s\n' "${built:0:8}" > "$refused"
        say "GitHub's build of ${built:0:8} was refused (see above); this stays $have until the next one, or until $refused is removed"
        exit "$code"
    fi
    # Nothing there: the installed file is that build itself, put there by hand.
    [[ -e $staged ]] || { staged=; ln -f "$installed" "$github"; return 0; }
    taken=$("$staged" --version)
    taken=$(git rev-parse -q --verify "${taken##*+g}^{commit}" || printf '%s\n' "${taken##*+g}")
    wanted "$taken" || { rm -f "$staged"; staged=; }
}

# At the lowest CPU/I/O priority, so it never starves interactive Calcifer, encrypted FUSE vault SQLite writes, or Vite
# (gracefully falling back when ionice is absent or unavailable).
low_prio() {
    if command -v ionice >/dev/null 2>&1 && ionice -c 3 true 2>/dev/null; then
        ionice -c 3 nice -n 19 "$@"
    else
        nice -n 19 "$@"
    fi
}

compile() {
    # Embed the same checksum-pinned filesystem provider as published releases. The
    # preparation script reuses the verified archive on subsequent incremental builds.
    local host_target page_stamp page_inputs
    host_target=$(rustc -vV | sed -n 's/^host: //p')
    COZY_SECUREFS_ARCHIVE=$(bash scripts/prepare-securefs.sh \
        --target "$host_target" --out-dir "$CARGO_TARGET_DIR/vault-helper")
    export COZY_SECUREFS_ARCHIVE COZY_SECUREFS_REQUIRED=1

    # Hash names and contents so deletion, rename and checkout also rebuild the page.
    page_stamp="$CARGO_TARGET_DIR/page-built"
    page_inputs=$(git ls-files -z --cached --others --exclude-standard -- web | sort -zu | \
        while IFS= read -r -d '' file; do
            if [[ -f $file ]]; then sha256sum -- "$file"; fi
        done | sha256sum | cut -d ' ' -f 1)
    if [[ ! -f web/app/dist/index.html || ! -f $page_stamp ]] || { [[ $page_inputs != "$(cat "$page_stamp")" ]] && ! vite; }; then
        low_prio web/build.sh
        printf '%s\n' "$page_inputs" > "$page_stamp"
    fi

    low_prio cargo build --locked --jobs "${COZY_DEV_JOBS:-4}" --package cozy
    # Written once, beside the installed one: the program is 266 MB, and each build is one.
    staged=$(mktemp "$install_dir/.cozy-dev.XXXXXX")
    low_prio strip --strip-all -o "$staged" "$CARGO_TARGET_DIR/debug/cozy"
    chmod 755 "$staged"
    "$staged" --version
}

exec 8>"$CARGO_TARGET_DIR/build.lock"
flock 8
started=$SECONDS
mine=$(edits)
# Calcifer runs another file than the installed one: a swap was cut short (this service stopped while Calcifer was busy).
file_dev_inode() {
    stat -L -c '%d:%i' "$1" 2>/dev/null || stat -L -f '%d:%i' "$1" 2>/dev/null
}
behind() {
    local pid running
    [[ $(systemctl --user show cozy-calcifer.service -p ActiveState --value) == active ]] || return 1
    pid=$(systemctl --user show cozy-calcifer.service -p MainPID --value)
    running=$(file_dev_inode "/proc/$pid/exe") && [[ $running != "$(file_dev_inode "$installed")" ]]
}
if [[ $1 == --update && -z $mine ]]; then
    if take_published; then
        [[ -n $staged ]] || behind || exit 0
    else
        # From before --to, or it doesn't run: a build made here takes its place. One that fails is tried again once the checkout moved.
        failed="$CARGO_TARGET_DIR/failed-to-replace"
        head=$(git rev-parse HEAD)
        [[ $(cat "$failed" 2> /dev/null) != "$head" ]] || exit 1
        flock -u 8
        exec 8>&-
        say "the installed cozy can't fetch GitHub's builds: compiling one that can"
        if "$root/scripts/dev-local.sh" --once; then exit 0; fi
        printf '%s\n' "$head" > "$failed"
        say "that failed (see above): it's tried again once the checkout moves"
        exit 1
    fi
else
    say "building local Cozy from $root${mine:+ with its edits in $(head -3 <<< "$mine" | paste -sd ' ')}"
    compile
fi
flock -u 8
exec 8>&-

# Replace the CLI at once, and restart Calcifer once it serves nothing (cl-962): an upload, a publish, a submission, a page's
# write or a render on this computer, whose engine runs in Calcifer, holds it for as long as it takes. Existing processes keep their inode.
install_lock="${COZY_DEV_INSTALL_LOCK:-$HOME/.cozy/dev-local-install.lock}"
exec 9>"$install_lock"
flock 9
calcifer_holder_path() {
    local candidates=()
    if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
        candidates+=("$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder")
    fi
    candidates+=(
        "$HOME/.cozy/run/calcifer.lock.holder"
        "$HOME/.cozy/calcifer/calcifer.lock.holder"
    )
    local p
    for p in "${candidates[@]}"; do
        if [[ -e "$p" ]]; then
            printf '%s\n' "$p"
            return 0
        fi
    done
    printf '%s\n' "${candidates[0]}"
}

ready() {
    local deadline=$((SECONDS + 30))
    local holder_file parsed pid address token binary_id running_id curl_cfg status_json service
    while ((SECONDS < deadline)); do
        holder_file=$(calcifer_holder_path)
        if [[ -r "$holder_file" ]] && parsed=$(jq -er '
            select(
                type == "object"
                and (.pid | type == "number")
                and (.address | type == "string") and (.address | test("[\r\n]") | not)
            )
            | (.pid | tostring),
              .address,
              (if (.token | type == "string") and (.token | test("[\r\n]") | not) then .token else "" end),
              "END"
        ' "$holder_file" 2>/dev/null); then
            {
                IFS= read -r pid
                IFS= read -r address
                IFS= read -r token
            } <<< "$parsed"
            if [[ ! "$address" =~ ^(127\.0\.0\.1|\[::1\])(:[0-9]+)?$ ]]; then
                printf '%s\n' "Calcifer's record does not name a loopback address" >&2
                return 1
            fi
            binary_id=$(file_dev_inode "$installed" || true)
            running_id=$(file_dev_inode "/proc/$pid/exe" || true)
            if [[ -n "$binary_id" && "$running_id" == "$binary_id" ]]; then
                curl_cfg=$(jq -rn --arg t "$token" '"header = " + (("Authorization: Bearer " + $t) | @json)')
                if status_json=$(curl -gsf --noproxy '*' --max-time 2 -K - "http://${address}/v1/status" <<< "$curl_cfg" 2>/dev/null) \
                    && jq -e . >/dev/null 2>&1 <<< "$status_json"; then
                    return 0
                fi
            fi
        fi
        service=$(systemctl --user show cozy-calcifer.service -p ActiveState --value) || return 1
        if [[ "$service" == inactive || "$service" == failed ]]; then
            printf 'Calcifer service is %s; see journalctl --user -u cozy-calcifer\n' "$service" >&2
            return 1
        fi
        sleep 0.25
    done
    printf '%s\n' "Calcifer readiness is unconfirmed after 30s; further source edits can retry" >&2
    return 1
}

# Calcifer restarts only once it serves nothing: an upload, a publish or a page's write in flight is never cut (cl-1029).
restart() { bash "$root/scripts/restart-calcifer-when-idle.sh" --wait "${COZY_DEV_RESTART_WAIT_S:-inf}"; }

# What runs now, in one line: the checkout's commit, the CLI, Calcifer, and local's engine. Calcifer moves local's engine to the
# installed cozy once this computer has been at rest (crates/calcifer/src/rc.rs); this waits for its machine.updated at most
# COZY_DEV_ENGINE_WAIT_S, then says what it waits on instead.
versions() {
    exec 9>&-
    local what="$1"
    local wait_s="${COZY_DEV_ENGINE_WAIT_S:-300}"
    local commit cli holder_file parsed holder_address holder_token holder_version machine said

    commit=$(git rev-parse --short HEAD)
    cli=$("$installed" --version | tr -d '\r')
    cli="${cli#cozy }"

    holder_file=$(calcifer_holder_path)
    parsed=$(jq -er '
        select(
            type == "object"
            and (.address | type == "string") and (.address | test("[\r\n]") | not)
        )
        | .address,
          (if (.token | type == "string") and (.token | test("[\r\n]") | not) then .token else "" end),
          (if (.version == null) then "?" else (.version | tostring) end),
          "END"
    ' "$holder_file")
    {
        IFS= read -r holder_address
        IFS= read -r holder_token
        IFS= read -r holder_version
    } <<< "$parsed"

    local_machine() {
        local shown
        if command -v timeout >/dev/null 2>&1; then
            shown=$(timeout 60 "$installed" --json machine show local 2>/dev/null) || { printf '{}\n'; return 0; }
        else
            shown=$("$installed" --json machine show local 2>/dev/null) || { printf '{}\n'; return 0; }
        fi
        jq -sc 'if length > 0 and (.[-1] | type == "object") then .[-1] else {} end' <<< "$shown" 2>/dev/null || printf '{}\n'
    }

    machine=$(local_machine)
    if [[ "$holder_address" =~ ^(127\.0\.0\.1|\[::1\])(:[0-9]+)?$ ]] \
        && jq -e --arg cli "$cli" '
            def truthy: . != null and . != false and . != 0 and . != "" and . != [] and . != {};
            (.status.version // "not running") as $eng
            | ($eng != $cli) and ($eng != "not running")
              and ((.held | truthy) | not)
              and (.rc | truthy)
        ' >/dev/null 2>&1 <<< "$machine" \
        && LC_NUMERIC=C awk -v w="$wait_s" 'BEGIN { exit !((w + 0) > 0) }'; then
        machine=$(
            sse_dir=$(mktemp -d "${TMPDIR:-/tmp}/cozy-sse.XXXXXX")
            curl_pid=""
            trap '[[ -n "${curl_pid:-}" ]] && kill "$curl_pid" 2>/dev/null || true; rm -rf "$sse_dir"' EXIT
            mkfifo "$sse_dir/events"
            curl_cfg=$(jq -rn --arg t "$holder_token" '"header = " + (("Authorization: Bearer " + $t) | @json)')
            curl -gsfSN --no-buffer --noproxy '*' --max-time "$wait_s" -K - \
                "http://${holder_address}/v1/events" <<< "$curl_cfg" > "$sse_dir/events" 2>/dev/null &
            curl_pid=$!

            exec 6<"$sse_dir/events"
            cur="$machine"
            sse_ok=1
            done_wait=0
            read_rc=0
            while :; do
                read_rc=0
                IFS= read -r -t 30 raw <&6 || read_rc=$?
                ((read_rc == 0)) || break
                line="${raw%$'\r'}"
                line="${line#"${line%%[![:space:]]*}"}"
                line="${line%"${line##*[![:space:]]}"}"
                [[ "$line" == "data: "* ]] || continue
                payload="${line#data: }"
                if ! jq -e . >/dev/null 2>&1 <<< "$payload"; then
                    sse_ok=0
                    break
                fi
                if jq -e '(.type == "machine.updated") and (.machine.name == "local")' >/dev/null 2>&1 <<< "$payload"; then
                    cur=$(jq -c '.machine' <<< "$payload")
                    if jq -e --arg cli "$cli" '
                        def truthy: . != null and . != false and . != 0 and . != "" and . != [] and . != {};
                        ((.status.version // "not running") == $cli) or (.held | truthy)
                    ' >/dev/null 2>&1 <<< "$cur"; then
                        done_wait=1
                        break
                    fi
                fi
            done
            exec 6<&-
            if ((done_wait || !sse_ok || read_rc > 128)); then
                if ((read_rc > 128)); then
                    sse_ok=0
                fi
                kill "$curl_pid" 2>/dev/null || true
                wait "$curl_pid" 2>/dev/null || true
            else
                curl_rc=0
                wait "$curl_pid" 2>/dev/null || curl_rc=$?
                # curl exit 28 is expected when --max-time expires cleanly.
                if ((curl_rc != 0 && curl_rc != 28)); then
                    sse_ok=0
                fi
            fi
            curl_pid=""
            if ((!sse_ok)); then
                refreshed=$(local_machine)
                if [[ "$refreshed" != "{}" ]]; then
                    cur="$refreshed"
                fi
            fi
            printf '%s\n' "$cur"
        )
    fi

    said=$(jq -r --arg cli "$cli" '
        def truthy: . != null and . != false and . != 0 and . != "" and . != [] and . != {};
        (.status.version // "not running") as $running |
        if (.held | truthy) then
            "local engine \($running) (held by hand on \(.held): `cozy machine update local` lets it follow again)"
        elif ($running != $cli and $running != "not running") then
            "local engine \($running) (\((.rc.detail | if truthy then . else "it moves to the installed cozy at its next update" end)))"
        else
            "local engine \($running)"
        end
    ' <<< "$machine")
    say "local Cozy $what at $commit: CLI $cli · Calcifer $holder_version · $said"
}

if [[ -n $staged ]] && cmp --silent "$staged" "$installed"; then
    [[ -z $taken ]] || ln -f "$installed" "$github"
    if ! ready; then
        restart
        ready
    fi
    versions "already matched this build"
    exit 0
fi
# A build that doesn't stay up goes back to the one before it (Paul, 11-16: "swap it from v1 -> v2 so I never have downtime";
# a Calcifer that crashed at every start kept his page down for four minutes): it must answer and keep one process for
# COZY_DEV_STEADY_S, or the previous binary is put back and Calcifer restarted on it.
steady() {
    local pid restarts
    pid=$(systemctl --user show cozy-calcifer.service -p MainPID --value)
    restarts=$(systemctl --user show cozy-calcifer.service -p NRestarts --value)
    for _ in $(seq 1 "${COZY_DEV_STEADY_S:-30}"); do
        sleep 1
        [[ $(systemctl --user show cozy-calcifer.service -p ActiveState --value) == active ]] || return 1
        [[ $(systemctl --user show cozy-calcifer.service -p MainPID --value) == "$pid" ]] || return 1
        [[ $(systemctl --user show cozy-calcifer.service -p NRestarts --value) == "$restarts" ]] || return 1
    done
}
if [[ -n $staged ]]; then
    rm -f "$install_dir/.cozy-previous"
    ln "$installed" "$install_dir/.cozy-previous"
    if [[ -n $taken ]]; then ln -f "$staged" "$github"; else rm -f "$github"; fi
    mv -f "$staged" "$installed"
else
    # Another swap may have done it while this one waited for its turn.
    behind || exit 0
    say "Calcifer still runs the build before the installed one: restarting it once it serves nothing"
    [[ ! $installed -ef $github ]] || taken=$("$installed" --version | sed 's/.*+g//')
fi
if ! { restart && ready && steady; }; then
    say "the new build didn't stay up (journalctl --user -u cozy-calcifer): back to the one before it"
    [[ -z $taken ]] || printf '%s\n' "${taken:0:8}" > "$refused"
    # Renamed into place, as the new one was: anything running the installed binary keeps its inode (a copy over it is refused).
    staged=$(mktemp "$install_dir/.cozy-dev.XXXXXX")
    ln -f "$install_dir/.cozy-previous" "$staged"
    mv -f "$staged" "$installed"
    systemctl --user reset-failed cozy-calcifer.service 2> /dev/null || true
    systemctl --user restart cozy-calcifer.service
    ready || true
    versions "rolled back after a failed start"
    exit 1
fi
versions "updated in $((SECONDS - started))s"
