#!/usr/bin/env bash
# Restarts this home's Calcifer (its systemd user unit) once it is idle, as `scripts/dev-local.sh` does after it installs a
# build (cl-962): while Calcifer serves a request (an upload, a publish, a run's submission, a page's write) or a run goes in it
# (`here`: an upload, a publish, a render on this computer), it waits, asking `GET /v1/activity` every `--every` seconds, for at
# most `--wait` seconds; then it restarts it anyway and says so. `--wait inf`, as dev-local.sh asks (cl-1029), never restarts it
# busy. Each line goes to stdout, which is the journal under systemd.
#
#     restart-calcifer-when-idle.sh [--wait 600|inf] [--every 2] [--service cozy-calcifer.service]
set -euo pipefail
export LC_NUMERIC=C

usage() {
    cat <<'EOF'
Usage: restart-calcifer-when-idle.sh [--wait 600|inf] [--every 2] [--service cozy-calcifer.service]

Restarts this home's Calcifer (its systemd user unit) once it is idle.

Options:
  --wait SECONDS|inf   seconds to wait for Calcifer to be idle (default: 600)
  --every SECONDS      seconds between asks (default: 2)
  --service UNIT       systemd user unit to restart (default: cozy-calcifer.service)
  -h, --help           show this help message and exit
EOF
}

die_usage() {
    printf 'restart-calcifer-when-idle.sh: error: %s\n' "$1" >&2
    usage >&2
    exit 2
}

is_finite_float() {
    [[ "$1" =~ ^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]
}

wait_s="600"
wait_inf=0
every_s="2"
service="cozy-calcifer.service"

while (($# > 0)); do
    case "$1" in
        --wait)
            (($# >= 2)) || die_usage "--wait requires a value"
            wait_s="$2"
            shift 2
            ;;
        --wait=*)
            wait_s="${1#*=}"
            shift
            ;;
        --every)
            (($# >= 2)) || die_usage "--every requires a value"
            every_s="$2"
            shift 2
            ;;
        --every=*)
            every_s="${1#*=}"
            shift
            ;;
        --service)
            (($# >= 2)) || die_usage "--service requires a value"
            service="$2"
            shift 2
            ;;
        --service=*)
            service="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die_usage "unrecognized argument: $1"
            ;;
    esac
done

case "$wait_s" in
    [Ii][Nn][Ff]|+[Ii][Nn][Ff]|[Ii][Nn][Ff][Ii][Nn][Ii][Tt][Yy]|+[Ii][Nn][Ff][Ii][Nn][Ii][Tt][Yy])
        wait_inf=1
        ;;
    -[Ii][Nn][Ff]|-[Ii][Nn][Ff][Ii][Nn][Ii][Tt][Yy])
        wait_inf=0
        wait_s="-1"
        ;;
    *)
        is_finite_float "$wait_s" || die_usage "invalid --wait value: $wait_s"
        ;;
esac

if ! is_finite_float "$every_s" || ! awk -v e="$every_s" 'BEGIN { exit !((e + 0) >= 0) }'; then
    die_usage "invalid --every value: $every_s"
fi

say() {
    printf '%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%S+00:00')" "$*"
}

now_mono() {
    if [[ -r /proc/uptime ]]; then
        local up _
        read -r up _ < /proc/uptime
        printf '%s\n' "$up"
    else
        printf '%s\n' "${EPOCHREALTIME:-$SECONDS}"
    fi
}

# Locate Calcifer's active holder record (XDG runtime dir, ~/.cozy/run, or legacy ~/.cozy/calcifer).
calcifer_holder_path() {
    local candidates=()
    if [[ -n "${COZY_HOME:-}" ]]; then
        candidates=(
            "$COZY_HOME/run/calcifer.lock.holder"
            "$COZY_HOME/calcifer/calcifer.lock.holder"
        )
    else
        if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
            candidates+=("$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder")
        fi
        candidates+=(
            "$HOME/.cozy/run/calcifer.lock.holder"
            "$HOME/.cozy/calcifer/calcifer.lock.holder"
        )
    fi
    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -e "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    printf '%s\n' "${candidates[0]}"
}

# Print what keeps Calcifer from restarting now, or nothing when it is idle. One that can't say is busy.
busy() {
    local holder_file parsed address token version curl_cfg resp http_code body
    holder_file=$(calcifer_holder_path)
    [[ -r "$holder_file" ]] || return 0

    if ! parsed=$(jq -er '
        select(type == "object" and (.address | type == "string") and (.address | test("[\r\n]") | not))
        | .address,
          (if (.token | type == "string") and (.token | test("[\r\n]") | not) then .token else "" end),
          (if (.version == null) then "?" else (.version | tostring) end),
          "END"
    ' "$holder_file" 2>/dev/null); then
        return 0
    fi

    {
        IFS= read -r address
        IFS= read -r token
        IFS= read -r version
    } <<< "$parsed"

    if [[ ! "$address" =~ ^(127\.0\.0\.1|\[::1\])(:[0-9]+)?$ ]]; then
        printf '%s\n' "Calcifer's record does not name a loopback address" >&2
        return 1
    fi

    curl_cfg=$(jq -rn --arg t "$token" '"header = " + (("Authorization: Bearer " + $t) | @json)')
    if ! resp=$(curl -gs --noproxy '*' --max-time 5 -w $'\n%{http_code}' -K - "http://${address}/v1/activity" <<< "$curl_cfg"); then
        return 0  # it does not answer: a restart is what it needs
    fi

    http_code="${resp##*$'\n'}"
    body="${resp%$'\n'*}"
    if [[ ! "$http_code" =~ ^[0-9]{3}$ || "$http_code" == "000" ]]; then
        return 0
    fi
    if ((10#$http_code < 200 || 10#$http_code >= 300)); then
        printf "cozy %s can't say what it serves (%s)\n" "$version" "$http_code"
        return 0
    fi

    jq -r '
        def truthy: . != null and . != false and . != 0 and . != "" and . != [] and . != {};
        if type != "object" then ""
        else [
            (if (.requests | truthy) then "\(.requests) request(s) in flight" else empty end),
            (if (.here | truthy) then "\(.here) run(s) going on this computer (`cozy run ls --all`)" else empty end)
        ] | join(", ")
        end
    ' <<< "$body" 2>/dev/null || true
}

within_wait() {
    if ((wait_inf)); then
        return 0
    fi
    awk -v now="$(now_mono)" -v began="$began" -v limit="$wait_s" 'BEGIN { exit !((now - began) < limit) }'
}

began=$(now_mono)
why=$(busy)
said=""
while [[ -n "$why" ]] && within_wait; do
    if [[ "$why" != "$said" ]]; then
        say "Calcifer restart waits: $why"
        said="$why"
    fi
    sleep "$every_s"
    why=$(busy)
done

waited=$(awk -v now="$(now_mono)" -v began="$began" 'BEGIN { d = now - began; if (d < 0) d = 0; printf "%.0f\n", d }')
systemctl --user restart "$service"
if [[ -n "$why" ]]; then
    say "Calcifer restarted while busy after ${waited}s, the most it waits: $why"
else
    say "Calcifer restarted idle after ${waited}s"
fi
