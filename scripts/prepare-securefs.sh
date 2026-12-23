#!/usr/bin/env bash
# Stage the pinned filesystem helper for embedding; no runtime download is needed.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: scripts/prepare-securefs.sh --target <TARGET> --out-dir <DIR> [--github-env <FILE>]

Stage the pinned filesystem helper for embedding; no runtime download is needed.
EOF
}

die_usage() {
  echo "prepare-securefs.sh: error: $1" >&2
  usage
  exit 2
}

target=""
out_dir=""
github_env=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || die_usage "--target requires a value"
      target="$2"
      shift 2
      ;;
    --target=*)
      target="${1#*=}"
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || die_usage "--out-dir requires a value"
      out_dir="$2"
      shift 2
      ;;
    --out-dir=*)
      out_dir="${1#*=}"
      shift
      ;;
    --github-env)
      [[ $# -ge 2 ]] || die_usage "--github-env requires a value"
      github_env="$2"
      shift 2
      ;;
    --github-env=*)
      github_env="${1#*=}"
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

[[ -n "$target" ]] || die_usage "the following arguments are required: --target"
[[ -n "$out_dir" ]] || die_usage "the following arguments are required: --out-dir"

case "$target" in
  *apple-darwin)
    if [[ -n "$github_env" ]]; then
      printf 'COZY_VAULT_NATIVE_APFS=1\n' >> "$github_env"
    fi
    printf '/usr/bin/hdiutil\n'
    exit 0
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$script_dir/.." && pwd -P)"
manifest="$repo/crates/project-mount/helper/manifest.json"
[[ -f "$manifest" ]] || {
  echo "prepare-securefs.sh: error: missing manifest: $manifest" >&2
  exit 1
}

parse_manifest_jq() {
  jq -r --arg target "$target" '
    [
      (.version // ""),
      (.repository // ""),
      (.targets[$target].asset // ""),
      (.targets[$target].sha256 // "")
    ] | join("|")
  ' "$manifest"
}

parse_manifest_awk() {
  awk -v target="$target" '
    { buf = buf " " $0 }
    END {
      depth = 0
      in_targets = 0
      in_target = 0
      expect_val = 0
      cur_key = ""
      version = ""
      repository = ""
      asset = ""
      sha256 = ""
      s = buf
      while (length(s) > 0) {
        if (match(s, /^[[:space:]]+/)) {
          s = substr(s, RLENGTH + 1)
          continue
        }
        c = substr(s, 1, 1)
        if (c == "{") {
          depth++
          if (depth == 2 && cur_key == "targets") {
            in_targets = 1
          } else if (depth == 3 && in_targets && cur_key == target) {
            in_target = 1
          }
          cur_key = ""
          expect_val = 0
          s = substr(s, 2)
        } else if (c == "}") {
          if (depth == 3) in_target = 0
          if (depth == 2) in_targets = 0
          depth--
          cur_key = ""
          expect_val = 0
          s = substr(s, 2)
        } else if (c == ":") {
          expect_val = 1
          s = substr(s, 2)
        } else if (c == ",") {
          expect_val = 0
          cur_key = ""
          s = substr(s, 2)
        } else if (c == "\"") {
          if (!match(s, /^"([^"\\]|\\.)*"/)) {
            exit 1
          }
          val = substr(s, 2, RLENGTH - 2)
          s = substr(s, RLENGTH + 1)
          if (!expect_val) {
            cur_key = val
          } else {
            if (depth == 1 && cur_key == "version") version = val
            else if (depth == 1 && cur_key == "repository") repository = val
            else if (depth == 3 && in_target && cur_key == "asset") asset = val
            else if (depth == 3 && in_target && cur_key == "sha256") sha256 = val
            expect_val = 0
            cur_key = ""
          }
        } else {
          if (match(s, /^[^][:space:],{}":[]+/)) {
            s = substr(s, RLENGTH + 1)
          } else {
            s = substr(s, 2)
          }
          expect_val = 0
          cur_key = ""
        }
      }
      printf "%s|%s|%s|%s\n", version, repository, asset, sha256
    }
  ' "$manifest"
}

if command -v jq >/dev/null 2>&1; then
  parsed="$(parse_manifest_jq)"
else
  parsed="$(parse_manifest_awk)"
fi

IFS='|' read -r version repository asset expected_sha256 <<< "$parsed"
if [[ -z "$asset" || -z "$expected_sha256" ]]; then
  die_usage "no securefs helper is pinned for $target"
fi
if [[ -z "$version" || -z "$repository" ]]; then
  echo "prepare-securefs.sh: error: invalid manifest (missing version or repository): $manifest" >&2
  exit 1
fi
expected_sha256="$(printf '%s' "$expected_sha256" | tr '[:upper:]' '[:lower:]')"
if [[ ! "$expected_sha256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "prepare-securefs.sh: error: invalid pinned sha256 for $target in $manifest" >&2
  exit 1
fi

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum < "$path" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 < "$path" | awk '{print tolower($1)}'
  else
    echo "prepare-securefs.sh: error: neither sha256sum nor shasum is installed" >&2
    return 1
  fi
}

mkdir -p "$out_dir"
dest_posix="$(cd "$out_dir" && pwd -P)"
archive_posix="$dest_posix/$asset"

tmp_archive=""
cleanup() {
  if [[ -n "${tmp_archive:-}" ]]; then
    rm -f "$tmp_archive"
  fi
}
trap cleanup EXIT

need_download=1
if [[ -f "$archive_posix" ]]; then
  existing_sha256="$(sha256_file "$archive_posix")"
  if [[ "$existing_sha256" == "$expected_sha256" ]]; then
    need_download=0
  fi
fi

if [[ "$need_download" -eq 1 ]]; then
  url="https://github.com/${repository}/releases/download/v${version}/${asset}"
  tmp_archive="$(mktemp "$dest_posix/.securefs-XXXXXX")"
  curl --proto '=https' --tlsv1.2 -fsSL --max-time 120 -A 'cozy-project-vault-build' -o "$tmp_archive" "$url"
  actual_sha256="$(sha256_file "$tmp_archive")"
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "securefs archive checksum mismatch" >&2
    exit 1
  fi
  mv -f "$tmp_archive" "$archive_posix"
  tmp_archive=""
fi

member="securefs"
case "$target" in
  *windows*) member="securefs.exe" ;;
esac

verify_archive_member() {
  local archive="$1"
  local expected_member="$2"
  case "$archive" in
    *.tar.gz|*.tgz)
      local member_bytes
      member_bytes="$(tar -xzOf "$archive" "$expected_member" | wc -c)" || return 1
      [[ "${member_bytes//[[:space:]]/}" -gt 0 ]] || return 1
      ;;
    *)
      if command -v unzip >/dev/null 2>&1; then
        unzip -l "$archive" | awk -v member="$expected_member" '
          { sub(/\r$/, "") }
          /^[[:space:]]*---+[-[:space:]]*$/ {
            sep++
            next
          }
          sep == 1 && /^[[:space:]]*[0-9]+[[:space:]]+/ {
            size = $1
            line = $0
            sub(/^[[:space:]]*[0-9]+[[:space:]]+[^[:space:]]+[[:space:]]+[^[:space:]]+[[:space:]]+/, "", line)
            if (line == member && (size + 0) > 0) found = 1
          }
          END { exit (found ? 0 : 1) }
        ' || return 1
      elif command -v 7z >/dev/null 2>&1; then
        7z l -slt "$archive" | awk -v member="$expected_member" '
          { sub(/\r$/, "") }
          /^$/ {
            if (path == member && size ~ /^[0-9]+$/ && (size + 0) > 0) found = 1
            path = ""; size = ""
            next
          }
          /^Path = / { path = substr($0, 8); next }
          /^Size = / { size = substr($0, 8); next }
          END {
            if (path == member && size ~ /^[0-9]+$/ && (size + 0) > 0) found = 1
            exit (found ? 0 : 1)
          }
        ' || return 1
      else
        echo "prepare-securefs.sh: error: neither unzip nor 7z is installed to verify $archive" >&2
        return 1
      fi
      ;;
  esac
}

if ! verify_archive_member "$archive_posix" "$member"; then
  echo "the pinned helper archive has no executable" >&2
  exit 1
fi

archive_out="$archive_posix"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    if command -v cygpath >/dev/null 2>&1; then
      archive_out="$(cygpath -w "$archive_posix")"
    elif dest_win="$(cd "$dest_posix" && pwd -W 2>/dev/null)"; then
      archive_out="${dest_win}/${asset}"
    fi
    ;;
esac

if [[ -n "$github_env" ]]; then
  printf 'COZY_SECUREFS_ARCHIVE=%s\nCOZY_SECUREFS_REQUIRED=1\n' "$archive_out" >> "$github_env"
fi
printf '%s\n' "$archive_out"
