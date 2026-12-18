#!/bin/bash
# wheels.sh <cozy> [strassen]: resolve release-gate.yml's unified Rust candidates (single-binary `cozy` with
# embedded Strassen runtime + optional Strassen sidecar) into gate.sh flags, printed one argument per line on stdout
# (none when Pod default / empty). Diagnostics go to stderr.
# Also provides `--pack-strassen <src_dir_or_archive> <out_tar>` for deterministic regular-file Strassen sidecar bundles.
#
#   cozy:     released | '' (pod default)
#             v* | <semver> (GitHub release tag: downloads cozy-x86_64-unknown-linux-gnu.tar.gz -> exact cozy binary for verify.sh/cozy-promote.yaml)
#             rc-* (rolling RC prerelease: newest cozy-*-linux-x86_64 from SHA256SUMS, digest checked)
#             dev-build:<run id> | rc-dev:<run id> | <run id> (workflow artifact cozy-linux-x86_64, digest checked)
#             artifact:[<run id>/]<name> | https://...#sha256=<hex> | <local file>
#   strassen: '' (pod default; standalone cozy-runtime is retired in cl-1359 and ships embedded inside `cozy`)
#             strassen-v* | strassen-rc-* (signed release tag passed straight to `cozy machine update --strassen`)
#             strassen-rc-dev (moving prerelease: downloads sidecar manifest binaries, verifies sha256s, packs deterministic .tar.gz)
#             strassen-rc-dev:<run id> | <run id> (downloads strassen-rc-dev-* workflow artifacts, packs deterministic .tar.gz)
#             artifact:[<run id>/]<name> | https://...#sha256=<hex> | <local file|dir>
set -euo pipefail

refuse_legacy_wheel() {
  echo "::error::Python wheel input '$1' is retired; pass unified Rust --engine (cozy) and --strassen (strassen-v* / strassen-rc-* / strassen-rc-dev / bundle)" >&2
  exit 2
}

pack_strassen_source() {
  local src=$1 out_tar=$2
  mkdir -p "$(dirname "$out_tar")"
  python3 -I - "$src" "$out_tar" <<'PY' >&2
import gzip, io, os, posixpath, sys, tarfile, zipfile

src, out_tar = sys.argv[1], sys.argv[2]
# Standalone `cozy-runtime` is retired (cl-1359): the Strassen runtime ships embedded inside `cozy`, and
# both CLI and Engine refuse standalone `cozy-runtime` with `standalone_runtime_retired`.
allowed = {'cozy-llama', 'cozy-llm', 'libvarena.so', 'strassen_kernels_apple.metallib'}


def is_rejected(name: str) -> bool:
    low = name.lower()
    return (
        'strassen_kernels_sm' in low
        or low.startswith(('libllama', 'libmtmd', 'libggml'))
    )


def safe_member_base(raw_path: str) -> str | None:
    if '\\' in raw_path or '\0' in raw_path:
        sys.exit(f'unsafe archive path {raw_path!r} in Strassen bundle')
    norm = posixpath.normpath(raw_path)
    if norm in ('.', ''):
        return None
    parts = [p for p in norm.split('/') if p and p != '.']
    if not parts or raw_path.startswith('/') or any(p == '..' for p in parts) or len(parts) > 2:
        sys.exit(f'unsafe nested/traversal path {raw_path!r} in Strassen bundle')
    return parts[-1]


blobs: dict[str, bytes] = {}
if os.path.isdir(src):
    for root, _, files in os.walk(src):
        for name in files:
            if name in allowed and not is_rejected(name):
                path = os.path.join(root, name)
                if os.path.isfile(path):
                    with open(path, 'rb') as f:
                        blobs.setdefault(name, f.read())
elif os.path.isfile(src):
    low_src = src.lower()
    if low_src.endswith(('.tar.gz', '.tgz')):
        with tarfile.open(src, 'r:gz') as tf:
            regular: dict[str, bytes] = {}
            symlinks: dict[str, str] = {}
            for member in tf.getmembers():
                if member.isdir():
                    safe_member_base(member.name)
                    continue
                base = safe_member_base(member.name)
                if not base or is_rejected(base) or base not in allowed:
                    continue
                if member.issym():
                    symlinks[base] = posixpath.basename(member.linkname)
                elif member.isreg():
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        regular[base] = extracted.read()
            blobs.update(regular)
            for link_name, target_name in symlinks.items():
                if link_name not in blobs and target_name in regular:
                    blobs[link_name] = regular[target_name]
    elif low_src.endswith('.zip'):
        with zipfile.ZipFile(src, 'r') as zf:
            for zinfo in zf.infolist():
                if zinfo.is_dir():
                    safe_member_base(zinfo.filename)
                    continue
                base = safe_member_base(zinfo.filename)
                if not base or is_rejected(base) or base not in allowed:
                    continue
                # Reject symlinks in zip bundles (external_attr Unix S_IFLNK = 0o120000).
                if ((zinfo.external_attr >> 16) & 0o170000) == 0o120000:
                    continue
                blobs.setdefault(base, zf.read(zinfo))
    else:
        sys.exit(f'{src} is not a directory or .tar.gz/.tgz/.zip Strassen bundle')
else:
    sys.exit(f'{src} does not exist')

if not blobs:
    sys.exit(f'no allowed Strassen sidecar binaries (cozy-llama, cozy-llm, libvarena.so, strassen_kernels_apple.metallib) found in {src}')

with open(out_tar, 'wb') as raw:
    with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.USTAR_FORMAT) as tf:
            for name in sorted(blobs):
                data = blobs[name]
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                info.mode = 0o755
                info.uid = 0
                info.gid = 0
                info.mtime = 0
                tf.addfile(info, io.BytesIO(data))
print(f'packed Strassen bundle {out_tar} ({", ".join(sorted(blobs))})')
PY
}

if [ "${1:-}" = --pack-strassen ]; then
  [ $# -eq 3 ] || { echo "usage: wheels.sh --pack-strassen <src_dir_or_archive> <out_tar>" >&2; exit 2; }
  pack_strassen_source "$2" "$3"
  exit 0
fi

COZY_INPUT= STRASSEN_INPUT=
if [[ ${1:-} == --* ]]; then
  while [ $# -gt 0 ]; do
    case $1 in
      --cozy|--engine) COZY_INPUT=${2:-}; shift 2 ;;
      --strassen) STRASSEN_INPUT=${2:-}; shift 2 ;;
      --runtime|--runtime-wheel|--tensorfs|--tensorfs-wheel|--packages) refuse_legacy_wheel "$1" ;;
      *) echo "::error::wheels.sh: unknown option $1" >&2; exit 2 ;;
    esac
  done
else
  COZY_INPUT=${1:-}
  STRASSEN_INPUT=${2:-}
fi

fetch_sha256_url() {
  local spec=$1 out_dir=$2 label=$3 url want name dest got
  case $spec in
    *://*#sha256=*)
      url=${spec%%#sha256=*} want=${spec##*#sha256=}
      [[ $want =~ ^[0-9a-f]{64}$ ]] || { echo "::error::$label: invalid sha256 digest '$want' in $spec" >&2; exit 2; }
      mkdir -p "$out_dir"
      name=$(basename "${url%%\?*}")
      dest=$out_dir/${name:-candidate}
      [ -f "$dest" ] || curl -fsSL --retry 5 --retry-all-errors "$url" -o "$dest" >&2 || { echo "::error::$label: failed downloading $url" >&2; exit 1; }
      got=$(sha256sum "$dest" | cut -d' ' -f1)
      [ "$got" = "$want" ] || { rm -f "$dest"; echo "::error::$label: $dest sha256 $got != expected $want" >&2; exit 1; }
      echo "$PWD/$dest"
      ;;
    *://*)
      echo "::error::$label: URL '$spec' must specify #sha256=<64-hex>" >&2
      exit 2
      ;;
  esac
}

REPO=${COZY_REPO:-cozy-creator/cozy-creator}

if [[ $COZY_INPUT == *.whl ]]; then refuse_legacy_wheel "$COZY_INPUT"; fi
if [[ $STRASSEN_INPUT == *.whl ]]; then refuse_legacy_wheel "$STRASSEN_INPUT"; fi

# --- Resolve cozy (Engine / CLI binary) ---
if [ -z "$COZY_INPUT" ] || [ "$COZY_INPUT" = released ]; then
  :
elif [[ $COZY_INPUT == *://* ]]; then
  f=$(fetch_sha256_url "$COZY_INPUT" wheels-engine cozy)
  chmod 0755 "$f"
  printf '%s\n' --engine "$f"
elif [[ $COZY_INPUT == artifact:* ]]; then
  name=${COZY_INPUT#artifact:} run=${GITHUB_RUN_ID:-}
  [[ $name != */* ]] || { run=${name%%/*}; name=${name#*/}; }
  [ -n "$run" ] || { echo "::error::artifact:$name needs <run id>/<name> outside Actions" >&2; exit 2; }
  rm -rf wheels-engine && mkdir -p wheels-engine
  gh run download "$run" -R "${GITHUB_REPOSITORY:-$REPO}" -n "$name" -D wheels-engine >&2
  f=$(find wheels-engine -type f \( -name 'cozy-linux-x86_64' -o -name 'cozy' -o -name 'cozy-*-linux-x86_64' \) -print -quit)
  [ -n "$f" ] || { echo "::error::no cozy binary in artifact $COZY_INPUT" >&2; exit 1; }
  chmod 0755 "$f"
  printf '%s\n' --engine "$PWD/$f"
elif [[ $COZY_INPUT =~ ^(dev-build:|rc-dev:)?[0-9]+$ ]]; then
  run_id=${COZY_INPUT#dev-build:}
  run_id=${run_id#rc-dev:}
  rm -rf wheels-engine && mkdir -p wheels-engine
  gh run download "$run_id" -R "$REPO" -p 'cozy-*' -D wheels-engine >&2
  f=$(find wheels-engine -type f \( -name 'cozy-linux-x86_64' -o -name 'cozy' \) -print -quit)
  [ -n "$f" ] || { echo "::error::cozy run $run_id has no x86_64 binary" >&2; exit 1; }
  if [ -f "$f.sha256" ]; then
    want=$(awk '{print $1}' "$f.sha256")
    got=$(sha256sum "$f" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "::error::$f sha256 $got != expected $want" >&2; exit 1; }
  fi
  chmod 0755 "$f"
  printf '%s\n' --engine "$PWD/$f"
elif [[ $COZY_INPUT == rc-* ]]; then
  mkdir -p wheels-engine
  gh release download "$COZY_INPUT" -R "$REPO" -p 'SHA256SUMS' -D wheels-engine --clobber >&2 2>/dev/null ||
    gh release download "$COZY_INPUT" -R "$REPO" -p 'SHA256SUMS.old' -D wheels-engine --clobber >&2
  sums=$(ls wheels-engine/SHA256SUMS* 2>/dev/null | head -1)
  [ -s "$sums" ] || { echo "::error::RC release $COZY_INPUT has no SHA256SUMS" >&2; exit 1; }
  read -r want asset < <(awk '$2 ~ /^(\*?)cozy-.*-linux-x86_64$/ { gsub(/^\*/, "", $2); print $1, $2; exit }' "$sums")
  [ -n "${asset:-}" ] || { echo "::error::RC release $COZY_INPUT SHA256SUMS lists no cozy-*-linux-x86_64 binary" >&2; exit 1; }
  gh release download "$COZY_INPUT" -R "$REPO" -p "$asset" -D wheels-engine --clobber >&2
  got=$(sha256sum "wheels-engine/$asset" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "::error::$asset sha256 $got != expected $want" >&2; exit 1; }
  chmod 0755 "wheels-engine/$asset"
  printf '%s\n' --engine "$PWD/wheels-engine/$asset"
elif [[ $COZY_INPUT =~ ^v[0-9A-Za-z._+-]+$ ]] || [[ $COZY_INPUT =~ ^[0-9]+\.[0-9]+\.[0-9]+([+.-][0-9A-Za-z.+-]*)?$ ]]; then
  tag=v${COZY_INPUT#v}
  mkdir -p wheels-engine
  gh release download "$tag" -R "$REPO" -p 'cozy-x86_64-unknown-linux-gnu.tar.gz' -D wheels-engine --clobber >&2
  sums_file=
  if gh release download "$tag" -R "$REPO" -p 'SHA256SUMS' -D wheels-engine --clobber >&2 2>/dev/null && [ -s wheels-engine/SHA256SUMS ]; then
    sums_file=wheels-engine/SHA256SUMS
  elif gh release download "$tag" -R "$REPO" -p 'sha256.sum' -D wheels-engine --clobber >&2 2>/dev/null && [ -s wheels-engine/sha256.sum ]; then
    sums_file=wheels-engine/sha256.sum
  fi
  if [ -n "$sums_file" ]; then
    want=$(awk -v f='cozy-x86_64-unknown-linux-gnu.tar.gz' '{ n=$2; sub(/^\*/, "", n); if (n == f) { print tolower($1); exit } }' "$sums_file")
    [ -n "$want" ] || { echo "::error::$tag $(basename "$sums_file") has no entry for cozy-x86_64-unknown-linux-gnu.tar.gz" >&2; exit 1; }
    got=$(sha256sum wheels-engine/cozy-x86_64-unknown-linux-gnu.tar.gz | awk '{print $1}')
    [ "$got" = "$want" ] || { echo "::error::$tag cozy-x86_64-unknown-linux-gnu.tar.gz sha256 $got != expected $want" >&2; exit 1; }
  elif gh release download "$tag" -R "$REPO" -p 'cozy-x86_64-unknown-linux-gnu.tar.gz.sha256' -D wheels-engine --clobber >&2 2>/dev/null &&
     [ -f wheels-engine/cozy-x86_64-unknown-linux-gnu.tar.gz.sha256 ]; then
    (cd wheels-engine && sha256sum -c cozy-x86_64-unknown-linux-gnu.tar.gz.sha256) >&2
  fi
  tar -xzf wheels-engine/cozy-x86_64-unknown-linux-gnu.tar.gz -C wheels-engine
  f=wheels-engine/cozy-x86_64-unknown-linux-gnu/cozy
  [ -f "$f" ] || f=$(find wheels-engine -type f -name cozy -print -quit)
  [ -n "$f" ] || { echo "::error::cozy release $tag archive contains no cozy binary" >&2; exit 1; }
  chmod 0755 "$f"
  [ -z "$sums_file" ] || sha256sum "$sums_file" | awk '{print $1}' > "$f.sums.sha256"
  printf '%s\n' --engine "$PWD/$f"
elif [ -f "$COZY_INPUT" ]; then
  chmod 0755 "$COZY_INPUT"
  printf '%s\n' --engine "$(realpath "$COZY_INPUT")"
else
  echo "::error::invalid cozy candidate '$COZY_INPUT' (expected released, v*, semver, rc-*, dev-build:<id>, rc-dev:<id>, run ID, artifact:..., URL#sha256=..., or local file)" >&2
  exit 2
fi

# --- Resolve strassen (optional sidecar bundle: cozy-llama / libvarena.so) ---
if [ -z "$STRASSEN_INPUT" ]; then
  :
elif [[ $STRASSEN_INPUT == *://* ]]; then
  f=$(fetch_sha256_url "$STRASSEN_INPUT" wheels-strassen strassen)
  printf '%s\n' --strassen "$f"
elif [ "$STRASSEN_INPUT" = strassen-rc-dev ]; then
  rm -rf wheels-strassen-raw wheels-strassen && mkdir -p wheels-strassen-raw wheels-strassen
  gh release download strassen-rc-dev -R "$REPO" -p 'strassen-rc-dev-manifest.json' -D wheels-strassen-raw --clobber >&2 2>/dev/null ||
    gh release download strassen-rc-dev -R "$REPO" -p 'strassen-rc-dev-manifest.json.old' -D wheels-strassen-raw --clobber >&2
  manifest=$(ls wheels-strassen-raw/strassen-rc-dev-manifest.json* 2>/dev/null | head -1)
  [ -s "$manifest" ] || { echo "::error::strassen-rc-dev release has no manifest" >&2; exit 1; }
  commit=$(jq -r '.commit // "unknown"' "$manifest")
  while IFS=$'\t' read -r bname sha asset_url; do
    [ -n "$bname" ] || continue
    case $bname in
      cozy-runtime | cozy-runtime.exe) continue ;;
    esac
    asset_file=$(basename "${asset_url%%\?*}")
    gh release download strassen-rc-dev -R "$REPO" -p "$asset_file" -D wheels-strassen-raw --clobber >&2
    got=$(sha256sum "wheels-strassen-raw/$asset_file" | cut -d' ' -f1)
    [ "$got" = "$sha" ] || { echo "::error::strassen-rc-dev $asset_file sha256 $got != expected $sha" >&2; exit 1; }
    cp "wheels-strassen-raw/$asset_file" "wheels-strassen-raw/$bname"
    chmod 0755 "wheels-strassen-raw/$bname"
  done < <(jq -r '.binaries | to_entries[] | [.key, .value.sha256, .value.url] | @tsv' "$manifest")
  bundle="$PWD/wheels-strassen/strassen-rc-dev-${commit:0:8}.tar.gz"
  pack_strassen_source "$PWD/wheels-strassen-raw" "$bundle"
  printf '%s\n' --strassen "$bundle"
elif [[ $STRASSEN_INPUT =~ ^(strassen-rc-dev:)?[0-9]+$ ]]; then
  run_id=${STRASSEN_INPUT#strassen-rc-dev:}
  rm -rf wheels-strassen-raw wheels-strassen && mkdir -p wheels-strassen-raw wheels-strassen
  gh run download "$run_id" -R "$REPO" -p 'strassen-rc-dev-*' -D wheels-strassen-raw >&2
  while IFS= read -r sumf; do
    target=${sumf%.sha256}
    [ -f "$target" ] || continue
    want=$(awk '{print $1}' "$sumf")
    got=$(sha256sum "$target" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "::error::$target sha256 $got != expected $want" >&2; exit 1; }
  done < <(find wheels-strassen-raw -type f -name '*.sha256')
  bundle="$PWD/wheels-strassen/strassen-bundle-$run_id.tar.gz"
  pack_strassen_source "$PWD/wheels-strassen-raw" "$bundle"
  printf '%s\n' --strassen "$bundle"
elif [[ $STRASSEN_INPUT =~ ^strassen-(v|rc-)[A-Za-z0-9._-]+$ ]]; then
  printf '%s\n' --strassen "$STRASSEN_INPUT"
elif [[ $STRASSEN_INPUT == artifact:* ]]; then
  name=${STRASSEN_INPUT#artifact:} run=${GITHUB_RUN_ID:-}
  [[ $name != */* ]] || { run=${name%%/*}; name=${name#*/}; }
  [ -n "$run" ] || { echo "::error::artifact:$name needs <run id>/<name> outside Actions" >&2; exit 2; }
  rm -rf wheels-strassen-raw wheels-strassen && mkdir -p wheels-strassen-raw wheels-strassen
  gh run download "$run" -R "${GITHUB_REPOSITORY:-$REPO}" -n "$name" -D wheels-strassen-raw >&2
  arch=$(find wheels-strassen-raw -type f \( -name '*.tar.gz' -o -name '*.tgz' -o -name '*.zip' \) -print -quit)
  bundle="$PWD/wheels-strassen/strassen-artifact-$run.tar.gz"
  if [ -n "$arch" ]; then
    # Filter & repack regular allowed binaries so unverified upload checks (`allow_llama_libs=false`) never reject symlinks or libllama*.so.
    pack_strassen_source "$PWD/$arch" "$bundle"
  else
    pack_strassen_source "$PWD/wheels-strassen-raw" "$bundle"
  fi
  printf '%s\n' --strassen "$bundle"
elif [ -f "$STRASSEN_INPUT" ] || [ -d "$STRASSEN_INPUT" ]; then
  printf '%s\n' --strassen "$(realpath "$STRASSEN_INPUT")"
else
  echo "::error::invalid strassen candidate '$STRASSEN_INPUT' (expected strassen-v*, strassen-rc-*, strassen-rc-dev, run ID, artifact:..., URL#sha256=..., or local path)" >&2
  exit 2
fi
