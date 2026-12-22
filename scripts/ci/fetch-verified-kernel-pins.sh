#!/usr/bin/env bash
# Fetch and Sigstore-verify `KERNEL-PINS-<hash12>.toml` for `scripts/kernel-input-hash.sh`,
# and validate it against `csrc/include/strassen_kernels_abi.h` (`cr-404`, `cr-440`, `cl-1446`). Fails closed on any mismatch.
set -euo pipefail

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || { echo "usage: $0 <out-pins-toml> [linux-x86_64|all]" >&2; exit 2; }
out_path="$1"
platform_set="${2:-linux-x86_64}"
repo="${GITHUB_REPOSITORY:-cozy-creator/cozy-creator}"
case "$platform_set" in linux-x86_64 | all) ;; *) echo "::error::unsupported platform_set '$platform_set'" >&2; exit 1 ;; esac

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kernel_input_hash="$(./scripts/kernel-input-hash.sh)"
[[ "$kernel_input_hash" =~ ^[0-9a-f]{64}$ ]] || { echo "::error::invalid kernel_input_hash '$kernel_input_hash'" >&2; exit 1; }
hash12="${kernel_input_hash:0:12}"
release_tag="kernel-blobs-${hash12}"
pins_name="KERNEL-PINS-${hash12}.toml"
bundle_name="${pins_name}.sigstore.jsonl"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

gh release download "$release_tag" -R "$repo" -p "$pins_name" -p "$bundle_name" -D "$tmp_dir" --clobber \
  || { echo "::error::missing attested $release_tag/$pins_name in $repo (run rc-dev.yaml or _build-kernels.yaml first)" >&2; exit 1; }

trusted_ref_re='^refs/(heads/(master|rc/[0-9]+\.[0-9]+\.[0-9]+)|tags/v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?)$'
verify_json="$(gh attestation verify "$tmp_dir/$pins_name" --repo "$repo" --bundle "$tmp_dir/$bundle_name" \
  --signer-workflow "${repo}/.github/workflows/_build-kernels.yaml" --deny-self-hosted-runners --format json)" \
  || { echo "::error::Sigstore attestation verification failed for $release_tag/$pins_name" >&2; exit 1; }

source_ref="$(jq -r '.[0].verificationResult.signature.certificate.sourceRepositoryRef // ""' <<< "$verify_json")"
signer_uri="$(jq -r '.[0].verificationResult.signature.certificate.buildSignerURI // ""' <<< "$verify_json")"
[[ "$source_ref" =~ $trusted_ref_re ]] \
  || { echo "::error::untrusted attestation sourceRepositoryRef '${source_ref:-<empty>}'" >&2; exit 1; }
[ "$signer_uri" = "https://github.com/${repo}/.github/workflows/_build-kernels.yaml@${source_ref}" ] \
  || { echo "::error::unexpected attestation buildSignerURI '${signer_uri:-<empty>}'" >&2; exit 1; }

gh attestation verify "$tmp_dir/$pins_name" --repo "$repo" --bundle "$tmp_dir/$bundle_name" \
  --signer-workflow "${repo}/.github/workflows/_build-kernels.yaml" --source-ref "$source_ref" --deny-self-hosted-runners >/dev/null \
  || { echo "::error::Sigstore source-ref verification failed for $release_tag/$pins_name" >&2; exit 1; }

cargo run --quiet --manifest-path crates/strassen-kernels/codegen/Cargo.toml -- \
  --check-pins "$tmp_dir/$pins_name" --platform-set "$platform_set" --expected-input-hash "$kernel_input_hash" \
  || { echo "::error::$release_tag/$pins_name failed codegen pin validation for $platform_set" >&2; exit 1; }

mkdir -p "$(dirname "$out_path")"
cp "$tmp_dir/$pins_name" "$out_path"
echo "Verified kernel pins $release_tag/$pins_name (source_ref=$source_ref, platform_set=$platform_set) -> $out_path" >&2
