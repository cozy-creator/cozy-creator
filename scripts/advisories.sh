#!/usr/bin/env bash
# RustSec and yanked-crate advisory check over Cargo.lock (deny.toml, xs-067, cl-722).
# Runs daily and on demand in .github/workflows/advisories.yaml (and from rc-nightly.yaml)
# so upstream advisories are caught loudly without ejecting unrelated PRs from the merge queue.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

version=0.20.2
sha256=9f12ed4c49936e09b48bf862b595cde2fe64fcbd9d74dfacac6131ca824c8d5f
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
archive="$dir/cargo-deny.tar.gz"
curl -sSfL "https://github.com/EmbarkStudios/cargo-deny/releases/download/$version/cargo-deny-$version-x86_64-unknown-linux-musl.tar.gz" -o "$archive"
printf '%s  %s\n' "$sha256" "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$dir" --strip-components=1
"$dir/cargo-deny" --locked check advisories
