#!/usr/bin/env bash
# Puts the licenses and notices of everything Cozy ships into the page web/build.sh built: `cozy licenses` prints that file, Calcifer
# serves it as /assets/NOTICES.txt, and dist packs it. Every build of cozy that goes to somebody runs this after web/build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
out=web/app/dist/assets/NOTICES.txt

version=0.9.3
arch=$(uname -m)
case $arch in
  x86_64) sha256=3ad1e94ea1e63d69d1961f4fb15ccbbe9575d906111f96d2cb4dce6df48f71b4 ;;
  aarch64) sha256=eb4d9ff6ebd2518152a8308729431a04b3836e71d2bd5ead7aea69f91a71162e ;;
  *) echo "scripts/notices.sh: no cargo-about for $arch" >&2; exit 1 ;;
esac
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
curl -sSfL --retry 5 "https://github.com/EmbarkStudios/cargo-about/releases/download/$version/cargo-about-$version-$arch-unknown-linux-musl.tar.gz" -o "$dir/about.tar.gz"
printf '%s  %s\n' "$sha256" "$dir/about.tar.gz" | sha256sum --check --strict --quiet
tar -xzf "$dir/about.tar.gz" -C "$dir" --strip-components=1

cargo fetch --locked
"$dir/cargo-about" generate --frozen --fail -m crates/cozy/Cargo.toml -c scripts/notices/about.toml -o "$dir/crates.txt" scripts/notices/crates.hbs

# What some crates add to their license.
grep -oE '^  [A-Za-z][A-Za-z0-9_-]* [0-9][^ ]*' "$dir/crates.txt" | sort -u | while read -r name version; do
  find "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/"$name-$version" -maxdepth 1 -type f \( -name 'NOTICE*' -o -name 'COPYRIGHT*' -o -name 'THIRD_PARTY*' \) \
    -printf "\n$name $version, %f\n\n" -exec cat {} \;
done > "$dir/crates-notices.txt"

part() { printf '\n%s\n%s\n%s\n\n' "$bar" "$1" "$bar"; shift; cat "$@"; }
bar=$(printf '=%.0s' {1..80})
kernels=crates/strassen-kernels helper=crates/project-mount/helper
{
  echo "The licenses and notices of the software and fonts in Cozy, in what Cozy downloads from its own releases, and in the page."
  echo "Cozy itself is licensed under MIT or Apache-2.0, at your option: https://github.com/cozy-creator/cozy-creator"
  part "The page: fonts, paper and sky" web/app/public/assets/NOTICES.txt
  part "The page: JavaScript packages" web/app/dist/.vite/license.md
  part "GPU kernels and NVIDIA's libraries" "$kernels/NOTICE"
  part "GPU kernels: CUTLASS" "$kernels/LICENSE-cutlass"
  part "GPU kernels: Apache License 2.0" "$kernels/LICENSE"
  part "The encrypted filesystem" "$helper/NOTICE.md" "$helper/LICENSE.securefs.md"
  for file in "$helper"/licenses/*.txt; do part "The encrypted filesystem: $(basename "$file" .txt)" "$file"; done
  part "Rust crates" "$dir/crates.txt"
  part "Rust crates: their notices" "$dir/crates-notices.txt"
  echo "Rust's standard library, which is in Cozy too, is licensed under MIT or Apache-2.0: https://github.com/rust-lang/rust"
} > "$dir/notices.txt"
install -m 0644 "$dir/notices.txt" "$out"
echo "$out: $(wc -c < "$out") bytes, $(grep -oE '^  [A-Za-z][A-Za-z0-9_-]* [0-9][^ ]*' "$dir/crates.txt" | sort -u | wc -l) crates"
