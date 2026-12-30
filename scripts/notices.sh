#!/usr/bin/env bash
# Puts the licenses and notices of everything Cozy ships into the page web/build.sh built: `cozy licenses` prints that file, Calcifer
# serves it as /assets/NOTICES.txt, and dist packs it. Every build of cozy that goes to somebody runs this after web/build.sh.
# A license that isn't in scripts/notices/about.toml and a missing text both fail it.
set -euo pipefail
cd "$(dirname "$0")/.."
out=web/app/dist/assets/NOTICES.txt

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

# The crates' part takes most of the time and only changes with these files, so it's kept in target/notices.
crates=target/notices/$(git ls-files -z Cargo.lock '*Cargo.toml' scripts/notices scripts/notices.sh | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
if [ ! -d "$crates" ]; then
  mkdir "$dir/made"
  version=0.9.3
  arch=$(uname -m)
  case $arch in
    x86_64) sha256=3ad1e94ea1e63d69d1961f4fb15ccbbe9575d906111f96d2cb4dce6df48f71b4 ;;
    aarch64) sha256=eb4d9ff6ebd2518152a8308729431a04b3836e71d2bd5ead7aea69f91a71162e ;;
    *) echo "scripts/notices.sh: no cargo-about for $arch" >&2; exit 1 ;;
  esac
  curl -sSfL --retry 5 "https://github.com/EmbarkStudios/cargo-about/releases/download/$version/cargo-about-$version-$arch-unknown-linux-musl.tar.gz" -o "$dir/about.tar.gz"
  printf '%s  %s\n' "$sha256" "$dir/about.tar.gz" | sha256sum --check --strict --quiet
  tar -xzf "$dir/about.tar.gz" -C "$dir" --strip-components=1

  cargo fetch --locked
  sed "s|@here@|$PWD/scripts/notices|" scripts/notices/about.toml > "$dir/about.toml"
  "$dir/cargo-about" generate --frozen --fail -m crates/cozy/Cargo.toml -c "$dir/about.toml" -o "$dir/made/crates.txt" scripts/notices/crates.hbs

  # For a license file it doesn't recognise, cargo-about prints the license's blank form without a word.
  awk '/^  [A-Za-z][A-Za-z0-9_-]* [0-9]/ { if (!listing) crates = ""; crates = crates " " $1; listing = 1; next }
       { listing = 0 }
       /<(year|owner|copyright holders?)>/ { print "scripts/notices.sh: a blank form for" crates ": " $0 > "/dev/stderr"; blank = 1 }
       END { exit blank }' "$dir/made/crates.txt"

  # What some crates add to their license.
  grep -oE '^  [A-Za-z][A-Za-z0-9_-]* [0-9][^ ]*' "$dir/made/crates.txt" | sort -u | while read -r name version; do
    find "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/"$name-$version" -maxdepth 1 -type f \( -name 'NOTICE*' -o -name 'COPYRIGHT*' -o -name 'THIRD_PARTY*' \) \
      -printf "\n$name $version, %f\n\n" -exec cat {} \;
  done > "$dir/made/notices.txt"
  mkdir -p target/notices && mv "$dir/made" "$crates"
fi

# Vite leaves an entry empty when the package has no license file; ours for those lie in scripts/notices. The page's own package
# has its text in web/app/NOTICES.txt.
awk -v accepted="$(sed -n '/^accepted/,/^]/s/^ *"\(.*\)",$/(\1)/p' scripts/notices/about.toml | tr '\n' ' ')" '
     function close_entry(  file, line, found) {
       if (name == "" || text || name ~ /^@cozy-creator\//) return
       file = "scripts/notices/" name ".txt"
       while ((getline line < file) > 0) { print line; found = 1 }
       print ""
       if (!found) { print "scripts/notices.sh: no license text for " name > "/dev/stderr"; bad = 1 }
     }
     /^## [^ ]+ - [^ ]+( \(.+\))?$/ {
       close_entry(); name = $2; text = 0
       if (!index(accepted, substr($0, index($0, "(")))) { print "scripts/notices.sh: a license not in about.toml: " $0 > "/dev/stderr"; bad = 1 }
       print; next
     }
     NF { text = 1 }
     { print }
     END { close_entry(); exit bad }' web/app/dist/.vite/license.md > "$dir/packages.md"

part() { printf '\n%s\n%s\n%s\n\n' "$bar" "$1" "$bar"; shift; cat "$@"; }
bar=$(printf '=%.0s' {1..80})
kernels=crates/strassen-kernels helper=crates/project-mount/helper
{
  echo "The licenses and notices of the software and fonts in Cozy, in what Cozy downloads from its own releases, and in the page."
  echo "Cozy itself is licensed under MIT or Apache-2.0, at your option: https://github.com/cozy-creator/cozy-creator"
  part "The page: fonts, paper and sky" web/app/NOTICES.txt
  part "The page: JavaScript packages" "$dir/packages.md"
  part "Texts given to models, under the Apache License 2.0" crates/models/NOTICE
  part "GPU kernels and NVIDIA's libraries" "$kernels/NOTICE"
  part "GPU kernels: CUTLASS" "$kernels/LICENSE-cutlass"
  part "GPU kernels: Apache License 2.0" "$kernels/LICENSE"
  part "The encrypted filesystem" "$helper/NOTICE.md" "$helper/LICENSE.securefs.md"
  for file in "$helper"/licenses/*.txt; do part "The encrypted filesystem: $(basename "$file" .txt)" "$file"; done
  part "Rust crates" "$crates/crates.txt"
  part "Rust crates: their notices" "$crates/notices.txt"
  echo "Rust's standard library, which is in Cozy too, is licensed under MIT or Apache-2.0: https://github.com/rust-lang/rust"
} > "$dir/notices.txt"
install -m 0644 "$dir/notices.txt" "$out"
echo "$out: $(wc -c < "$out") bytes, $(grep -oE '^  [A-Za-z][A-Za-z0-9_-]* [0-9][^ ]*' "$crates/crates.txt" | sort -u | wc -l) crates"
