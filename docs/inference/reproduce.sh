#!/usr/bin/env bash
# Run in the Creator repository with the reviewed commit available locally.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
reviewed=5d5257e21de467b649a029dffe9e72dfb62d23f1
git -C "$repo" cat-file -e "$reviewed^{commit}"
# Pass a new output directory outside any source checkout. Keep the logs for inspection.
out=${1:?Pass a new absolute directory for this run}
[[ "$out" == /* && ! -e "$out" ]] || { echo "Expected a new absolute output directory" >&2; exit 2; }
mkdir -m 700 "$out"
mkdir "$out/src" "$out/repeats"
git -C "$repo" archive "$reviewed" | tar -xf - -C "$out/src"
cd "$out/src"
export CARGO_TARGET_DIR="$out/target" CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
rustc --version
cargo --version
opts=(--locked --lib -j4)
if [[ ${OFFLINE:-1} == 1 ]]; then opts+=(--offline); fi
cargo test "${opts[@]}" -p strassen --no-run --message-format=json >"$out/build.jsonl"
binary=$(jq -r 'select(.target.name=="strassen" and .profile.test and .executable!=null)|.executable' "$out/build.jsonl" | tail -1)
[[ -x "$binary" ]]
cd "$out/src/crates/strassen"
key=v1::yield_gate::tests::bind_gang_yields_all_ranks_and_restores_world_size
failures=0
for i in {1..100}; do
    if ! "$binary" --exact "$key" --test-threads=1 >"$out/repeats/$i" 2>&1; then
        failures=$((failures+1))
    fi
    grep -Fq "running 1 test" "$out/repeats/$i"
done
echo "Two-rank resume failures = $failures/100"
status=0
"$binary" --test-threads=2 >"$out/suite.log" 2>&1 || status=$?
tail -12 "$out/suite.log"
cd "$out/src"
# The probes assert behaviour observed in the pinned revision, including known flaws.
# Append test functions only inside this throwaway export, after the unchanged suite.
for mod in weights graph; do
    cat "$here/probes/$mod.rs" >> "crates/strassen/src/v1/$mod.rs"
done
cat "$here/probes/server.rs" >> crates/cozy-runtime/src/server.rs
cat "$here/probes/klein.rs" >> crates/models/flux-3-klein/src/tests.rs
queue=crates/engine/src/queue.rs
cp "$queue" "$out/queue.orig"
tail -1 "$out/queue.orig" | grep -Fxq '}'
{ sed '$d' "$out/queue.orig"; cat "$here/probes/queue.rs"; echo '}'; } > "$queue"
for pkg in strassen flux-3-klein cozy-runtime engine; do
    cargo test "${opts[@]}" --no-default-features -p "$pkg" audit_ -- --nocapture --test-threads=1 2>&1 | tee "$out/$pkg.log"
    grep -Eq 'test result: ok\. [1-9][0-9]* passed' "$out/$pkg.log"
done
cargo test "${opts[@]}" --no-default-features -p engine 'queue::tests' -- --skip audit_ --test-threads=2
cargo test "${opts[@]}" --no-default-features -p flux-3-klein -- --skip audit_ --test-threads=2
cargo test "${opts[@]}" --no-default-features -p cozy-runtime -- wave2a_apps_enforce wave2b_apps_enforce gang_non_evictable_floor_fits parallel_capabilities_registry_truthfully --test-threads=1
rustc --edition 2021 --test "$here/memory_example.rs" -o "$out/memory-test"
"$out/memory-test"
echo "Reproduction directory is $out"
if (( failures > 0 || status != 0 )); then exit 1; fi
