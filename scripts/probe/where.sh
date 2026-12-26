#!/usr/bin/env bash
# cr-622: strassen's tests for a real card, built from the PR's head
set -uo pipefail
O=$RUNNER_TEMP/out; cargo build --locked -p strassen --features cuda,test-hooks --example cr434_gpu_conformance --profile rc-dev > "$O/build.log" 2>&1; e=$?; tail -5 "$O/build.log"; echo "exit $e" > "$O/result"; [ $e = 0 ] || exit 1
b=$(find target -path '*examples/cr434_gpu_conformance' -type f | head -1); strip -o "$O/cr434_gpu_conformance" "$b"; ls -la "$O" >> "$O/result"; (cd "$O" && sha256sum cr434_gpu_conformance >> result)
