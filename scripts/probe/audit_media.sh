#!/bin/bash
# Throwaway: timings of what happens around the GPU work. $1: "" or --release
set -euo pipefail
sudo apt-get update -qq; sudo apt-get install -y -qq ffmpeg > /dev/null; nproc; grep -m1 'model name' /proc/cpuinfo; ffmpeg -version | head -1
export AUDIT_DIR=$RUNNER_TEMP/refs AUDIT_OUT=$RUNNER_TEMP/clips; mkdir -p "$AUDIT_DIR" "$AUDIT_OUT"
ffmpeg -loglevel error -f lavfi -i "gradients=s=4000x3000:duration=1,noise=alls=6" -frames:v 1 "$AUDIT_DIR/a-photo.png"
ffmpeg -loglevel error -i "$AUDIT_DIR/a-photo.png" -q:v 3 "$AUDIT_DIR/b-photo.jpeg"
ffmpeg -loglevel error -i "$AUDIT_DIR/a-photo.png" -c:v libwebp -lossless 1 "$AUDIT_DIR/c-photo.webp"
ffmpeg -loglevel error -f lavfi -i "gradients=s=1024x1024:duration=1,noise=alls=6" -frames:v 1 "$AUDIT_DIR/d-small.png"
ffmpeg -loglevel error -f lavfi -i "testsrc2=s=1920x1080:r=24:d=10,noise=alls=6:allf=t" -pix_fmt yuv420p -c:v libx264 -preset veryfast "$AUDIT_DIR/e-clip.mp4"
ls -la "$AUDIT_DIR"
cargo test --locked ${1:-} -p strassen-media --lib audit_speed -- --ignored --nocapture --test-threads=1 2>&1 | grep -E '^AUDIT|error|panicked|test result'
cargo test --locked ${1:-} -p strassen --lib audit_speed -- --ignored --nocapture --test-threads=1 2>&1 | grep -E '^AUDIT|error|panicked|test result|^  *-->'
cargo test --locked ${1:-} -p strassen-model --lib audit_speed -- --ignored --nocapture --test-threads=1 2>&1 | grep -E '^AUDIT|error|panicked|test result|^  *-->'
