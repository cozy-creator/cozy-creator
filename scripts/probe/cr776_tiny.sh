set -euo pipefail; T=$RUNNER_TEMP/tiny; mkdir -p $T $RUNNER_TEMP/keep; B=target/release
python3 -m venv $T/v; $T/v/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cpu; $T/v/bin/pip -q install transformers==5.14.1 pillow torchvision --extra-index-url https://download.pytorch.org/whl/cpu
$T/v/bin/python scripts/probe/cr776_tiny.py make $T/hf; ls -la $T/hf
$B/tfs --store $T/store --json import $T/hf --name local/tiny | tee $T/import.json; H=$(grep -oE '[0-9a-f]{64}' $T/import.json | head -1)
$B/examples/cr776_harness "$T/store#$H" $T/bf16.json cpu 16 1 0 0 0 0 | tail -2
for l in q8_0 q4_k; do $B/examples/cr776_convert $T/store $H $l tiny-$l | tee $T/$l.txt; D=$(grep -oE '"header":"(sha256:)?[0-9a-f]{64}' $T/$l.txt | grep -oE '[0-9a-f]{64}'); $B/examples/cr776_harness "$T/store#$D" $T/$l.json cpu 16 1 0 0 0 0 | tail -2; done
$T/v/bin/python scripts/probe/cr776_tiny.py judge $T/hf $T/bf16.json $T/q8_0.json $T/q4_k.json
curl -fsSL https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13747.tar.gz | tar -xz -C $T; $T/v/bin/pip -q install sentencepiece protobuf $T/llama.cpp-b13747/gguf-py; $T/v/bin/python $T/llama.cpp-b13747/convert_hf_to_gguf.py $T/hf --outtype q8_0 --outfile $T/tiny.gguf 2>&1 | tail -4; ls -la $T/tiny.gguf
