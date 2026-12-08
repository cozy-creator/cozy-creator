# `cozy-llm` (`crates/llm` — Zero-Python Rust LLM Executor)

Zero-Python Rust LLM executor wrapping `libllama` (`llama.cpp` `b12466`) directly on:

1. **TensorFS `cozytensors`** (`src/loader.rs`) — builds `gguf_context` metadata in memory and
   streams tensor weights straight from TensorFS chunks via `llama_model_init_from_user` (zero
   `.gguf` files written to disk).
2. **`varena` unified GPU memory** (`src/allocator.rs` + `patches/0001-ggml-cuda-external-device-memory.patch`) —
   routes every `ggml-cuda` allocation (weights, KV cache, recurrent state, scratch pools, cuBLAS
   workspaces) through `extern "C"` callbacks into `varena` via an owned non-blocking CUDA stream,
   allowing LLMs and diffusion models to share a GPU card under one memory authority.
3. **Real `libllama` inference engine** (`src/engine.rs` + `src/ffi.rs` + `src/ffi_gen.rs` +
   `csrc/llama_shim.cpp`) — offline `bindgen`-generated `b12466` C-ABI bindings (regenerated via
   `scripts/gen_llama_ffi.sh`, zero `bindgen`/`libclang` build dependencies in `Cargo.toml` or
   `build.rs`), compile-time layout assertions + C++ `static_assert` verification, two-pass
   tokenization, chunked prefill, token-by-token decode, UTF-8-safe stop-sequence streaming, and
   strict teardown order (`llama_free` → `llama_model_free` → `active_allocations == 0` →
   `uninstall_from_ggml_cuda`).
4. **`executor-api` IPC seam** (`src/server.rs`) — speaks TensorD's 4-byte big-endian
   length-prefixed JSON wire protocol directly as a native binary with live `send_text_delta`
   streaming and canonical result documents.

## CPU Verification (no GPU / no `libllama` required)

```bash
cargo check --locked -p cozy-llm
cargo test --locked -p cozy-llm
cargo check --locked -p cozy-llm --all-features
cargo clippy --locked -p cozy-llm --no-deps --all-targets -- -D warnings
cargo clippy --locked -p cozy-llm --no-deps --all-targets --all-features -- -D warnings
```

## 1-Pod GPU Build & Parity Test (RTX 4090 / SM89)

1. Clone, patch (`0001-ggml-cuda-external-device-memory.patch` +
   `0002-llama-user-loader-optional-tensors.patch`), and build `llama.cpp b12466`:
   ```bash
   CMAKE_CUDA_ARCHITECTURES=89 crates/llm/scripts/build_llama_cuda.sh
   ```
2. Build `libvarena.so` and `cozy-llm` with `--features cuda,llama` (using the env vars printed
   by `build_llama_cuda.sh`):
   ```bash
   export LLAMA_SRC_DIR=/w/cozy-llama-b12466/llama.cpp
   export LLAMA_LIB_DIR=/w/cozy-llama-b12466/build/bin
   export VARENA_LIB_DIR=$PWD/target/release
   export LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${VARENA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

   cargo build --release -p varena
   cargo build --release -p cozy-llm --features cuda,llama
   ```
3. Run standalone zero-GGUF generation & tok/s parity benchmark:
   ```bash
   # TensorFS zero-GGUF path (streams chunks directly into varena-backed CUDA buffers):
   ./target/release/cozy-llm --generate \
     --store /path/to/tfs-store --header sha256:<digest> \
     --prompt "Explain why lighthouses use Fresnel lenses in two sentences." \
     --max-tokens 64 --temperature 0.0 --json

   # Optional raw GGUF A/B parity test (against stock llama-cli):
   ./target/release/cozy-llm --generate \
     --gguf /path/to/model.gguf \
     --prompt "Explain why lighthouses use Fresnel lenses in two sentences." \
     --max-tokens 64 --temperature 0.0 --json
   ```
4. Run the full automated E2E parity, `varena` telemetry, and `executor-api` Unix-socket IPC suite
   (including Zero-GGUF store audit and mid-stream `Cancel` verification):
   ```bash
   cargo build --release -p tensorfs --bin tfs
   python3 crates/llm/scripts/verify_gpu_e2e.py \
     --gguf /path/to/Qwen2.5-1.5B-Instruct-Q8_0.gguf \
     --max-tokens 64 --temperature 0.0 --seed 42 \
     --output-json /tmp/cozy-llm-e2e-report.json
   ```
