# Upstream `ggml-cuda` External Device Memory Patch

- **Patch file:** `0001-ggml-cuda-external-device-memory.patch`
- **Upstream repo:** `https://github.com/ggml-org/llama.cpp`
- **Upstream base tag:** `b13235` (MIT license)
- **Original blob hashes:**
  - `ggml/include/ggml-cuda.h` (`1cd81ee..27e4ed1`)
  - `ggml/src/ggml-cuda/common.cuh` (`a5b13d6..32d8c1f`)
  - `ggml/src/ggml-cuda/ggml-cuda.cu` (`42e2d77..6ab9062`)
- **Diffstat:** `3 files changed, 128 insertions(+), 13 deletions(-)` (based on `tracker:evidence/xs-212/xs-212-llama-spike.tgz` with safety guards for `device < 0`, paired `.alloc`/`.free` checks, `ptr == nullptr` free short-circuit before `cudaDeviceSynchronize`, and `size == 0` allocation handling)

## Rationale

`cozy-llm` runs `libllama` under `varena`'s single-owner unified GPU memory budget so LLM weights,
KV cache, recurrent state, compute scratch, and co-resident diffusion pipelines share one card
without competing allocators.

Stock `ggml-cuda` checks `ggml_backend_buft_is_cuda` by buffer-type identity and routes all
buffers, scratch pools, and cuBLAS workspaces straight to `cudaMalloc` / `cudaFree` (or its
internal VMM pool). This minimal patch adds three opt-in C-ABI entry points without altering
default `ggml-cuda` behavior when unset:

1. `ggml_backend_cuda_set_allocator(int device, const ggml_backend_cuda_allocator * allocator)`
   Routes `ggml_cuda_device_malloc` / `ggml_cuda_device_free` (including buffer allocations,
   legacy pools, and cuBLAS workspaces) through caller-supplied `alloc`/`free` callbacks and
   disables `ggml_cuda_pool_vmm` on that device so every device byte flows through `varena`.
2. `ggml_backend_cuda_buffer_type_placed(int device, ggml_backend_cuda_place_fn alloc_n, void * ctx)`
   Lets `cozy-llm` receive all tensors of an allocation upfront and place them into `varena`
   regions via `ggml_backend_multi_buffer_alloc_buffer`.
3. `ggml_backend_cuda_buffer_from_ptr(buft, ptr, size, release, release_ctx)`
   Wraps caller-owned device memory (such as a `varena` weight region) as a native CUDA buffer
   that `ggml-cuda` treats as external (never zero-padding or calling `cudaFree`, instead invoking
   `release(release_ctx)` on destruction).

## Applying

```bash
git clone --branch b13235 --depth 1 https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp apply /path/to/crates/llm/patches/0001-ggml-cuda-external-device-memory.patch
git -C llama.cpp apply /path/to/crates/llm/patches/0002-llama-user-loader-optional-tensors.patch
```

Or run `crates/llm/scripts/build_llama_cuda.sh` which clones `b13235`, applies both patches, and builds the shared libraries automatically.

## Optional-Tensor Patch (`0002-llama-user-loader-optional-tensors.patch`)

Upstream `llama_model_loader::create_tensor` treats `files.empty()` (`llama_model_init_from_user`)
as a synthetic metadata-only model and creates every `TENSOR_NOT_REQUIRED` tensor (such as
per-layer FP8 scales `k_scale`/`v_scale`/`attn_*.scale`, optional biases, or untied
`output.weight`) as `GGML_TYPE_F32` even when absent from the caller-supplied `gguf_context`.
When the caller populates `metadata` with the real model tensor table (`gguf_get_n_tensors(metadata) > 0`),
`0002-llama-user-loader-optional-tensors.patch` skips missing `TENSOR_NOT_REQUIRED` tensors so
real models (such as Qwen3 / Qwen3.5 / Qwen4 with tied embeddings and no FP8 scale tensors) load
cleanly with zero GGUF files on disk while keeping synthetic `n_tensors == 0` callers unchanged.
For `TENSOR_READ_LAZY` tables (such as Qwen4's padded `per_layer_token_embd.weight` where
`ml.get_weight()` returns null in `files.empty()` mode), it also adopts the padded row count
`ne[1]` from `gguf_get_tensor_ne(metadata, tid)` when `ne[0]` matches and `ne[1]` is larger.

## C++ ABI Shim (`../csrc/llama_shim.cpp`)

`crates/llm/csrc/llama_shim.cpp` serves two roles when `LLAMA_SRC_DIR` is passed to `build.rs`
under `--features llama`:

1. **Compile-time ABI verification:** runs `static_assert` checks on `sizeof`, `alignof`, and
   per-field `offsetof` for `llama_model_params`, `llama_context_params`, `ggml_init_params`,
   `llama_batch`, and `llama_sampler_chain_params` against upstream `llama.h` / `ggml.h`. Any
   upstream struct drift fails compilation immediately rather than corrupting by-value FFI calls.
2. **`cozy_llama_get_memory_breakdown` C-ABI wrapper:** projects upstream's C++
   `std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>` (`src/llama-ext.h`) into
   a flat `LlamaMemoryBreakdownEntry` array and catches C++ exceptions at the `extern "C"`
   boundary.

When `LLAMA_SRC_DIR` is not set (such as CPU-only `cargo check --all-features`), `build.rs` skips
compiling the shim and `ffi.rs` does not declare the unlinked `cozy_llama_get_memory_breakdown`
symbol.
