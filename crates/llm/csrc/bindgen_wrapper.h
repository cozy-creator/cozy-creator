// Umbrella C header for offline `bindgen` FFI generation (`crates/llm/scripts/gen_llama_ffi.sh`).
//
// Targets `llama.cpp` pinned in `crates/llm/llama.pin` with
// `crates/llm/patches/0001-ggml-cuda-external-device-memory.patch` applied so both upstream
// `llama`/`ggml`/`gguf` types and our patched `ggml-cuda` external allocator APIs
// (`ggml_backend_cuda_allocator`, `ggml_backend_cuda_set_allocator`) are generated
// directly from the authoritative C headers.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "llama.h"
