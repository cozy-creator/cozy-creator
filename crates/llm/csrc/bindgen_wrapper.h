// Umbrella C header for offline `bindgen` FFI generation (`crates/llm/scripts/gen_llama_ffi.sh`).
//
// Targets `llama.cpp` tag `b12466` with `crates/llm/patches/0001-ggml-cuda-external-device-memory.patch`
// applied so both upstream `llama`/`ggml`/`gguf` types and our patched `ggml-cuda` external
// allocator APIs (`ggml_backend_cuda_allocator`, `ggml_backend_cuda_set_allocator`,
// `ggml_backend_cuda_buffer_type_placed`, `ggml_backend_cuda_buffer_from_ptr`) are generated
// directly from the authoritative C headers.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "llama.h"
