#pragma once

// Pure host C++17 exception types shared between `ggml_cuda_stubs.cpp` (host CXX) and
// `ggml_cuda_bridge.cu` (CUDA). Every `extern "C"` entrypoint in `ggml_cuda_bridge.cu`
// catches these at the ABI boundary and translates them to clean CUDA error codes so
// `ggml_abort` / `ggml_cuda_error` can NEVER crash or unwind across the FFI boundary.

#include <stdexcept>
#include <string>

namespace strassen_ggml {

struct GgmlAbortError : std::runtime_error {
    explicit GgmlAbortError(const std::string & msg) : std::runtime_error(msg) {}
};

struct GgmlCudaError : std::runtime_error {
    int cuda_err;
    GgmlCudaError(int err, const std::string & msg) : std::runtime_error(msg), cuda_err(err) {}
};

} // namespace strassen_ggml
