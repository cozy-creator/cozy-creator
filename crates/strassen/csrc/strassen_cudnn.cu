// SPDX-License-Identifier: Apache-2.0
// Runtime-loaded cuDNN 9 Flash SDPA (Hopper sm_90 WGMMA / Blackwell sm_100/sm_103 tcgen05 UMMA),
// NHWC cuDNN 9 Graph Tensor Core BF16 Conv2d, and NDHWC cuDNN 9 Graph 5D Conv3d (BF16 + FP32
// with native asymmetric causal padding) backend via `dlopen("libcudnn.so.9")`.
//
// Zero compile-time cuDNN header dependency, zero Python, zero PyTorch:
// - All cuDNN 9 C-API enum constants are verified directly against NVIDIA cuDNN 9 headers.
// - Falls back gracefully (returning non-zero) whenever cuDNN 9 is absent or does not support a
//   given shape, allowing callers to fall back seamlessly to Strassen's portable PTX MMA FA2 /
//   strip-tiled im2col+cuBLASLt paths.
// - Execution plans are cached outside CUDA Graph capture; all GPU workspaces and NHWC
//   transpose scratch buffers are supplied by the caller (backed by `varena`), with ZERO
//   `cudaMalloc`/`cudaMallocAsync`/`cudaFree` allocations inside this sidecar, keeping
//   steady-state `strassen_cudnn_sdpa_bf16`, `strassen_cudnn_conv2d_nhwc_bf16`, and
//   `strassen_cudnn_conv2d_bf16` calls 100% CUDA Graph capturable.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strassen_cudnn {

// ---------------------------------------------------------------------------
// Verified NVIDIA cuDNN 9 C-ABI opaque types & enum constants
// ---------------------------------------------------------------------------

using cudnnHandle_t = void*;
using cudnnBackendDescriptor_t = void*;
using cudnnTensorDescriptor_t = void*;
using cudnnFilterDescriptor_t = void*;
using cudnnConvolutionDescriptor_t = void*;

constexpr int kCudnnStatusSuccess = 0;

// cudnnDataType_t
constexpr int kCudnnDataFloat = 0;
constexpr int kCudnnDataHalf = 2;
constexpr int kCudnnDataInt32 = 4;
constexpr int kCudnnDataBfloat16 = 9;
constexpr int kCudnnDataBoolean = 11;

// cudnnTensorFormat_t
constexpr int kCudnnTensorNchw = 0;
constexpr int kCudnnTensorNhwc = 1;

// cudnnConvolutionMode_t
constexpr int kCudnnCrossCorrelation = 1;

// cudnnMathType_t
constexpr int kCudnnTensorOpMath = 1;

// cudnnConvolutionFwdAlgo_t
constexpr int kCudnnConvFwdImplicitGemm = 0;
constexpr int kCudnnConvFwdImplicitPrecompGemm = 1;

// cudnnPointwiseMode_t
constexpr int kCudnnPointwiseAdd = 0;
constexpr int kCudnnPointwiseMul = 1;
constexpr int kCudnnPointwiseDiv = 6;
constexpr int kCudnnPointwiseSub = 9;
constexpr int kCudnnPointwiseExp = 13;
constexpr int kCudnnPointwiseLog = 15;
constexpr int kCudnnPointwiseCmpGe = 303;
constexpr int kCudnnPointwiseGenIndex = 501;
constexpr int kCudnnPointwiseBinarySelect = 601;

// cudnnReduceTensorOp_t
constexpr int kCudnnReduceTensorAdd = 0;
constexpr int kCudnnReduceTensorMax = 3;

// cudnnBackendHeurMode_t
constexpr int kCudnnHeurModeB = 1;
constexpr int kCudnnHeurModeFallback = 2;
constexpr int kCudnnHeurModeA = 3;

// cudnnBackendDescriptorType_t
constexpr int kCudnnBackendPointwiseDesc = 0;
constexpr int kCudnnBackendConvDesc = 1;
constexpr int kCudnnBackendEngineCfgDesc = 3;
constexpr int kCudnnBackendEngineHeurDesc = 4;
constexpr int kCudnnBackendExecutionPlanDesc = 5;
constexpr int kCudnnBackendOpConvFwdDesc = 10;
constexpr int kCudnnBackendOpPointwiseDesc = 13;
constexpr int kCudnnBackendOpGraphDesc = 15;
constexpr int kCudnnBackendVariantPackDesc = 16;
constexpr int kCudnnBackendTensorDesc = 17;
constexpr int kCudnnBackendMatmulDesc = 18;
constexpr int kCudnnBackendOpMatmulDesc = 19;
constexpr int kCudnnBackendReductionDesc = 21;
constexpr int kCudnnBackendOpReductionDesc = 22;

// cudnnBackendAttributeType_t
constexpr int kCudnnTypeHandle = 0;
constexpr int kCudnnTypeDataType = 1;
constexpr int kCudnnTypeBoolean = 2;
constexpr int kCudnnTypeInt64 = 3;
constexpr int kCudnnTypeFloat = 4;
constexpr int kCudnnTypeVoidPtr = 6;
constexpr int kCudnnTypeConvMode = 7;
constexpr int kCudnnTypeHeurMode = 8;
constexpr int kCudnnTypePointwiseMode = 14;
constexpr int kCudnnTypeBackendDescriptor = 15;
constexpr int kCudnnTypeReductionOp = 18;

// cudnnBackendAttributeName_t
constexpr int kCudnnAttrPointwiseMode = 0;
constexpr int kCudnnAttrPointwiseMathPrec = 1;
constexpr int kCudnnAttrPointwiseAxis = 9;
constexpr int kCudnnAttrConvCompType = 100;
constexpr int kCudnnAttrConvMode = 101;
constexpr int kCudnnAttrConvDilations = 102;
constexpr int kCudnnAttrConvFilterStrides = 103;
constexpr int kCudnnAttrConvPostPaddings = 104;
constexpr int kCudnnAttrConvPrePaddings = 105;
constexpr int kCudnnAttrConvSpatialDims = 106;
constexpr int kCudnnAttrEngineHeurMode = 200;
constexpr int kCudnnAttrEngineHeurOpGraph = 201;
constexpr int kCudnnAttrEngineHeurResults = 202;
constexpr int kCudnnAttrExecPlanHandle = 400;
constexpr int kCudnnAttrExecPlanEngineConfig = 401;
constexpr int kCudnnAttrExecPlanWorkspaceSize = 402;
constexpr int kCudnnAttrOpConvFwdAlpha = 700;
constexpr int kCudnnAttrOpConvFwdBeta = 701;
constexpr int kCudnnAttrOpConvFwdConvDesc = 702;
constexpr int kCudnnAttrOpConvFwdW = 703;
constexpr int kCudnnAttrOpConvFwdX = 704;
constexpr int kCudnnAttrOpConvFwdY = 705;
constexpr int kCudnnAttrOpPointwisePwDesc = 750;
constexpr int kCudnnAttrOpPointwiseXDesc = 751;
constexpr int kCudnnAttrOpPointwiseBDesc = 752;
constexpr int kCudnnAttrOpPointwiseYDesc = 753;
constexpr int kCudnnAttrOpPointwiseTDesc = 758;
constexpr int kCudnnAttrOpGraphHandle = 800;
constexpr int kCudnnAttrOpGraphOps = 801;
constexpr int kCudnnAttrTensorByteAlignment = 900;
constexpr int kCudnnAttrTensorDataType = 901;
constexpr int kCudnnAttrTensorDimensions = 902;
constexpr int kCudnnAttrTensorStrides = 903;
constexpr int kCudnnAttrTensorUniqueId = 906;
constexpr int kCudnnAttrTensorIsVirtual = 907;
constexpr int kCudnnAttrTensorIsByValue = 908;
constexpr int kCudnnAttrVariantPackUniqueIds = 1000;
constexpr int kCudnnAttrVariantPackDataPtrs = 1001;
constexpr int kCudnnAttrVariantPackWorkspace = 1003;
constexpr int kCudnnAttrMatmulCompType = 1500;
constexpr int kCudnnAttrOpMatmulADesc = 1520;
constexpr int kCudnnAttrOpMatmulBDesc = 1521;
constexpr int kCudnnAttrOpMatmulCDesc = 1522;
constexpr int kCudnnAttrOpMatmulDesc = 1523;
constexpr int kCudnnAttrReductionOperator = 1600;
constexpr int kCudnnAttrReductionCompType = 1601;
constexpr int kCudnnAttrOpReductionXDesc = 1610;
constexpr int kCudnnAttrOpReductionYDesc = 1611;
constexpr int kCudnnAttrOpReductionDesc = 1612;

// Tensor UIDs for SDPA variant pack
constexpr int64_t kUidQ = 1;
constexpr int64_t kUidK = 2;
constexpr int64_t kUidV = 3;
constexpr int64_t kUidScale = 4;
constexpr int64_t kUidO = 5;
constexpr int64_t kUidNegInf = 6;
constexpr int64_t kUidSeqK = 7;
constexpr int64_t kUidSeqQ = 8;
constexpr int64_t kUidBias = 9;
constexpr int64_t kUidBmm1Out = 100;
constexpr int64_t kUidScaledOut = 101;
constexpr int64_t kUidMaxOut = 102;
constexpr int64_t kUidSubOut = 103;
constexpr int64_t kUidExpOut = 104;
constexpr int64_t kUidSumOut = 105;
constexpr int64_t kUidLogOut = 106;
constexpr int64_t kUidStatsOut = 107;
constexpr int64_t kUidProbOut = 108;
constexpr int64_t kUidRowIdx = 109;
constexpr int64_t kUidColIdx = 110;
constexpr int64_t kUidRowPlusSk = 111;
constexpr int64_t kUidRowShifted = 112;
constexpr int64_t kUidCausalMask = 113;
constexpr int64_t kUidMaskedOut = 114;
constexpr int64_t kUidBiasedOut = 115;

// Tensor UIDs for NHWC Conv2d variant pack
constexpr int64_t kUidConvX = 201;
constexpr int64_t kUidConvW = 202;
constexpr int64_t kUidConvY = 203;

}  // namespace strassen_cudnn

// Single shared 32x32 bank-conflict-free tiled transpose kernel defined once in
// `strassen_conv_vae.cu` (cl-1385).
extern cudaError_t strassen_launch_batched_transpose_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

extern cudaError_t strassen_launch_batched_transpose_f32(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

extern "C" STRASSEN_EXPORT int strassen_cudnn_sdpa_available();

namespace strassen_cudnn {

inline cudaError_t launch_batched_transpose_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return strassen_launch_batched_transpose_bf16(src, dst, batch, rows, cols, stream);
}

inline cudaError_t launch_batched_transpose_f32(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return strassen_launch_batched_transpose_f32(src, dst, batch, rows, cols, stream);
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline int align_for_nhwc(int channels, uintptr_t ptr) {
    const size_t c_bytes = static_cast<size_t>(channels) * 2u;
    if ((c_bytes & 15u) == 0u && (ptr & 15u) == 0u) return 16;
    if ((c_bytes & 7u) == 0u && (ptr & 7u) == 0u) return 8;
    if ((c_bytes & 3u) == 0u && (ptr & 3u) == 0u) return 4;
    return 2;
}

inline int align_for_ndhwc(int channels, size_t elem_bytes, uintptr_t ptr) {
    const size_t c_bytes = static_cast<size_t>(channels) * elem_bytes;
    if ((c_bytes & 15u) == 0u && (ptr & 15u) == 0u) return 16;
    if ((c_bytes & 7u) == 0u && (ptr & 7u) == 0u) return 8;
    if ((c_bytes & 3u) == 0u && (ptr & 3u) == 0u) return 4;
    return static_cast<int>(elem_bytes);
}

// ---------------------------------------------------------------------------
// Dynamic symbol table loaded from cuDNN 9 (Windows DLLs or Linux .so.9)
// ---------------------------------------------------------------------------

struct CudnnApi {
#ifdef _WIN32
    using LibHandle = HMODULE;
#else
    using LibHandle = void*;
#endif
    LibHandle libs[4] = {nullptr, nullptr, nullptr, nullptr};
    int num_libs = 0;

    // Core
    size_t (*get_version)() = nullptr;
    const char* (*get_error_string)(int) = nullptr;
    int (*create)(cudnnHandle_t*) = nullptr;
    int (*destroy)(cudnnHandle_t) = nullptr;
    int (*set_stream)(cudnnHandle_t, cudaStream_t) = nullptr;

    // Graph / Backend API (cuDNN 9 Flash SDPA)
    int (*backend_create_desc)(int, cudnnBackendDescriptor_t*) = nullptr;
    int (*backend_destroy_desc)(cudnnBackendDescriptor_t) = nullptr;
    int (*backend_set_attr)(cudnnBackendDescriptor_t, int, int, int64_t, const void*) = nullptr;
    int (*backend_get_attr)(cudnnBackendDescriptor_t, int, int, int64_t, int64_t*, void*) = nullptr;
    int (*backend_finalize)(cudnnBackendDescriptor_t) = nullptr;
    int (*backend_execute)(cudnnHandle_t, cudnnBackendDescriptor_t, cudnnBackendDescriptor_t) = nullptr;

    // Classic CNN / Ops API (Tensor Core BF16 Conv2d)
    int (*create_tensor_desc)(cudnnTensorDescriptor_t*) = nullptr;
    int (*destroy_tensor_desc)(cudnnTensorDescriptor_t) = nullptr;
    int (*set_tensor_4d_desc)(cudnnTensorDescriptor_t, int, int, int, int, int, int) = nullptr;
    int (*create_filter_desc)(cudnnFilterDescriptor_t*) = nullptr;
    int (*destroy_filter_desc)(cudnnFilterDescriptor_t) = nullptr;
    int (*set_filter_4d_desc)(cudnnFilterDescriptor_t, int, int, int, int, int, int) = nullptr;
    int (*create_conv_desc)(cudnnConvolutionDescriptor_t*) = nullptr;
    int (*destroy_conv_desc)(cudnnConvolutionDescriptor_t) = nullptr;
    int (*set_conv_2d_desc)(
        cudnnConvolutionDescriptor_t, int, int, int, int, int, int, int, int) = nullptr;
    int (*set_conv_math_type)(cudnnConvolutionDescriptor_t, int) = nullptr;
    int (*get_conv_fwd_ws_size)(
        cudnnHandle_t,
        cudnnTensorDescriptor_t,
        cudnnFilterDescriptor_t,
        cudnnConvolutionDescriptor_t,
        cudnnTensorDescriptor_t,
        int,
        size_t*) = nullptr;
    int (*conv_forward)(
        cudnnHandle_t,
        const void*,
        cudnnTensorDescriptor_t,
        const void*,
        cudnnFilterDescriptor_t,
        const void*,
        cudnnConvolutionDescriptor_t,
        int,
        void*,
        size_t,
        const void*,
        cudnnTensorDescriptor_t,
        void*) = nullptr;

    bool init_attempted = false;
    bool graph_ready = false;
    bool cnn_ready = false;
    size_t version = 0;

    template <typename Fn>
    bool load_sym(const char* name, Fn& out) {
        for (int i = 0; i < num_libs; ++i) {
#ifdef _WIN32
            FARPROC p = GetProcAddress(libs[i], name);
#else
            void* p = dlsym(libs[i], name);
#endif
            if (p != nullptr) {
                out = reinterpret_cast<Fn>(p);
                return true;
            }
        }
        return false;
    }

    void try_dlopen(const char* name) {
        if (num_libs >= 4) {
            return;
        }
#ifdef _WIN32
        HMODULE h = LoadLibraryA(name);
#else
        void* h = dlopen(name, RTLD_LAZY | RTLD_GLOBAL);
#endif
        if (h != nullptr) {
            libs[num_libs++] = h;
        }
    }

#ifdef _WIN32
    void try_dlopen_abs(const char* path) {
        if (num_libs >= 4) {
            return;
        }
        HMODULE h = LoadLibraryExA(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (h != nullptr) {
            libs[num_libs++] = h;
        }
    }
#endif

    void ensure_loaded() {
        if (init_attempted) {
            return;
        }
        init_attempted = true;

        // Load cuDNN 9 umbrella + split libraries: probe the sidecar's own directory first so
        // driver-only consumer hosts use Cozy's bundled cuDNN 9 without requiring a system install.
#ifdef _WIN32
        HMODULE self_mod = nullptr;
        if (GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCSTR>(&::strassen_cudnn_sdpa_available),
                &self_mod) &&
            self_mod != nullptr) {
            char mod_path[MAX_PATH] = {};
            const DWORD len = GetModuleFileNameA(self_mod, mod_path, MAX_PATH);
            if (len > 0 && len < MAX_PATH) {
                std::string self_path(mod_path, len);
                const std::size_t slash = self_path.find_last_of("\\/");
                if (slash != std::string::npos) {
                    std::string dir = self_path.substr(0, slash);
                    try_dlopen_abs((dir + "\\cudnn64_9.dll").c_str());
                    if (num_libs > 0) {
                        try_dlopen_abs((dir + "\\cudnn_graph64_9.dll").c_str());
                        try_dlopen_abs((dir + "\\cudnn_ops64_9.dll").c_str());
                        try_dlopen_abs((dir + "\\cudnn_cnn64_9.dll").c_str());
                    }
                }
            }
        }
        if (num_libs == 0) {
            try_dlopen("cudnn64_9.dll");
            try_dlopen("cudnn_graph64_9.dll");
            try_dlopen("cudnn_ops64_9.dll");
            try_dlopen("cudnn_cnn64_9.dll");
        }
#else
        auto try_dir = [&](const char* dir) {
            if (dir == nullptr || dir[0] == '\0' || num_libs > 0) {
                return;
            }
            std::string base(dir);
            while (!base.empty() && base.back() == '/') {
                base.pop_back();
            }
            if (base.empty()) {
                return;
            }
            try_dlopen((base + "/libcudnn.so.9").c_str());
            if (num_libs > 0) {
                try_dlopen((base + "/libcudnn_ops.so.9").c_str());
                try_dlopen((base + "/libcudnn_graph.so.9").c_str());
                try_dlopen((base + "/libcudnn_cnn.so.9").c_str());
            }
        };

        Dl_info dl_info{};
        if (dladdr(reinterpret_cast<const void*>(&::strassen_cudnn_sdpa_available), &dl_info) != 0 &&
            dl_info.dli_fname != nullptr && dl_info.dli_fname[0] != '\0') {
            std::string self_path(dl_info.dli_fname);
            const std::size_t slash = self_path.find_last_of('/');
            if (slash != std::string::npos) {
                std::string sidecar_dir = (slash == 0) ? "/" : self_path.substr(0, slash);
                try_dir(sidecar_dir.c_str());
            }
        }
        if (num_libs == 0) {
            try_dlopen("libcudnn.so.9");
            if (num_libs > 0) {
                try_dlopen("libcudnn_ops.so.9");
                try_dlopen("libcudnn_graph.so.9");
                try_dlopen("libcudnn_cnn.so.9");
            }
        }
        if (num_libs == 0) {
            static const char* kFallbackDirs[] = {
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
                "/usr/local/cuda/lib64",
            };
            for (const char* dir : kFallbackDirs) {
                try_dir(dir);
                if (num_libs > 0) {
                    break;
                }
            }
        }
        if (num_libs == 0) {
            try_dlopen("libcudnn.so");
            if (num_libs > 0) {
                try_dlopen("libcudnn_graph.so.9");
                try_dlopen("libcudnn_cnn.so.9");
                try_dlopen("libcudnn_ops.so.9");
            }
        }
#endif

        if (num_libs == 0) {
            std::fprintf(
                stderr,
                "[strassen_cudnn] WARNING: cuDNN 9 (libcudnn.so.9) not found in sidecar directory, "
                "standard loader, or system library paths; falling back to strip-tiled im2col + cuBLASLt\n");
            return;
        }

        const bool core_ok =
            load_sym("cudnnGetVersion", get_version) &&
            load_sym("cudnnCreate", create) &&
            load_sym("cudnnDestroy", destroy) &&
            load_sym("cudnnSetStream", set_stream);
        (void)load_sym("cudnnGetErrorString", get_error_string);
        if (!core_ok) {
            std::fprintf(
                stderr,
                "[strassen_cudnn] WARNING: loaded cuDNN library is missing core cuDNN 9 symbols; "
                "falling back to strip-tiled im2col + cuBLASLt\n");
            return;
        }

        version = get_version();
        if (version < 90000) {
            std::fprintf(
                stderr,
                "[strassen_cudnn] WARNING: loaded cuDNN version %zu < 90000; "
                "falling back to strip-tiled im2col + cuBLASLt\n",
                version);
            return;
        }

        graph_ready =
            load_sym("cudnnBackendCreateDescriptor", backend_create_desc) &&
            load_sym("cudnnBackendDestroyDescriptor", backend_destroy_desc) &&
            load_sym("cudnnBackendSetAttribute", backend_set_attr) &&
            load_sym("cudnnBackendGetAttribute", backend_get_attr) &&
            load_sym("cudnnBackendFinalize", backend_finalize) &&
            load_sym("cudnnBackendExecute", backend_execute);

        cnn_ready =
            load_sym("cudnnCreateTensorDescriptor", create_tensor_desc) &&
            load_sym("cudnnDestroyTensorDescriptor", destroy_tensor_desc) &&
            load_sym("cudnnSetTensor4dDescriptor", set_tensor_4d_desc) &&
            load_sym("cudnnCreateFilterDescriptor", create_filter_desc) &&
            load_sym("cudnnDestroyFilterDescriptor", destroy_filter_desc) &&
            load_sym("cudnnSetFilter4dDescriptor", set_filter_4d_desc) &&
            load_sym("cudnnCreateConvolutionDescriptor", create_conv_desc) &&
            load_sym("cudnnDestroyConvolutionDescriptor", destroy_conv_desc) &&
            load_sym("cudnnSetConvolution2dDescriptor", set_conv_2d_desc) &&
            load_sym("cudnnSetConvolutionMathType", set_conv_math_type) &&
            load_sym("cudnnGetConvolutionForwardWorkspaceSize", get_conv_fwd_ws_size) &&
            load_sym("cudnnConvolutionForward", conv_forward);
    }
};

struct SdpaPlanKey {
    int device;
    int data_type;
    int batch;
    int h_q;
    int h_kv;
    int seq_q;
    int seq_k;
    int head_dim;
    int64_t q_batch_stride;
    int64_t q_stride;
    int64_t k_batch_stride;
    int64_t k_stride;
    int64_t v_batch_stride;
    int64_t v_stride;
    int64_t o_batch_stride;
    int64_t o_stride;
    bool causal;
    bool has_bias;
    int bias_b;
    int bias_h;
    int bias_q;
    int bias_k;
    bool bias_is_f32;

    bool operator==(const SdpaPlanKey& o) const {
        return device == o.device && data_type == o.data_type && batch == o.batch &&
               h_q == o.h_q && h_kv == o.h_kv &&
               seq_q == o.seq_q && seq_k == o.seq_k && head_dim == o.head_dim &&
               q_batch_stride == o.q_batch_stride && q_stride == o.q_stride &&
               k_batch_stride == o.k_batch_stride && k_stride == o.k_stride &&
               v_batch_stride == o.v_batch_stride && v_stride == o.v_stride &&
               o_batch_stride == o.o_batch_stride && o_stride == o.o_stride &&
               causal == o.causal && has_bias == o.has_bias &&
               bias_b == o.bias_b && bias_h == o.bias_h &&
               bias_q == o.bias_q && bias_k == o.bias_k &&
               bias_is_f32 == o.bias_is_f32;
    }
};

struct SdpaPlanKeyHash {
    size_t operator()(const SdpaPlanKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 0x100000001b3ULL;
        };
        mix(static_cast<uint64_t>(k.device));
        mix(static_cast<uint64_t>(k.data_type));
        mix(static_cast<uint64_t>(k.batch));
        mix(static_cast<uint64_t>(k.h_q));
        mix(static_cast<uint64_t>(k.h_kv));
        mix(static_cast<uint64_t>(k.seq_q));
        mix(static_cast<uint64_t>(k.seq_k));
        mix(static_cast<uint64_t>(k.head_dim));
        mix(static_cast<uint64_t>(k.q_batch_stride));
        mix(static_cast<uint64_t>(k.q_stride));
        mix(static_cast<uint64_t>(k.k_batch_stride));
        mix(static_cast<uint64_t>(k.k_stride));
        mix(static_cast<uint64_t>(k.v_batch_stride));
        mix(static_cast<uint64_t>(k.v_stride));
        mix(static_cast<uint64_t>(k.o_batch_stride));
        mix(static_cast<uint64_t>(k.o_stride));
        mix(k.causal ? 1ULL : 0ULL);
        mix(k.has_bias ? 1ULL : 0ULL);
        mix(static_cast<uint64_t>(k.bias_b));
        mix(static_cast<uint64_t>(k.bias_h));
        mix(static_cast<uint64_t>(k.bias_q));
        mix(static_cast<uint64_t>(k.bias_k));
        mix(k.bias_is_f32 ? 1ULL : 0ULL);
        return static_cast<size_t>(h);
    }
};

// Hard entry-count AND host-byte caps on cached cuDNN 9 execution plan descriptors per process
// (cr-360) so multi-duration / multi-resolution workloads level off cleanly in host RAM.
constexpr size_t kMaxCachedSdpaPlans = 512;
constexpr size_t kMaxCachedConvPlans = 512;
constexpr size_t kMaxCachedConv3dPlans = 512;
constexpr size_t kMaxCachedPlanBytesPerPool = 64u * 1024u * 1024u;
// Conservative host-memory estimate for one finalized cuDNN 9 execution plan descriptor graph
// (plus negative-cache entry overhead when `plan == nullptr`).
constexpr size_t kEstimatedPlanDescBytes = 256u * 1024u;
constexpr size_t kEstimatedNegativeEntryBytes = 4u * 1024u;

inline size_t estimate_plan_host_bytes(cudnnBackendDescriptor_t plan, int64_t workspace_bytes) {
    if (plan == nullptr) {
        return kEstimatedNegativeEntryBytes;
    }
    const size_t ws_meta = workspace_bytes > 0
        ? std::min<size_t>(static_cast<size_t>(workspace_bytes) / 64u, 512u * 1024u)
        : 0u;
    return kEstimatedPlanDescBytes + ws_meta;
}

struct CachedSdpaPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_bytes = 0;
    size_t host_bytes = 0;
    bool supported = false;
    std::list<SdpaPlanKey>::iterator lru_it;
};

struct ConvPlanKey {
    int device;
    int data_type;
    int n;
    int c_in;
    int h_in;
    int w_in;
    int c_out;
    int kh;
    int kw;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int dilation_h;
    int dilation_w;
    int x_align;
    int w_align;
    int y_align;

    bool operator==(const ConvPlanKey& o) const {
        return device == o.device && data_type == o.data_type && n == o.n && c_in == o.c_in &&
               h_in == o.h_in && w_in == o.w_in && c_out == o.c_out && kh == o.kh && kw == o.kw &&
               stride_h == o.stride_h && stride_w == o.stride_w && pad_h == o.pad_h &&
               pad_w == o.pad_w && dilation_h == o.dilation_h && dilation_w == o.dilation_w &&
               x_align == o.x_align && w_align == o.w_align && y_align == o.y_align;
    }
};

struct ConvPlanKeyHash {
    size_t operator()(const ConvPlanKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 0x100000001b3ULL;
        };
        mix(static_cast<uint64_t>(k.device));
        mix(static_cast<uint64_t>(k.data_type));
        mix(static_cast<uint64_t>(k.n));
        mix(static_cast<uint64_t>(k.c_in));
        mix(static_cast<uint64_t>(k.h_in));
        mix(static_cast<uint64_t>(k.w_in));
        mix(static_cast<uint64_t>(k.c_out));
        mix(static_cast<uint64_t>(k.kh));
        mix(static_cast<uint64_t>(k.kw));
        mix(static_cast<uint64_t>(k.stride_h));
        mix(static_cast<uint64_t>(k.stride_w));
        mix(static_cast<uint64_t>(k.pad_h));
        mix(static_cast<uint64_t>(k.pad_w));
        mix(static_cast<uint64_t>(k.dilation_h));
        mix(static_cast<uint64_t>(k.dilation_w));
        mix(static_cast<uint64_t>(k.x_align));
        mix(static_cast<uint64_t>(k.w_align));
        mix(static_cast<uint64_t>(k.y_align));
        return static_cast<size_t>(h);
    }
};

struct CachedConvPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_bytes = 0;
    size_t host_bytes = 0;
    bool supported = false;
    std::list<ConvPlanKey>::iterator lru_it;
};

struct Conv3dPlanKey {
    int device;
    int data_type;
    int n;
    int c_in;
    int d_in;
    int h_in;
    int w_in;
    int c_out;
    int kt;
    int kh;
    int kw;
    int stride_t;
    int stride_h;
    int stride_w;
    int pad_t_left;
    int pad_t_right;
    int pad_h;
    int pad_w;
    int dilation_t;
    int dilation_h;
    int dilation_w;
    int x_align;
    int w_align;
    int y_align;

    bool operator==(const Conv3dPlanKey& o) const {
        return device == o.device && data_type == o.data_type && n == o.n && c_in == o.c_in &&
               d_in == o.d_in && h_in == o.h_in && w_in == o.w_in && c_out == o.c_out &&
               kt == o.kt && kh == o.kh && kw == o.kw && stride_t == o.stride_t &&
               stride_h == o.stride_h && stride_w == o.stride_w &&
               pad_t_left == o.pad_t_left && pad_t_right == o.pad_t_right &&
               pad_h == o.pad_h && pad_w == o.pad_w && dilation_t == o.dilation_t &&
               dilation_h == o.dilation_h && dilation_w == o.dilation_w &&
               x_align == o.x_align && w_align == o.w_align && y_align == o.y_align;
    }
};

struct Conv3dPlanKeyHash {
    size_t operator()(const Conv3dPlanKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 0x100000001b3ULL;
        };
        mix(static_cast<uint64_t>(k.device));
        mix(static_cast<uint64_t>(k.data_type));
        mix(static_cast<uint64_t>(k.n));
        mix(static_cast<uint64_t>(k.c_in));
        mix(static_cast<uint64_t>(k.d_in));
        mix(static_cast<uint64_t>(k.h_in));
        mix(static_cast<uint64_t>(k.w_in));
        mix(static_cast<uint64_t>(k.c_out));
        mix(static_cast<uint64_t>(k.kt));
        mix(static_cast<uint64_t>(k.kh));
        mix(static_cast<uint64_t>(k.kw));
        mix(static_cast<uint64_t>(k.stride_t));
        mix(static_cast<uint64_t>(k.stride_h));
        mix(static_cast<uint64_t>(k.stride_w));
        mix(static_cast<uint64_t>(k.pad_t_left));
        mix(static_cast<uint64_t>(k.pad_t_right));
        mix(static_cast<uint64_t>(k.pad_h));
        mix(static_cast<uint64_t>(k.pad_w));
        mix(static_cast<uint64_t>(k.dilation_t));
        mix(static_cast<uint64_t>(k.dilation_h));
        mix(static_cast<uint64_t>(k.dilation_w));
        mix(static_cast<uint64_t>(k.x_align));
        mix(static_cast<uint64_t>(k.w_align));
        mix(static_cast<uint64_t>(k.y_align));
        return static_cast<size_t>(h);
    }
};

struct CachedConv3dPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_bytes = 0;
    size_t host_bytes = 0;
    bool supported = false;
    std::list<Conv3dPlanKey>::iterator lru_it;
};

struct DeviceCudnnState {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    cudaStream_t workspace_last_stream = nullptr;
    cudaEvent_t workspace_done_event = nullptr;
    void* conv_nhwc_scratch = nullptr;
    size_t conv_nhwc_scratch_cap = 0;
    cudaStream_t conv_scratch_last_stream = nullptr;
    cudaEvent_t conv_scratch_done_event = nullptr;
    uint64_t scratch_generation = 0;
    bool conv_warmed = false;
    bool failed = false;
};

// Cross-stream GPU fence helpers for fallback shared per-device buffers (`ds.workspace` and
// `ds.conv_nhwc_scratch`, ST-7). Must be called while holding `GlobalState::mu`.
inline bool acquire_shared_device_buf_locked(
    cudaStream_t stream,
    bool capturing,
    cudaStream_t& last_stream,
    cudaEvent_t& done_event) {
    if (last_stream == nullptr || last_stream == stream) {
        return true;
    }
    if (capturing) {
        // Never alias a cross-stream shared device buffer during CUDA Graph capture (neither
        // external event waits nor shared buffer mutation across streams is capture-safe).
        return false;
    }
    if (done_event != nullptr) {
        if (cudaStreamWaitEvent(stream, done_event, 0) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

inline void release_shared_device_buf_locked(
    cudaStream_t stream,
    bool capturing,
    cudaStream_t& last_stream,
    cudaEvent_t& done_event) {
    last_stream = stream;
    if (!capturing) {
        if (done_event == nullptr) {
            (void)cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming);
        }
        if (done_event != nullptr) {
            (void)cudaEventRecord(done_event, stream);
        }
    }
}

struct SharedDeviceBufGuard {
    cudaStream_t stream = nullptr;
    bool capturing = false;
    bool active = false;
    cudaStream_t* last_stream = nullptr;
    cudaEvent_t* done_event = nullptr;

    SharedDeviceBufGuard() = default;
    SharedDeviceBufGuard(const SharedDeviceBufGuard&) = delete;
    SharedDeviceBufGuard& operator=(const SharedDeviceBufGuard&) = delete;

    void arm(cudaStream_t s, bool cap, cudaStream_t* ls, cudaEvent_t* ev) {
        stream = s;
        capturing = cap;
        last_stream = ls;
        done_event = ev;
        active = true;
    }

    ~SharedDeviceBufGuard() {
        if (active && last_stream != nullptr && done_event != nullptr) {
            release_shared_device_buf_locked(stream, capturing, *last_stream, *done_event);
        }
    }
};

struct GlobalState {
    std::mutex mu;
    CudnnApi api;
    std::unordered_map<int, DeviceCudnnState> devices;
    std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash> sdpa_plans;
    std::list<SdpaPlanKey> sdpa_lru;
    size_t sdpa_plan_bytes = 0;
    std::unordered_map<ConvPlanKey, CachedConvPlan, ConvPlanKeyHash> conv_plans;
    std::list<ConvPlanKey> conv_lru;
    size_t conv_plan_bytes = 0;
    std::unordered_map<Conv3dPlanKey, CachedConv3dPlan, Conv3dPlanKeyHash> conv3d_plans;
    std::list<Conv3dPlanKey> conv3d_lru;
    size_t conv3d_plan_bytes = 0;
};

using SdpaPlanMap = std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash>;
using ConvPlanMap = std::unordered_map<ConvPlanKey, CachedConvPlan, ConvPlanKeyHash>;
using Conv3dPlanMap = std::unordered_map<Conv3dPlanKey, CachedConv3dPlan, Conv3dPlanKeyHash>;

SdpaPlanMap::iterator find_sdpa_plan_locked(GlobalState& g, const SdpaPlanKey& key) {
    auto it = g.sdpa_plans.find(key);
    if (it != g.sdpa_plans.end()) {
        g.sdpa_lru.splice(g.sdpa_lru.begin(), g.sdpa_lru, it->second.lru_it);
    }
    return it;
}

SdpaPlanMap::iterator insert_sdpa_plan_locked(
    GlobalState& g,
    const SdpaPlanKey& key,
    CachedSdpaPlan built) {
    built.host_bytes = estimate_plan_host_bytes(built.plan, built.workspace_bytes);
    auto existing = g.sdpa_plans.find(key);
    if (existing != g.sdpa_plans.end()) {
        if (existing->second.plan != nullptr && existing->second.plan != built.plan) {
            g.api.backend_destroy_desc(existing->second.plan);
        }
        g.sdpa_plan_bytes = g.sdpa_plan_bytes >= existing->second.host_bytes
            ? g.sdpa_plan_bytes - existing->second.host_bytes
            : 0u;
        g.sdpa_lru.splice(g.sdpa_lru.begin(), g.sdpa_lru, existing->second.lru_it);
        built.lru_it = existing->second.lru_it;
        existing->second = built;
        g.sdpa_plan_bytes += built.host_bytes;
        return existing;
    }
    while ((g.sdpa_plans.size() >= kMaxCachedSdpaPlans ||
            (g.sdpa_plan_bytes + built.host_bytes > kMaxCachedPlanBytesPerPool &&
             !g.sdpa_plans.empty())) &&
           !g.sdpa_lru.empty()) {
        const SdpaPlanKey evict_key = g.sdpa_lru.back();
        g.sdpa_lru.pop_back();
        auto evict_it = g.sdpa_plans.find(evict_key);
        if (evict_it != g.sdpa_plans.end()) {
            if (evict_it->second.plan != nullptr) {
                g.api.backend_destroy_desc(evict_it->second.plan);
            }
            g.sdpa_plan_bytes = g.sdpa_plan_bytes >= evict_it->second.host_bytes
                ? g.sdpa_plan_bytes - evict_it->second.host_bytes
                : 0u;
            g.sdpa_plans.erase(evict_it);
        }
    }
    g.sdpa_lru.push_front(key);
    built.lru_it = g.sdpa_lru.begin();
    g.sdpa_plan_bytes += built.host_bytes;
    return g.sdpa_plans.emplace(key, built).first;
}

ConvPlanMap::iterator find_conv_plan_locked(GlobalState& g, const ConvPlanKey& key) {
    auto it = g.conv_plans.find(key);
    if (it != g.conv_plans.end()) {
        g.conv_lru.splice(g.conv_lru.begin(), g.conv_lru, it->second.lru_it);
    }
    return it;
}

ConvPlanMap::iterator insert_conv_plan_locked(
    GlobalState& g,
    const ConvPlanKey& key,
    CachedConvPlan built) {
    built.host_bytes = estimate_plan_host_bytes(built.plan, built.workspace_bytes);
    auto existing = g.conv_plans.find(key);
    if (existing != g.conv_plans.end()) {
        if (existing->second.plan != nullptr && existing->second.plan != built.plan) {
            g.api.backend_destroy_desc(existing->second.plan);
        }
        g.conv_plan_bytes = g.conv_plan_bytes >= existing->second.host_bytes
            ? g.conv_plan_bytes - existing->second.host_bytes
            : 0u;
        g.conv_lru.splice(g.conv_lru.begin(), g.conv_lru, existing->second.lru_it);
        built.lru_it = existing->second.lru_it;
        existing->second = built;
        g.conv_plan_bytes += built.host_bytes;
        return existing;
    }
    while ((g.conv_plans.size() >= kMaxCachedConvPlans ||
            (g.conv_plan_bytes + built.host_bytes > kMaxCachedPlanBytesPerPool &&
             !g.conv_plans.empty())) &&
           !g.conv_lru.empty()) {
        const ConvPlanKey evict_key = g.conv_lru.back();
        g.conv_lru.pop_back();
        auto evict_it = g.conv_plans.find(evict_key);
        if (evict_it != g.conv_plans.end()) {
            if (evict_it->second.plan != nullptr) {
                g.api.backend_destroy_desc(evict_it->second.plan);
            }
            g.conv_plan_bytes = g.conv_plan_bytes >= evict_it->second.host_bytes
                ? g.conv_plan_bytes - evict_it->second.host_bytes
                : 0u;
            g.conv_plans.erase(evict_it);
        }
    }
    g.conv_lru.push_front(key);
    built.lru_it = g.conv_lru.begin();
    g.conv_plan_bytes += built.host_bytes;
    return g.conv_plans.emplace(key, built).first;
}

Conv3dPlanMap::iterator find_conv3d_plan_locked(GlobalState& g, const Conv3dPlanKey& key) {
    auto it = g.conv3d_plans.find(key);
    if (it != g.conv3d_plans.end()) {
        g.conv3d_lru.splice(g.conv3d_lru.begin(), g.conv3d_lru, it->second.lru_it);
    }
    return it;
}

Conv3dPlanMap::iterator insert_conv3d_plan_locked(
    GlobalState& g,
    const Conv3dPlanKey& key,
    CachedConv3dPlan built) {
    built.host_bytes = estimate_plan_host_bytes(built.plan, built.workspace_bytes);
    auto existing = g.conv3d_plans.find(key);
    if (existing != g.conv3d_plans.end()) {
        if (existing->second.plan != nullptr && existing->second.plan != built.plan) {
            g.api.backend_destroy_desc(existing->second.plan);
        }
        g.conv3d_plan_bytes = g.conv3d_plan_bytes >= existing->second.host_bytes
            ? g.conv3d_plan_bytes - existing->second.host_bytes
            : 0u;
        g.conv3d_lru.splice(g.conv3d_lru.begin(), g.conv3d_lru, existing->second.lru_it);
        built.lru_it = existing->second.lru_it;
        existing->second = built;
        g.conv3d_plan_bytes += built.host_bytes;
        return existing;
    }
    while ((g.conv3d_plans.size() >= kMaxCachedConv3dPlans ||
            (g.conv3d_plan_bytes + built.host_bytes > kMaxCachedPlanBytesPerPool &&
             !g.conv3d_plans.empty())) &&
           !g.conv3d_lru.empty()) {
        const Conv3dPlanKey evict_key = g.conv3d_lru.back();
        g.conv3d_lru.pop_back();
        auto evict_it = g.conv3d_plans.find(evict_key);
        if (evict_it != g.conv3d_plans.end()) {
            if (evict_it->second.plan != nullptr) {
                g.api.backend_destroy_desc(evict_it->second.plan);
            }
            g.conv3d_plan_bytes = g.conv3d_plan_bytes >= evict_it->second.host_bytes
                ? g.conv3d_plan_bytes - evict_it->second.host_bytes
                : 0u;
            g.conv3d_plans.erase(evict_it);
        }
    }
    g.conv3d_lru.push_front(key);
    built.lru_it = g.conv3d_lru.begin();
    g.conv3d_plan_bytes += built.host_bytes;
    return g.conv3d_plans.emplace(key, built).first;
}

GlobalState& state() {
    // Intentionally leaked process-global singleton so CUDA/cuDNN teardown order at process
    // exit never dereferences a destroyed CUDA primary context.
    static auto* g = new GlobalState();
    return *g;
}

int current_cuda_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    return dev;
}

const char* cudnn_status_name(const CudnnApi& api, int status) {
    if (api.get_error_string != nullptr) {
        const char* s = api.get_error_string(status);
        if (s != nullptr) {
            return s;
        }
    }
    return "unknown";
}

void log_cudnn_exec_failure(
    const CudnnApi& api,
    const char* op,
    const char* stage,
    int cudnn_status,
    int dev,
    size_t ws_needed,
    const void* ws_ptr,
    size_t ws_cap,
    const char* detail) {
    const cudaError_t cuda_err = cudaPeekAtLastError();
    std::fprintf(
        stderr,
        "[strassen_cudnn] %s failed at stage=%s cudnn_status=%d (%s) cuda_err=%d (%s) "
        "dev=%d ws_needed=%zu ws_ptr=%p ws_cap=%zu %s\n",
        op,
        stage,
        cudnn_status,
        cudnn_status_name(api, cudnn_status),
        static_cast<int>(cuda_err),
        cudaGetErrorName(cuda_err),
        dev,
        ws_needed,
        ws_ptr,
        ws_cap,
        detail != nullptr ? detail : "");
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        return false;
    }
    return cap != cudaStreamCaptureStatusNone;
}

DeviceCudnnState* ensure_device_handle_locked(GlobalState& g, int dev, bool allow_create) {
    auto& ds = g.devices[dev];
    if (ds.handle != nullptr) {
        return &ds;
    }
    if (ds.failed || !allow_create) {
        return nullptr;
    }
    if (g.api.create(&ds.handle) != kCudnnStatusSuccess || ds.handle == nullptr) {
        ds.failed = true;
        return nullptr;
    }
    return &ds;
}

// Helper RAII list for destroying temporary cuDNN backend descriptors on scope exit.
struct DescScope {
    const CudnnApi& api;
    std::vector<cudnnBackendDescriptor_t> descs;

    explicit DescScope(const CudnnApi& a) : api(a) {}
    ~DescScope() {
        for (auto it = descs.rbegin(); it != descs.rend(); ++it) {
            if (*it != nullptr) {
                api.backend_destroy_desc(*it);
            }
        }
    }

    cudnnBackendDescriptor_t create(int type) {
        cudnnBackendDescriptor_t d = nullptr;
        if (api.backend_create_desc(type, &d) != kCudnnStatusSuccess || d == nullptr) {
            return nullptr;
        }
        descs.push_back(d);
        return d;
    }
};

cudnnBackendDescriptor_t make_tensor_desc_nd(
    DescScope& scope,
    int64_t uid,
    int data_type,
    int64_t rank,
    const int64_t* dims,
    const int64_t* strides,
    int64_t alignment,
    bool is_virtual,
    bool is_by_value) {
    const auto& api = scope.api;
    cudnnBackendDescriptor_t t = scope.create(kCudnnBackendTensorDesc);
    if (t == nullptr) {
        return nullptr;
    }
    if (api.backend_set_attr(t, kCudnnAttrTensorUniqueId, kCudnnTypeInt64, 1, &uid) != kCudnnStatusSuccess ||
        api.backend_set_attr(t, kCudnnAttrTensorDataType, kCudnnTypeDataType, 1, &data_type) != kCudnnStatusSuccess ||
        api.backend_set_attr(t, kCudnnAttrTensorDimensions, kCudnnTypeInt64, rank, dims) != kCudnnStatusSuccess ||
        api.backend_set_attr(t, kCudnnAttrTensorStrides, kCudnnTypeInt64, rank, strides) != kCudnnStatusSuccess ||
        api.backend_set_attr(t, kCudnnAttrTensorByteAlignment, kCudnnTypeInt64, 1, &alignment) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (is_virtual) {
        bool v = true;
        if (api.backend_set_attr(t, kCudnnAttrTensorIsVirtual, kCudnnTypeBoolean, 1, &v) != kCudnnStatusSuccess) {
            return nullptr;
        }
    }
    if (is_by_value) {
        bool bv = true;
        if (api.backend_set_attr(t, kCudnnAttrTensorIsByValue, kCudnnTypeBoolean, 1, &bv) != kCudnnStatusSuccess) {
            return nullptr;
        }
    }
    if (api.backend_finalize(t) != kCudnnStatusSuccess) {
        return nullptr;
    }
    return t;
}

cudnnBackendDescriptor_t make_tensor_desc(
    DescScope& scope,
    int64_t uid,
    int data_type,
    const int64_t dims[4],
    const int64_t strides[4],
    int64_t alignment,
    bool is_virtual,
    bool is_by_value) {
    return make_tensor_desc_nd(
        scope, uid, data_type, 4, dims, strides, alignment, is_virtual, is_by_value);
}

cudnnBackendDescriptor_t make_matmul_op(
    DescScope& scope,
    cudnnBackendDescriptor_t a,
    cudnnBackendDescriptor_t b,
    cudnnBackendDescriptor_t c) {
    const auto& api = scope.api;
    cudnnBackendDescriptor_t mm = scope.create(kCudnnBackendMatmulDesc);
    cudnnBackendDescriptor_t op = scope.create(kCudnnBackendOpMatmulDesc);
    if (mm == nullptr || op == nullptr) {
        return nullptr;
    }
    const int comp = kCudnnDataFloat;
    if (api.backend_set_attr(mm, kCudnnAttrMatmulCompType, kCudnnTypeDataType, 1, &comp) != kCudnnStatusSuccess ||
        api.backend_finalize(mm) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (api.backend_set_attr(op, kCudnnAttrOpMatmulADesc, kCudnnTypeBackendDescriptor, 1, &a) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpMatmulBDesc, kCudnnTypeBackendDescriptor, 1, &b) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpMatmulCDesc, kCudnnTypeBackendDescriptor, 1, &c) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpMatmulDesc, kCudnnTypeBackendDescriptor, 1, &mm) != kCudnnStatusSuccess ||
        api.backend_finalize(op) != kCudnnStatusSuccess) {
        return nullptr;
    }
    return op;
}

cudnnBackendDescriptor_t make_pointwise_op_ex(
    DescScope& scope,
    int mode,
    int math_prec,
    int64_t axis,
    cudnnBackendDescriptor_t x,
    cudnnBackendDescriptor_t b_opt,
    cudnnBackendDescriptor_t t_opt,
    cudnnBackendDescriptor_t y) {
    const auto& api = scope.api;
    cudnnBackendDescriptor_t pw = scope.create(kCudnnBackendPointwiseDesc);
    cudnnBackendDescriptor_t op = scope.create(kCudnnBackendOpPointwiseDesc);
    if (pw == nullptr || op == nullptr) {
        return nullptr;
    }
    if (api.backend_set_attr(pw, kCudnnAttrPointwiseMode, kCudnnTypePointwiseMode, 1, &mode) != kCudnnStatusSuccess ||
        api.backend_set_attr(pw, kCudnnAttrPointwiseMathPrec, kCudnnTypeDataType, 1, &math_prec) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (mode == kCudnnPointwiseGenIndex) {
        if (api.backend_set_attr(pw, kCudnnAttrPointwiseAxis, kCudnnTypeInt64, 1, &axis) != kCudnnStatusSuccess) {
            return nullptr;
        }
    }
    if (api.backend_finalize(pw) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (api.backend_set_attr(op, kCudnnAttrOpPointwisePwDesc, kCudnnTypeBackendDescriptor, 1, &pw) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpPointwiseXDesc, kCudnnTypeBackendDescriptor, 1, &x) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpPointwiseYDesc, kCudnnTypeBackendDescriptor, 1, &y) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (b_opt != nullptr) {
        if (api.backend_set_attr(op, kCudnnAttrOpPointwiseBDesc, kCudnnTypeBackendDescriptor, 1, &b_opt) != kCudnnStatusSuccess) {
            return nullptr;
        }
    }
    if (t_opt != nullptr) {
        if (api.backend_set_attr(op, kCudnnAttrOpPointwiseTDesc, kCudnnTypeBackendDescriptor, 1, &t_opt) != kCudnnStatusSuccess) {
            return nullptr;
        }
    }
    if (api.backend_finalize(op) != kCudnnStatusSuccess) {
        return nullptr;
    }
    return op;
}

cudnnBackendDescriptor_t make_pointwise_op(
    DescScope& scope,
    int mode,
    cudnnBackendDescriptor_t x,
    cudnnBackendDescriptor_t b_opt,
    cudnnBackendDescriptor_t y) {
    return make_pointwise_op_ex(scope, mode, kCudnnDataFloat, -1, x, b_opt, nullptr, y);
}

cudnnBackendDescriptor_t make_reduction_op(
    DescScope& scope,
    int op_mode,
    cudnnBackendDescriptor_t x,
    cudnnBackendDescriptor_t y) {
    const auto& api = scope.api;
    cudnnBackendDescriptor_t rd = scope.create(kCudnnBackendReductionDesc);
    cudnnBackendDescriptor_t op = scope.create(kCudnnBackendOpReductionDesc);
    if (rd == nullptr || op == nullptr) {
        return nullptr;
    }
    const int comp = kCudnnDataFloat;
    if (api.backend_set_attr(rd, kCudnnAttrReductionOperator, kCudnnTypeReductionOp, 1, &op_mode) != kCudnnStatusSuccess ||
        api.backend_set_attr(rd, kCudnnAttrReductionCompType, kCudnnTypeDataType, 1, &comp) != kCudnnStatusSuccess ||
        api.backend_finalize(rd) != kCudnnStatusSuccess) {
        return nullptr;
    }
    if (api.backend_set_attr(op, kCudnnAttrOpReductionXDesc, kCudnnTypeBackendDescriptor, 1, &x) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpReductionYDesc, kCudnnTypeBackendDescriptor, 1, &y) != kCudnnStatusSuccess ||
        api.backend_set_attr(op, kCudnnAttrOpReductionDesc, kCudnnTypeBackendDescriptor, 1, &rd) != kCudnnStatusSuccess ||
        api.backend_finalize(op) != kCudnnStatusSuccess) {
        return nullptr;
    }
    return op;
}

// Build and finalize a cuDNN 9 Composite SDPA execution plan matching NVIDIA `cudnn-frontend`'s
// canonical 10-op graph (BMM1 -> MUL(scale) -> MAX -> SUB -> EXP -> SUM -> LOG -> ADD(stats) ->
// DIV(bf16) -> BMM2), which cuDNN 9 fuses into WGMMA FA3 on sm_90 and tcgen05 UMMA on sm_100/103.
// Performs zero GPU allocations; required workspace bytes are returned in `result.workspace_bytes`
// so the caller supplies a `varena`-backed buffer.
CachedSdpaPlan build_sdpa_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const SdpaPlanKey& key) {
    CachedSdpaPlan result;
    const auto& api = g.api;
    DescScope scope(api);

    const int64_t b = key.batch;
    const int64_t h_q = key.h_q;
    const int64_t h_kv = key.h_kv;
    const int64_t sq = key.seq_q;
    const int64_t sk = key.seq_k;
    const int64_t d = key.head_dim;

    // Bottom-right causal mask is undefined when seq_q > seq_k.
    if (h_q <= 0 || h_kv <= 0 || (h_q % h_kv) != 0 || (key.causal && sq > sk)) {
        return result;
    }

    // Input/output tensors in Strassen's `[B, S, H, D]` strided layout (supporting MHA and GQA).
    const int64_t q_dims[4] = {b, h_q, sq, d};
    const int64_t q_strides[4] = {key.q_batch_stride, d, key.q_stride, 1};
    const int64_t kt_dims[4] = {b, h_kv, d, sk};
    const int64_t kt_strides[4] = {key.k_batch_stride, d, 1, key.k_stride};
    const int64_t v_dims[4] = {b, h_kv, sk, d};
    const int64_t v_strides[4] = {key.v_batch_stride, d, key.v_stride, 1};
    const int64_t o_dims[4] = {b, h_q, sq, d};
    const int64_t o_strides[4] = {key.o_batch_stride, d, key.o_stride, 1};
    const int64_t scalar_dims[4] = {1, 1, 1, 1};
    const int64_t scalar_strides[4] = {1, 1, 1, 1};

    // Virtual intermediate shapes.
    const int64_t s_dims[4] = {b, h_q, sq, sk};
    const int64_t s_strides[4] = {h_q * sq * sk, sq * sk, sk, 1};
    const int64_t r_dims[4] = {b, h_q, sq, 1};
    const int64_t r_strides[4] = {h_q * sq, sq, 1, 1};

    auto t_q = make_tensor_desc(scope, kUidQ, key.data_type, q_dims, q_strides, 16, false, false);
    auto t_kt = make_tensor_desc(scope, kUidK, key.data_type, kt_dims, kt_strides, 16, false, false);
    auto t_v = make_tensor_desc(scope, kUidV, key.data_type, v_dims, v_strides, 16, false, false);
    auto t_scale = make_tensor_desc(scope, kUidScale, kCudnnDataFloat, scalar_dims, scalar_strides, 4, false, true);
    auto t_o = make_tensor_desc(scope, kUidO, key.data_type, o_dims, o_strides, 16, false, false);

    auto t_bmm1 = make_tensor_desc(scope, kUidBmm1Out, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_scaled = make_tensor_desc(scope, kUidScaledOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_max = make_tensor_desc(scope, kUidMaxOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_sub = make_tensor_desc(scope, kUidSubOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_exp = make_tensor_desc(scope, kUidExpOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_sum = make_tensor_desc(scope, kUidSumOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_log = make_tensor_desc(scope, kUidLogOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_stats = make_tensor_desc(scope, kUidStatsOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    // cuDNN 9 requires BMM2 input A to match Q's 16-bit I/O datatype (BF16 or FP16).
    auto t_prob = make_tensor_desc(scope, kUidProbOut, key.data_type, s_dims, s_strides, 16, true, false);

    if (!t_q || !t_kt || !t_v || !t_scale || !t_o ||
        !t_bmm1 || !t_scaled || !t_max || !t_sub || !t_exp ||
        !t_sum || !t_log || !t_stats || !t_prob) {
        return result;
    }

    std::vector<cudnnBackendDescriptor_t> ops;
    ops.reserve(16);
    ops.push_back(make_matmul_op(scope, t_q, t_kt, t_bmm1));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseMul, t_bmm1, t_scale, t_scaled));

    cudnnBackendDescriptor_t t_softmax_in = t_scaled;
    if (key.has_bias) {
        const int64_t bb = key.bias_b;
        const int64_t hb = key.bias_h;
        const int64_t qb = key.bias_q;
        const int64_t kb = key.bias_k;
        if (bb <= 0 || hb <= 0 || qb <= 0 || kb != sk) {
            return result;
        }
        const int64_t bias_dims[4] = {bb, hb, qb, kb};
        const int64_t bias_strides[4] = {hb * qb * kb, qb * kb, kb, 1};
        const int bias_dt = key.bias_is_f32 ? kCudnnDataFloat : key.data_type;
        const int64_t elem_bytes = key.bias_is_f32 ? 4 : 2;
        const int64_t bias_align = ((kb * elem_bytes) % 16 == 0) ? 16 : elem_bytes;
        auto t_bias = make_tensor_desc(
            scope, kUidBias, bias_dt, bias_dims, bias_strides, bias_align, false, false);
        auto t_biased = make_tensor_desc(
            scope, kUidBiasedOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
        if (!t_bias || !t_biased) {
            return result;
        }
        ops.push_back(make_pointwise_op(scope, kCudnnPointwiseAdd, t_softmax_in, t_bias, t_biased));
        t_softmax_in = t_biased;
    }
    if (key.causal) {
        // Matches NVIDIA cudnn-frontend CompositeDiagonalBandMaskNode (bottom-right causal mask:
        // row + (seq_k - seq_q) >= col, simplifying to row >= col when seq_q == seq_k).
        auto t_neg_inf = make_tensor_desc(
            scope, kUidNegInf, kCudnnDataFloat, scalar_dims, scalar_strides, 4, false, true);
        auto t_row_idx = make_tensor_desc(
            scope, kUidRowIdx, kCudnnDataInt32, s_dims, s_strides, 16, true, false);
        auto t_col_idx = make_tensor_desc(
            scope, kUidColIdx, kCudnnDataInt32, s_dims, s_strides, 16, true, false);
        auto t_mask = make_tensor_desc(
            scope, kUidCausalMask, kCudnnDataBoolean, s_dims, s_strides, 16, true, false);
        auto t_masked = make_tensor_desc(
            scope, kUidMaskedOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
        if (!t_neg_inf || !t_row_idx || !t_col_idx || !t_mask || !t_masked) {
            return result;
        }
        ops.push_back(make_pointwise_op_ex(
            scope, kCudnnPointwiseGenIndex, kCudnnDataInt32, 2, t_scaled, nullptr, nullptr, t_row_idx));
        ops.push_back(make_pointwise_op_ex(
            scope, kCudnnPointwiseGenIndex, kCudnnDataInt32, 3, t_scaled, nullptr, nullptr, t_col_idx));

        cudnnBackendDescriptor_t t_row_cmp = t_row_idx;
        if (sq < sk) {
            auto t_seq_k = make_tensor_desc(
                scope, kUidSeqK, kCudnnDataInt32, scalar_dims, scalar_strides, 4, false, true);
            auto t_seq_q = make_tensor_desc(
                scope, kUidSeqQ, kCudnnDataInt32, scalar_dims, scalar_strides, 4, false, true);
            auto t_row_plus_sk = make_tensor_desc(
                scope, kUidRowPlusSk, kCudnnDataInt32, s_dims, s_strides, 16, true, false);
            auto t_row_shifted = make_tensor_desc(
                scope, kUidRowShifted, kCudnnDataInt32, s_dims, s_strides, 16, true, false);
            if (!t_seq_k || !t_seq_q || !t_row_plus_sk || !t_row_shifted) {
                return result;
            }
            ops.push_back(make_pointwise_op_ex(
                scope, kCudnnPointwiseAdd, kCudnnDataInt32, -1, t_row_idx, t_seq_k, nullptr, t_row_plus_sk));
            ops.push_back(make_pointwise_op_ex(
                scope, kCudnnPointwiseSub, kCudnnDataInt32, -1, t_row_plus_sk, t_seq_q, nullptr, t_row_shifted));
            t_row_cmp = t_row_shifted;
        }
        ops.push_back(make_pointwise_op_ex(
            scope, kCudnnPointwiseCmpGe, kCudnnDataBoolean, -1, t_row_cmp, t_col_idx, nullptr, t_mask));
        ops.push_back(make_pointwise_op_ex(
            scope, kCudnnPointwiseBinarySelect, kCudnnDataFloat, -1, t_softmax_in, t_neg_inf, t_mask, t_masked));
        t_softmax_in = t_masked;
    }

    ops.push_back(make_reduction_op(scope, kCudnnReduceTensorMax, t_softmax_in, t_max));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseSub, t_softmax_in, t_max, t_sub));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseExp, t_sub, nullptr, t_exp));
    ops.push_back(make_reduction_op(scope, kCudnnReduceTensorAdd, t_exp, t_sum));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseLog, t_sum, nullptr, t_log));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseAdd, t_max, t_log, t_stats));
    ops.push_back(make_pointwise_op(scope, kCudnnPointwiseDiv, t_exp, t_sum, t_prob));
    ops.push_back(make_matmul_op(scope, t_prob, t_v, t_o));

    for (auto* op : ops) {
        if (op == nullptr) {
            return result;
        }
    }

    auto op_graph = scope.create(kCudnnBackendOpGraphDesc);
    if (op_graph == nullptr ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphHandle, kCudnnTypeHandle, 1, &ds.handle) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphOps, kCudnnTypeBackendDescriptor, static_cast<int64_t>(ops.size()), ops.data()) != kCudnnStatusSuccess ||
        api.backend_finalize(op_graph) != kCudnnStatusSuccess) {
        return result;
    }

    const int heur_modes[2] = {kCudnnHeurModeA, kCudnnHeurModeFallback};
    for (int mode : heur_modes) {
        DescScope heur_scope(api);
        auto heur = heur_scope.create(kCudnnBackendEngineHeurDesc);
        if (heur == nullptr) {
            continue;
        }
        if (api.backend_set_attr(heur, kCudnnAttrEngineHeurOpGraph, kCudnnTypeBackendDescriptor, 1, &op_graph) != kCudnnStatusSuccess ||
            api.backend_set_attr(heur, kCudnnAttrEngineHeurMode, kCudnnTypeHeurMode, 1, &mode) != kCudnnStatusSuccess ||
            api.backend_finalize(heur) != kCudnnStatusSuccess) {
            continue;
        }
        int64_t cfg_count = 0;
        if (api.backend_get_attr(
                heur, kCudnnAttrEngineHeurResults, kCudnnTypeBackendDescriptor, 0, &cfg_count, nullptr) != kCudnnStatusSuccess ||
            cfg_count <= 0) {
            continue;
        }
        if (cfg_count > 16) {
            cfg_count = 16;
        }
        std::vector<cudnnBackendDescriptor_t> cfgs(static_cast<size_t>(cfg_count), nullptr);
        bool alloc_ok = true;
        for (int64_t i = 0; i < cfg_count; ++i) {
            cfgs[static_cast<size_t>(i)] = heur_scope.create(kCudnnBackendEngineCfgDesc);
            if (cfgs[static_cast<size_t>(i)] == nullptr) {
                alloc_ok = false;
                break;
            }
        }
        if (!alloc_ok) {
            continue;
        }
        int64_t returned = 0;
        if (api.backend_get_attr(
                heur,
                kCudnnAttrEngineHeurResults,
                kCudnnTypeBackendDescriptor,
                cfg_count,
                &returned,
                cfgs.data()) != kCudnnStatusSuccess) {
            continue;
        }
        for (int64_t i = 0; i < returned; ++i) {
            cudnnBackendDescriptor_t plan = nullptr;
            if (api.backend_create_desc(kCudnnBackendExecutionPlanDesc, &plan) != kCudnnStatusSuccess ||
                plan == nullptr) {
                continue;
            }
            if (api.backend_set_attr(plan, kCudnnAttrExecPlanHandle, kCudnnTypeHandle, 1, &ds.handle) == kCudnnStatusSuccess &&
                api.backend_set_attr(plan, kCudnnAttrExecPlanEngineConfig, kCudnnTypeBackendDescriptor, 1, &cfgs[static_cast<size_t>(i)]) == kCudnnStatusSuccess &&
                api.backend_finalize(plan) == kCudnnStatusSuccess) {
                int64_t ws_bytes = 0;
                int64_t ws_cnt = 0;
                if (api.backend_get_attr(
                        plan, kCudnnAttrExecPlanWorkspaceSize, kCudnnTypeInt64, 1, &ws_cnt, &ws_bytes) != kCudnnStatusSuccess) {
                    ws_bytes = 0;
                }
                result.plan = plan;
                result.workspace_bytes = ws_bytes > 0 ? ws_bytes : 0;
                result.supported = true;
                return result;
            }
            api.backend_destroy_desc(plan);
        }
    }

    return result;
}

// Build and finalize a cuDNN 9 NHWC Graph Convolution Forward execution plan (CUDNN_DATA_BFLOAT16
// I/O with FP32 accumulation) that unlocks Hopper sm_90 WGMMA and Blackwell sm_100/sm_120 Tensor
// Core NHWC implicit GEMM engines (~500-760 TFLOPS on B200 vs ~60 TFLOPS classic NCHW).
// Performs zero GPU allocations; required workspace bytes are returned in `result.workspace_bytes`
// so the caller supplies a `varena`-backed buffer.
CachedConvPlan build_conv2d_nhwc_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const ConvPlanKey& key) {
    CachedConvPlan result;
    const auto& api = g.api;
    DescScope scope(api);

    const int64_t n = key.n;
    const int64_t c_in = key.c_in;
    const int64_t h_in = key.h_in;
    const int64_t w_in = key.w_in;
    const int64_t c_out = key.c_out;
    const int64_t kh = key.kh;
    const int64_t kw = key.kw;
    const int64_t eff_kh = (kh - 1) * key.dilation_h + 1;
    const int64_t eff_kw = (kw - 1) * key.dilation_w + 1;
    const int64_t h_out = (h_in + 2 * key.pad_h - eff_kh) / key.stride_h + 1;
    const int64_t w_out = (w_in + 2 * key.pad_w - eff_kw) / key.stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return result;
    }

    // Logical dims are [N, C, H, W] and [K, C, R, S]; NHWC/KRSC layout is encoded by strides.
    const int64_t x_dims[4] = {n, c_in, h_in, w_in};
    const int64_t x_strides[4] = {h_in * w_in * c_in, 1, w_in * c_in, c_in};
    const int64_t w_dims[4] = {c_out, c_in, kh, kw};
    const int64_t w_strides[4] = {kh * kw * c_in, 1, kw * c_in, c_in};
    const int64_t y_dims[4] = {n, c_out, h_out, w_out};
    const int64_t y_strides[4] = {h_out * w_out * c_out, 1, w_out * c_out, c_out};

    auto t_x = make_tensor_desc(
        scope, kUidConvX, key.data_type, x_dims, x_strides, key.x_align, false, false);
    auto t_w = make_tensor_desc(
        scope, kUidConvW, key.data_type, w_dims, w_strides, key.w_align, false, false);
    auto t_y = make_tensor_desc(
        scope, kUidConvY, key.data_type, y_dims, y_strides, key.y_align, false, false);
    if (!t_x || !t_w || !t_y) {
        return result;
    }

    auto conv_desc = scope.create(kCudnnBackendConvDesc);
    auto op_conv = scope.create(kCudnnBackendOpConvFwdDesc);
    if (conv_desc == nullptr || op_conv == nullptr) {
        return result;
    }

    const int comp_type = kCudnnDataFloat;
    const int conv_mode = kCudnnCrossCorrelation;
    const int64_t spatial_dims = 2;
    const int64_t pads[2] = {key.pad_h, key.pad_w};
    const int64_t strides[2] = {key.stride_h, key.stride_w};
    const int64_t dilations[2] = {key.dilation_h, key.dilation_w};

    if (api.backend_set_attr(conv_desc, kCudnnAttrConvCompType, kCudnnTypeDataType, 1, &comp_type) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvMode, kCudnnTypeConvMode, 1, &conv_mode) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvSpatialDims, kCudnnTypeInt64, 1, &spatial_dims) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvPrePaddings, kCudnnTypeInt64, 2, pads) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvPostPaddings, kCudnnTypeInt64, 2, pads) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvDilations, kCudnnTypeInt64, 2, dilations) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvFilterStrides, kCudnnTypeInt64, 2, strides) != kCudnnStatusSuccess ||
        api.backend_finalize(conv_desc) != kCudnnStatusSuccess) {
        return result;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdX, kCudnnTypeBackendDescriptor, 1, &t_x) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdW, kCudnnTypeBackendDescriptor, 1, &t_w) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdY, kCudnnTypeBackendDescriptor, 1, &t_y) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdConvDesc, kCudnnTypeBackendDescriptor, 1, &conv_desc) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdAlpha, kCudnnTypeFloat, 1, &alpha) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdBeta, kCudnnTypeFloat, 1, &beta) != kCudnnStatusSuccess ||
        api.backend_finalize(op_conv) != kCudnnStatusSuccess) {
        return result;
    }

    auto op_graph = scope.create(kCudnnBackendOpGraphDesc);
    if (op_graph == nullptr ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphHandle, kCudnnTypeHandle, 1, &ds.handle) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphOps, kCudnnTypeBackendDescriptor, 1, &op_conv) != kCudnnStatusSuccess ||
        api.backend_finalize(op_graph) != kCudnnStatusSuccess) {
        return result;
    }

    const int heur_modes[3] = {kCudnnHeurModeA, kCudnnHeurModeB, kCudnnHeurModeFallback};
    for (int mode : heur_modes) {
        DescScope heur_scope(api);
        auto heur = heur_scope.create(kCudnnBackendEngineHeurDesc);
        if (heur == nullptr) {
            continue;
        }
        if (api.backend_set_attr(heur, kCudnnAttrEngineHeurOpGraph, kCudnnTypeBackendDescriptor, 1, &op_graph) != kCudnnStatusSuccess ||
            api.backend_set_attr(heur, kCudnnAttrEngineHeurMode, kCudnnTypeHeurMode, 1, &mode) != kCudnnStatusSuccess ||
            api.backend_finalize(heur) != kCudnnStatusSuccess) {
            continue;
        }
        int64_t cfg_count = 0;
        if (api.backend_get_attr(
                heur, kCudnnAttrEngineHeurResults, kCudnnTypeBackendDescriptor, 0, &cfg_count, nullptr) != kCudnnStatusSuccess ||
            cfg_count <= 0) {
            continue;
        }
        if (cfg_count > 16) {
            cfg_count = 16;
        }
        std::vector<cudnnBackendDescriptor_t> cfgs(static_cast<size_t>(cfg_count), nullptr);
        bool alloc_ok = true;
        for (int64_t i = 0; i < cfg_count; ++i) {
            cfgs[static_cast<size_t>(i)] = heur_scope.create(kCudnnBackendEngineCfgDesc);
            if (cfgs[static_cast<size_t>(i)] == nullptr) {
                alloc_ok = false;
                break;
            }
        }
        if (!alloc_ok) {
            continue;
        }
        int64_t returned = 0;
        if (api.backend_get_attr(
                heur,
                kCudnnAttrEngineHeurResults,
                kCudnnTypeBackendDescriptor,
                cfg_count,
                &returned,
                cfgs.data()) != kCudnnStatusSuccess) {
            continue;
        }
        for (int64_t i = 0; i < returned; ++i) {
            cudnnBackendDescriptor_t plan = nullptr;
            if (api.backend_create_desc(kCudnnBackendExecutionPlanDesc, &plan) != kCudnnStatusSuccess ||
                plan == nullptr) {
                continue;
            }
            if (api.backend_set_attr(plan, kCudnnAttrExecPlanHandle, kCudnnTypeHandle, 1, &ds.handle) == kCudnnStatusSuccess &&
                api.backend_set_attr(plan, kCudnnAttrExecPlanEngineConfig, kCudnnTypeBackendDescriptor, 1, &cfgs[static_cast<size_t>(i)]) == kCudnnStatusSuccess &&
                api.backend_finalize(plan) == kCudnnStatusSuccess) {
                int64_t ws_bytes = 0;
                int64_t ws_cnt = 0;
                if (api.backend_get_attr(
                        plan, kCudnnAttrExecPlanWorkspaceSize, kCudnnTypeInt64, 1, &ws_cnt, &ws_bytes) != kCudnnStatusSuccess) {
                    ws_bytes = 0;
                }
                result.plan = plan;
                result.workspace_bytes = ws_bytes > 0 ? ws_bytes : 0;
                result.supported = true;
                return result;
            }
            api.backend_destroy_desc(plan);
        }
    }

    return result;
}

int execute_conv2d_nhwc_graph_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const ConvPlanKey& key,
    const void* x_nhwc,
    const void* w_nhwc,
    void* y_nhwc,
    void* caller_ws,
    size_t caller_ws_bytes,
    bool capturing,
    cudaStream_t stream) {
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    auto it = find_conv_plan_locked(g, key);
    if (it == g.conv_plans.end()) {
        if (capturing) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = build_conv2d_nhwc_plan_locked(g, ds, key);
        it = insert_conv_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    void* ws_ptr = nullptr;
    SharedDeviceBufGuard ws_guard;
    const size_t ws_needed =
        it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
    if (ws_needed > 0) {
        if (caller_ws != nullptr && caller_ws_bytes >= ws_needed) {
            ws_ptr = caller_ws;
        } else if (ds.workspace != nullptr && ds.workspace_cap >= ws_needed &&
                   acquire_shared_device_buf_locked(
                       stream, capturing, ds.workspace_last_stream, ds.workspace_done_event)) {
            ws_ptr = ds.workspace;
            ws_guard.arm(stream, capturing, &ds.workspace_last_stream, &ds.workspace_done_event);
        } else {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
        }
    }

    const auto& api = g.api;
    int st = api.set_stream(ds.handle, stream);
    if (st != kCudnnStatusSuccess) {
        char detail[160];
        std::snprintf(
            detail, sizeof(detail),
            "N=%d Cin=%d Hin=%d Win=%d Cout=%d kh=%d kw=%d",
            key.n, key.c_in, key.h_in, key.w_in, key.c_out, key.kh, key.kw);
        log_cudnn_exec_failure(
            api, "conv2d_nhwc", "set_stream", st, key.device, ws_needed, ws_ptr, ds.workspace_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnBackendDescriptor_t vpack = nullptr;
    st = api.backend_create_desc(kCudnnBackendVariantPackDesc, &vpack);
    if (st != kCudnnStatusSuccess || vpack == nullptr) {
        log_cudnn_exec_failure(
            api, "conv2d_nhwc", "create_vpack", st, key.device, ws_needed, ws_ptr, ds.workspace_cap, "");
        return static_cast<int>(cudaErrorUnknown);
    }

    const int64_t uids[3] = {kUidConvX, kUidConvW, kUidConvY};
    void* ptrs[3] = {
        const_cast<void*>(x_nhwc),
        const_cast<void*>(w_nhwc),
        y_nhwc,
    };

    const char* fail_stage = nullptr;
    st = api.backend_set_attr(vpack, kCudnnAttrVariantPackUniqueIds, kCudnnTypeInt64, 3, uids);
    if (st != kCudnnStatusSuccess) {
        fail_stage = "vpack_set_uids";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackDataPtrs, kCudnnTypeVoidPtr, 3, ptrs)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_ptrs";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackWorkspace, kCudnnTypeVoidPtr, 1, &ws_ptr)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_workspace";
    } else if ((st = api.backend_finalize(vpack)) != kCudnnStatusSuccess) {
        fail_stage = "vpack_finalize";
    } else if ((st = api.backend_execute(ds.handle, it->second.plan, vpack)) !=
               kCudnnStatusSuccess) {
        fail_stage = "backend_execute";
    }

    api.backend_destroy_desc(vpack);
    if (fail_stage != nullptr) {
        char detail[160];
        std::snprintf(
            detail, sizeof(detail),
            "N=%d Cin=%d Hin=%d Win=%d Cout=%d kh=%d kw=%d",
            key.n, key.c_in, key.h_in, key.w_in, key.c_out, key.kh, key.kw);
        log_cudnn_exec_failure(
            api, "conv2d_nhwc", fail_stage, st, key.device, ws_needed, ws_ptr, ds.workspace_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaSuccess);
}

int execute_conv2d_classic_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    int tensor_format,
    int data_type,
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    bool capturing,
    cudaStream_t stream) {
    if (!g.api.cnn_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (capturing && !ds.conv_warmed) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const auto& api = g.api;
    if (api.set_stream(ds.handle, stream) != kCudnnStatusSuccess) {
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t c_desc = nullptr;

    auto cleanup = [&]() {
        if (c_desc != nullptr) api.destroy_conv_desc(c_desc);
        if (w_desc != nullptr) api.destroy_filter_desc(w_desc);
        if (y_desc != nullptr) api.destroy_tensor_desc(y_desc);
        if (x_desc != nullptr) api.destroy_tensor_desc(x_desc);
    };

    if (api.create_tensor_desc(&x_desc) != kCudnnStatusSuccess ||
        api.create_tensor_desc(&y_desc) != kCudnnStatusSuccess ||
        api.create_filter_desc(&w_desc) != kCudnnStatusSuccess ||
        api.create_conv_desc(&c_desc) != kCudnnStatusSuccess) {
        cleanup();
        return static_cast<int>(cudaErrorUnknown);
    }

    if (api.set_tensor_4d_desc(x_desc, tensor_format, data_type, n, c_in, h_in, w_in) !=
            kCudnnStatusSuccess ||
        api.set_tensor_4d_desc(y_desc, tensor_format, data_type, n, c_out, h_out, w_out) !=
            kCudnnStatusSuccess ||
        api.set_filter_4d_desc(w_desc, data_type, tensor_format, c_out, c_in, kh, kw) !=
            kCudnnStatusSuccess ||
        api.set_conv_2d_desc(
            c_desc,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            kCudnnCrossCorrelation,
            kCudnnDataFloat) != kCudnnStatusSuccess) {
        cleanup();
        return static_cast<int>(cudaErrorNotSupported);
    }
    (void)api.set_conv_math_type(c_desc, kCudnnTensorOpMath);

    int algo = kCudnnConvFwdImplicitPrecompGemm;
    size_t ws_needed = 0;
    bool algo_ok =
        api.get_conv_fwd_ws_size(ds.handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed) ==
            kCudnnStatusSuccess &&
        ws_needed <= workspace_bytes &&
        (ws_needed == 0 || workspace != nullptr);
    if (!algo_ok) {
        algo = kCudnnConvFwdImplicitGemm;
        ws_needed = 0;
        algo_ok =
            api.get_conv_fwd_ws_size(ds.handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed) ==
                kCudnnStatusSuccess &&
            ws_needed <= workspace_bytes &&
            (ws_needed == 0 || workspace != nullptr);
    }
    if (!algo_ok) {
        cleanup();
        return static_cast<int>(cudaErrorNotSupported);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int status = api.conv_forward(
        ds.handle,
        &alpha,
        x_desc,
        x,
        w_desc,
        w,
        c_desc,
        algo,
        ws_needed > 0 ? workspace : nullptr,
        ws_needed,
        &beta,
        y_desc,
        y);
    cleanup();
    if (status == kCudnnStatusSuccess) {
        if (!capturing) {
            ds.conv_warmed = true;
        }
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(cudaErrorNotSupported);
}

int64_t sdpa_workspace_bytes_impl(
    int data_type,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    bool causal) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return -1;
    }
    if (causal && seq_q > seq_k) {
        return -1;
    }
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return -1;
    }
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return -1;
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const SdpaPlanKey key{
        dev,
        data_type,
        batch,
        heads,
        heads,
        seq_q,
        seq_k,
        head_dim,
        static_cast<int64_t>(seq_q) * eff_q,
        eff_q,
        static_cast<int64_t>(seq_k) * eff_k,
        eff_k,
        static_cast<int64_t>(seq_k) * eff_v,
        eff_v,
        static_cast<int64_t>(seq_q) * eff_o,
        eff_o,
        causal,
        false,
        0,
        0,
        0,
        0,
        false,
    };
    auto it = find_sdpa_plan_locked(g, key);
    if (it == g.sdpa_plans.end()) {
        auto built = build_sdpa_plan_locked(g, *ds, key);
        it = insert_sdpa_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return -1;
    }
    return it->second.workspace_bytes > 0 ? it->second.workspace_bytes : 0;
}

int prepare_sdpa_impl(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    bool causal) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (causal && seq_q > seq_k) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t ws = sdpa_workspace_bytes_impl(
        kCudnnDataBfloat16,
        batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, causal);
    return ws >= 0 ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorNotSupported);
}

int execute_sdpa_ex_impl(
    int data_type,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int h_q,
    int h_kv,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_batch_stride,
    int64_t q_seq_stride,
    int64_t k_batch_stride,
    int64_t k_seq_stride,
    int64_t v_batch_stride,
    int64_t v_seq_stride,
    int64_t o_batch_stride,
    int64_t o_seq_stride,
    float scale,
    bool causal,
    const void* bias,
    int bias_b,
    int bias_h,
    int bias_q,
    int bias_k,
    bool bias_is_f32,
    void* caller_ws,
    size_t caller_ws_bytes,
    cudaStream_t stream) {
    if (batch <= 0 || h_q <= 0 || h_kv <= 0 || (h_q % h_kv) != 0 ||
        seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (causal && seq_q > seq_k) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const bool has_bias = bias != nullptr;
    if (has_bias) {
        const size_t elem_bytes = bias_is_f32 ? 4u : 2u;
        const size_t req_align =
            (bias_k > 0 && ((static_cast<size_t>(bias_k) * elem_bytes) % 16u == 0u))
                ? 16u
                : elem_bytes;
        if (bias_b <= 0 || bias_h <= 0 || bias_q <= 0 || bias_k != seq_k ||
            (reinterpret_cast<uintptr_t>(bias) % req_align) != 0u) {
            return static_cast<int>(cudaErrorNotSupported);
        }
    }
    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q) |
        reinterpret_cast<uintptr_t>(k) |
        reinterpret_cast<uintptr_t>(v) |
        reinterpret_cast<uintptr_t>(out);
    if ((ptr_align & 15u) != 0u) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t default_q_stride = static_cast<int64_t>(h_q) * head_dim;
    const int64_t default_kv_stride = static_cast<int64_t>(h_kv) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_q_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_kv_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_kv_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_q_stride;
    const int64_t eff_qb = q_batch_stride >= 0 ? q_batch_stride : static_cast<int64_t>(seq_q) * eff_q;
    const int64_t eff_kb = k_batch_stride >= 0 ? k_batch_stride : static_cast<int64_t>(seq_k) * eff_k;
    const int64_t eff_vb = v_batch_stride >= 0 ? v_batch_stride : static_cast<int64_t>(seq_k) * eff_v;
    const int64_t eff_ob = o_batch_stride >= 0 ? o_batch_stride : static_cast<int64_t>(seq_q) * eff_o;
    if ((eff_q & 7) != 0 || (eff_k & 7) != 0 || (eff_v & 7) != 0 || (eff_o & 7) != 0 ||
        (eff_qb & 7) != 0 || (eff_kb & 7) != 0 || (eff_vb & 7) != 0 || (eff_ob & 7) != 0) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const SdpaPlanKey key{
        dev,
        data_type,
        batch,
        h_q,
        h_kv,
        seq_q,
        seq_k,
        head_dim,
        eff_qb,
        eff_q,
        eff_kb,
        eff_k,
        eff_vb,
        eff_v,
        eff_ob,
        eff_o,
        causal,
        has_bias,
        has_bias ? bias_b : 0,
        has_bias ? bias_h : 0,
        has_bias ? bias_q : 0,
        has_bias ? bias_k : 0,
        has_bias && bias_is_f32,
    };
    auto it = find_sdpa_plan_locked(g, key);
    if (it == g.sdpa_plans.end()) {
        if (capturing) {
            // Never finalize new cuDNN plans during CUDA Graph capture.
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = build_sdpa_plan_locked(g, *ds, key);
        it = insert_sdpa_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const size_t ws_needed =
        it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
    void* ws_ptr = nullptr;
    SharedDeviceBufGuard ws_guard;
    if (ws_needed > 0) {
        if (caller_ws != nullptr && caller_ws_bytes >= ws_needed) {
            ws_ptr = caller_ws;
        } else if (ds->workspace != nullptr && ds->workspace_cap >= ws_needed &&
                   acquire_shared_device_buf_locked(
                       stream, capturing, ds->workspace_last_stream, ds->workspace_done_event)) {
            ws_ptr = ds->workspace;
            ws_guard.arm(stream, capturing, &ds->workspace_last_stream, &ds->workspace_done_event);
        } else {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
        }
    }

    const size_t ws_cap =
        (caller_ws != nullptr && ws_ptr == caller_ws) ? caller_ws_bytes : ds->workspace_cap;
    const auto& api = g.api;
    const char* op_name = (data_type == kCudnnDataHalf)
        ? (causal ? "sdpa_causal_f16" : "sdpa_f16_ex")
        : (causal ? "sdpa_causal_bf16" : "sdpa_bf16_ex");
    int st = api.set_stream(ds->handle, stream);
    if (st != kCudnnStatusSuccess) {
        char detail[192];
        std::snprintf(
            detail, sizeof(detail),
            "B=%d Hq=%d Hkv=%d Sq=%d Sk=%d D=%d causal=%d bias=%d",
            batch, h_q, h_kv, seq_q, seq_k, head_dim, causal ? 1 : 0, has_bias ? 1 : 0);
        log_cudnn_exec_failure(
            api, op_name, "set_stream", st, dev, ws_needed, ws_ptr, ws_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnBackendDescriptor_t vpack = nullptr;
    st = api.backend_create_desc(kCudnnBackendVariantPackDesc, &vpack);
    if (st != kCudnnStatusSuccess || vpack == nullptr) {
        log_cudnn_exec_failure(
            api, op_name, "create_vpack", st, dev, ws_needed, ws_ptr, ws_cap, "");
        return static_cast<int>(cudaErrorUnknown);
    }

    float neg_inf = (api.version < 91000)
        ? std::numeric_limits<float>::lowest()
        : -std::numeric_limits<float>::infinity();
    int32_t seq_k_i32 = static_cast<int32_t>(seq_k);
    int32_t seq_q_i32 = static_cast<int32_t>(seq_q);

    int64_t uids[9] = {kUidQ, kUidK, kUidV, kUidScale, kUidO, 0, 0, 0, 0};
    void* ptrs[9] = {
        const_cast<void*>(q),
        const_cast<void*>(k),
        const_cast<void*>(v),
        &eff_scale,
        out,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    int64_t num_ptrs = 5;
    if (has_bias) {
        uids[num_ptrs] = kUidBias;
        ptrs[num_ptrs] = const_cast<void*>(bias);
        ++num_ptrs;
    }
    if (causal) {
        uids[num_ptrs] = kUidNegInf;
        ptrs[num_ptrs] = &neg_inf;
        ++num_ptrs;
        if (seq_q < seq_k) {
            uids[num_ptrs] = kUidSeqK;
            ptrs[num_ptrs] = &seq_k_i32;
            ++num_ptrs;
            uids[num_ptrs] = kUidSeqQ;
            ptrs[num_ptrs] = &seq_q_i32;
            ++num_ptrs;
        }
    }

    const char* fail_stage = nullptr;
    st = api.backend_set_attr(
        vpack, kCudnnAttrVariantPackUniqueIds, kCudnnTypeInt64, num_ptrs, uids);
    if (st != kCudnnStatusSuccess) {
        fail_stage = "vpack_set_uids";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackDataPtrs, kCudnnTypeVoidPtr, num_ptrs, ptrs)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_ptrs";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackWorkspace, kCudnnTypeVoidPtr, 1, &ws_ptr)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_workspace";
    } else if ((st = api.backend_finalize(vpack)) != kCudnnStatusSuccess) {
        fail_stage = "vpack_finalize";
    } else if ((st = api.backend_execute(ds->handle, it->second.plan, vpack)) !=
               kCudnnStatusSuccess) {
        fail_stage = "backend_execute";
    }

    api.backend_destroy_desc(vpack);
    if (fail_stage != nullptr) {
        char detail[192];
        std::snprintf(
            detail, sizeof(detail),
            "B=%d Hq=%d Hkv=%d Sq=%d Sk=%d D=%d causal=%d bias=%d",
            batch, h_q, h_kv, seq_q, seq_k, head_dim, causal ? 1 : 0, has_bias ? 1 : 0);
        log_cudnn_exec_failure(
            api, op_name, fail_stage, st, dev, ws_needed, ws_ptr, ws_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaSuccess);
}

int execute_sdpa_impl(
    int data_type,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    bool causal,
    cudaStream_t stream) {
    return execute_sdpa_ex_impl(
        data_type, q, k, v, out, batch, heads, heads, seq_q, seq_k, head_dim,
        -1, q_seq_stride, -1, k_seq_stride, -1, v_seq_stride, -1, o_seq_stride,
        scale, causal, nullptr, 0, 0, 0, 0, false, nullptr, 0, stream);
}

int execute_conv2d_nhwc_impl(
    int data_type,
    const void* x_nhwc,
    const void* w_nhwc,
    void* y_nhwc,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 ||
        stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kh = (kh - 1) * dilation_h + 1;
    const int eff_kw = (kw - 1) * dilation_w + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    if (g.api.graph_ready) {
        const ConvPlanKey key{
            dev, data_type, n, c_in, h_in, w_in, c_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
            align_for_nhwc(c_in, reinterpret_cast<uintptr_t>(x_nhwc)),
            align_for_nhwc(c_in, reinterpret_cast<uintptr_t>(w_nhwc)),
            align_for_nhwc(c_out, reinterpret_cast<uintptr_t>(y_nhwc)),
        };
        const int rc = execute_conv2d_nhwc_graph_locked(
            g, *ds, key, x_nhwc, w_nhwc, y_nhwc, workspace, workspace_bytes, capturing, stream);
        if (rc == static_cast<int>(cudaSuccess) ||
            rc == static_cast<int>(cudaErrorMemoryAllocation)) {
            return rc;
        }
    }

    return execute_conv2d_classic_locked(
        g, *ds, kCudnnTensorNhwc, data_type,
        x_nhwc, w_nhwc, y_nhwc,
        n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, capturing, stream);
}

int execute_conv2d_nchw_impl(
    int data_type,
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* nhwc_scratch,
    size_t nhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 ||
        stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kh = (kh - 1) * dilation_h + 1;
    const int eff_kw = (kw - 1) * dilation_w + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    // Fast path: NHWC cuDNN 9 Graph Conv2d with bank-conflict-free 32x32 tiled BF16 transposes.
    if (g.api.graph_ready) {
        const size_t x_bytes = align_up_256(static_cast<size_t>(n) * c_in * h_in * w_in * 2u);
        const size_t w_bytes = align_up_256(static_cast<size_t>(c_out) * c_in * kh * kw * 2u);
        const size_t y_bytes = align_up_256(static_cast<size_t>(n) * c_out * h_out * w_out * 2u);
        const size_t scratch_needed = x_bytes + w_bytes + y_bytes;

        const int x_align = align_for_nhwc(c_in, 0);
        const int y_align = align_for_nhwc(c_out, 0);
        const ConvPlanKey key{
            dev, data_type, n, c_in, h_in, w_in, c_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
            x_align, x_align, y_align,
        };

        auto it = find_conv_plan_locked(g, key);
        if (it == g.conv_plans.end() && !capturing) {
            auto built = build_conv2d_nhwc_plan_locked(g, *ds, key);
            it = insert_conv_plan_locked(g, key, built);
        }
        if (it != g.conv_plans.end() && it->second.supported && it->second.plan != nullptr) {
            const size_t ws_needed =
                it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
            void* scratch_base = nullptr;
            void* conv_ws = workspace;
            size_t conv_ws_bytes = workspace_bytes;
            SharedDeviceBufGuard scratch_guard;
            if (nhwc_scratch != nullptr && nhwc_scratch_bytes >= scratch_needed) {
                scratch_base = nhwc_scratch;
            } else if (workspace != nullptr && workspace_bytes >= scratch_needed + ws_needed) {
                scratch_base = workspace;
                conv_ws = static_cast<uint8_t*>(workspace) + scratch_needed;
                conv_ws_bytes = workspace_bytes - scratch_needed;
            } else if (ds->conv_nhwc_scratch != nullptr &&
                       ds->conv_nhwc_scratch_cap >= scratch_needed &&
                       acquire_shared_device_buf_locked(
                           stream,
                           capturing,
                           ds->conv_scratch_last_stream,
                           ds->conv_scratch_done_event)) {
                scratch_base = ds->conv_nhwc_scratch;
                scratch_guard.arm(
                    stream, capturing, &ds->conv_scratch_last_stream, &ds->conv_scratch_done_event);
            } else if (!capturing) {
                return static_cast<int>(cudaErrorMemoryAllocation);
            }

            if (scratch_base != nullptr) {
                auto* base = static_cast<uint8_t*>(scratch_base);
                void* x_nhwc = base;
                void* w_nhwc_buf = base + x_bytes;
                void* y_nhwc = base + x_bytes + w_bytes;

                const bool skip_w_transpose =
                    (kh == 1 && kw == 1 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
                const void* w_nhwc = skip_w_transpose ? w : w_nhwc_buf;

                const cudaError_t tx_err = launch_batched_transpose_bf16(
                    x, x_nhwc, n, c_in, static_cast<int64_t>(h_in) * w_in, stream);
                cudaError_t tw_err = cudaSuccess;
                if (tx_err == cudaSuccess && !skip_w_transpose) {
                    tw_err = launch_batched_transpose_bf16(
                        w, w_nhwc_buf, c_out, c_in, static_cast<int64_t>(kh) * kw, stream);
                }
                if (tx_err == cudaSuccess && tw_err == cudaSuccess) {
                    const int conv_rc = execute_conv2d_nhwc_graph_locked(
                        g, *ds, key, x_nhwc, w_nhwc, y_nhwc,
                        conv_ws, conv_ws_bytes, capturing, stream);
                    if (conv_rc == static_cast<int>(cudaSuccess)) {
                        const cudaError_t ty_err = launch_batched_transpose_bf16(
                            y_nhwc, y, n, static_cast<int64_t>(h_out) * w_out, c_out, stream);
                        if (ty_err == cudaSuccess) {
                            return static_cast<int>(cudaSuccess);
                        }
                    } else if (conv_rc == static_cast<int>(cudaErrorMemoryAllocation)) {
                        return conv_rc;
                    }
                }
            }
        }
    }

    // Fallback: classic cuDNN CNN NCHW Tensor Core Conv2d.
    return execute_conv2d_classic_locked(
        g, *ds, kCudnnTensorNchw, data_type,
        x, w, y,
        n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, capturing, stream);
}

// ---------------------------------------------------------------------------
// Native cuDNN 9 Graph 5D Conv3d (NDHWC BF16 + FP32, asymmetric causal padding)
// ---------------------------------------------------------------------------

CachedConv3dPlan build_conv3d_ndhwc_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const Conv3dPlanKey& key) {
    CachedConv3dPlan result;
    const auto& api = g.api;
    DescScope scope(api);

    const int64_t n = key.n;
    const int64_t c_in = key.c_in;
    const int64_t d_in = key.d_in;
    const int64_t h_in = key.h_in;
    const int64_t w_in = key.w_in;
    const int64_t c_out = key.c_out;
    const int64_t kt = key.kt;
    const int64_t kh = key.kh;
    const int64_t kw = key.kw;

    const int64_t eff_kt = (kt - 1) * key.dilation_t + 1;
    const int64_t eff_kh = (kh - 1) * key.dilation_h + 1;
    const int64_t eff_kw = (kw - 1) * key.dilation_w + 1;
    const int64_t d_out = (d_in + key.pad_t_left + key.pad_t_right - eff_kt) / key.stride_t + 1;
    const int64_t h_out = (h_in + 2 * key.pad_h - eff_kh) / key.stride_h + 1;
    const int64_t w_out = (w_in + 2 * key.pad_w - eff_kw) / key.stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) {
        return result;
    }

    // Logical 5D dims are [N, C, D, H, W] and [K, C, T, R, S]; NDHWC / KTRSC layout via strides.
    const int64_t x_dims[5] = {n, c_in, d_in, h_in, w_in};
    const int64_t x_strides[5] = {
        d_in * h_in * w_in * c_in,
        1,
        h_in * w_in * c_in,
        w_in * c_in,
        c_in,
    };
    const int64_t w_dims[5] = {c_out, c_in, kt, kh, kw};
    const int64_t w_strides[5] = {
        kt * kh * kw * c_in,
        1,
        kh * kw * c_in,
        kw * c_in,
        c_in,
    };
    const int64_t y_dims[5] = {n, c_out, d_out, h_out, w_out};
    const int64_t y_strides[5] = {
        d_out * h_out * w_out * c_out,
        1,
        h_out * w_out * c_out,
        w_out * c_out,
        c_out,
    };

    auto t_x = make_tensor_desc_nd(
        scope, kUidConvX, key.data_type, 5, x_dims, x_strides, key.x_align, false, false);
    auto t_w = make_tensor_desc_nd(
        scope, kUidConvW, key.data_type, 5, w_dims, w_strides, key.w_align, false, false);
    auto t_y = make_tensor_desc_nd(
        scope, kUidConvY, key.data_type, 5, y_dims, y_strides, key.y_align, false, false);
    if (!t_x || !t_w || !t_y) {
        return result;
    }

    auto conv_desc = scope.create(kCudnnBackendConvDesc);
    auto op_conv = scope.create(kCudnnBackendOpConvFwdDesc);
    if (conv_desc == nullptr || op_conv == nullptr) {
        return result;
    }

    const int comp_type = kCudnnDataFloat;
    const int conv_mode = kCudnnCrossCorrelation;
    const int64_t spatial_dims = 3;
    const int64_t pre_pads[3] = {key.pad_t_left, key.pad_h, key.pad_w};
    const int64_t post_pads[3] = {key.pad_t_right, key.pad_h, key.pad_w};
    const int64_t strides[3] = {key.stride_t, key.stride_h, key.stride_w};
    const int64_t dilations[3] = {key.dilation_t, key.dilation_h, key.dilation_w};

    if (api.backend_set_attr(conv_desc, kCudnnAttrConvCompType, kCudnnTypeDataType, 1, &comp_type) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvMode, kCudnnTypeConvMode, 1, &conv_mode) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvSpatialDims, kCudnnTypeInt64, 1, &spatial_dims) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvPrePaddings, kCudnnTypeInt64, 3, pre_pads) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvPostPaddings, kCudnnTypeInt64, 3, post_pads) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvDilations, kCudnnTypeInt64, 3, dilations) != kCudnnStatusSuccess ||
        api.backend_set_attr(conv_desc, kCudnnAttrConvFilterStrides, kCudnnTypeInt64, 3, strides) != kCudnnStatusSuccess ||
        api.backend_finalize(conv_desc) != kCudnnStatusSuccess) {
        return result;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdX, kCudnnTypeBackendDescriptor, 1, &t_x) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdW, kCudnnTypeBackendDescriptor, 1, &t_w) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdY, kCudnnTypeBackendDescriptor, 1, &t_y) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdConvDesc, kCudnnTypeBackendDescriptor, 1, &conv_desc) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdAlpha, kCudnnTypeFloat, 1, &alpha) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_conv, kCudnnAttrOpConvFwdBeta, kCudnnTypeFloat, 1, &beta) != kCudnnStatusSuccess ||
        api.backend_finalize(op_conv) != kCudnnStatusSuccess) {
        return result;
    }

    auto op_graph = scope.create(kCudnnBackendOpGraphDesc);
    if (op_graph == nullptr ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphHandle, kCudnnTypeHandle, 1, &ds.handle) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphOps, kCudnnTypeBackendDescriptor, 1, &op_conv) != kCudnnStatusSuccess ||
        api.backend_finalize(op_graph) != kCudnnStatusSuccess) {
        return result;
    }

    const int heur_modes[3] = {kCudnnHeurModeA, kCudnnHeurModeB, kCudnnHeurModeFallback};
    for (int mode : heur_modes) {
        DescScope heur_scope(api);
        auto heur = heur_scope.create(kCudnnBackendEngineHeurDesc);
        if (heur == nullptr) {
            continue;
        }
        if (api.backend_set_attr(heur, kCudnnAttrEngineHeurOpGraph, kCudnnTypeBackendDescriptor, 1, &op_graph) != kCudnnStatusSuccess ||
            api.backend_set_attr(heur, kCudnnAttrEngineHeurMode, kCudnnTypeHeurMode, 1, &mode) != kCudnnStatusSuccess ||
            api.backend_finalize(heur) != kCudnnStatusSuccess) {
            continue;
        }
        int64_t cfg_count = 0;
        if (api.backend_get_attr(
                heur, kCudnnAttrEngineHeurResults, kCudnnTypeBackendDescriptor, 0, &cfg_count, nullptr) != kCudnnStatusSuccess ||
            cfg_count <= 0) {
            continue;
        }
        if (cfg_count > 16) {
            cfg_count = 16;
        }
        std::vector<cudnnBackendDescriptor_t> cfgs(static_cast<size_t>(cfg_count), nullptr);
        bool alloc_ok = true;
        for (int64_t i = 0; i < cfg_count; ++i) {
            cfgs[static_cast<size_t>(i)] = heur_scope.create(kCudnnBackendEngineCfgDesc);
            if (cfgs[static_cast<size_t>(i)] == nullptr) {
                alloc_ok = false;
                break;
            }
        }
        if (!alloc_ok) {
            continue;
        }
        int64_t returned = 0;
        if (api.backend_get_attr(
                heur,
                kCudnnAttrEngineHeurResults,
                kCudnnTypeBackendDescriptor,
                cfg_count,
                &returned,
                cfgs.data()) != kCudnnStatusSuccess) {
            continue;
        }
        for (int64_t i = 0; i < returned; ++i) {
            cudnnBackendDescriptor_t plan = nullptr;
            if (api.backend_create_desc(kCudnnBackendExecutionPlanDesc, &plan) != kCudnnStatusSuccess ||
                plan == nullptr) {
                continue;
            }
            if (api.backend_set_attr(plan, kCudnnAttrExecPlanHandle, kCudnnTypeHandle, 1, &ds.handle) == kCudnnStatusSuccess &&
                api.backend_set_attr(plan, kCudnnAttrExecPlanEngineConfig, kCudnnTypeBackendDescriptor, 1, &cfgs[static_cast<size_t>(i)]) == kCudnnStatusSuccess &&
                api.backend_finalize(plan) == kCudnnStatusSuccess) {
                int64_t ws_bytes = 0;
                int64_t ws_cnt = 0;
                if (api.backend_get_attr(
                        plan, kCudnnAttrExecPlanWorkspaceSize, kCudnnTypeInt64, 1, &ws_cnt, &ws_bytes) != kCudnnStatusSuccess) {
                    ws_bytes = 0;
                }
                result.plan = plan;
                result.workspace_bytes = ws_bytes > 0 ? ws_bytes : 0;
                result.supported = true;
                return result;
            }
            api.backend_destroy_desc(plan);
        }
    }

    return result;
}

int execute_conv3d_ndhwc_graph_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const Conv3dPlanKey& key,
    const void* x_ndhwc,
    const void* w_ndhwc,
    void* y_ndhwc,
    void* caller_ws,
    size_t caller_ws_bytes,
    bool capturing,
    cudaStream_t stream) {
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    auto it = find_conv3d_plan_locked(g, key);
    if (it == g.conv3d_plans.end()) {
        if (capturing) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = build_conv3d_ndhwc_plan_locked(g, ds, key);
        it = insert_conv3d_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    void* ws_ptr = nullptr;
    SharedDeviceBufGuard ws_guard;
    const size_t ws_needed =
        it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
    if (ws_needed > 0) {
        if (caller_ws != nullptr && caller_ws_bytes >= ws_needed) {
            ws_ptr = caller_ws;
        } else if (ds.workspace != nullptr && ds.workspace_cap >= ws_needed &&
                   acquire_shared_device_buf_locked(
                       stream, capturing, ds.workspace_last_stream, ds.workspace_done_event)) {
            ws_ptr = ds.workspace;
            ws_guard.arm(stream, capturing, &ds.workspace_last_stream, &ds.workspace_done_event);
        } else {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
        }
    }

    const auto& api = g.api;
    int st = api.set_stream(ds.handle, stream);
    if (st != kCudnnStatusSuccess) {
        char detail[192];
        std::snprintf(
            detail, sizeof(detail),
            "N=%d Cin=%d Din=%d Hin=%d Win=%d Cout=%d kt=%d kh=%d kw=%d",
            key.n, key.c_in, key.d_in, key.h_in, key.w_in, key.c_out, key.kt, key.kh, key.kw);
        log_cudnn_exec_failure(
            api, "conv3d_ndhwc", "set_stream", st, key.device, ws_needed, ws_ptr, ds.workspace_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnBackendDescriptor_t vpack = nullptr;
    st = api.backend_create_desc(kCudnnBackendVariantPackDesc, &vpack);
    if (st != kCudnnStatusSuccess || vpack == nullptr) {
        log_cudnn_exec_failure(
            api, "conv3d_ndhwc", "create_vpack", st, key.device, ws_needed, ws_ptr, ds.workspace_cap, "");
        return static_cast<int>(cudaErrorUnknown);
    }

    const int64_t uids[3] = {kUidConvX, kUidConvW, kUidConvY};
    void* ptrs[3] = {
        const_cast<void*>(x_ndhwc),
        const_cast<void*>(w_ndhwc),
        y_ndhwc,
    };

    const char* fail_stage = nullptr;
    st = api.backend_set_attr(vpack, kCudnnAttrVariantPackUniqueIds, kCudnnTypeInt64, 3, uids);
    if (st != kCudnnStatusSuccess) {
        fail_stage = "vpack_set_uids";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackDataPtrs, kCudnnTypeVoidPtr, 3, ptrs)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_ptrs";
    } else if ((st = api.backend_set_attr(
                    vpack, kCudnnAttrVariantPackWorkspace, kCudnnTypeVoidPtr, 1, &ws_ptr)) !=
               kCudnnStatusSuccess) {
        fail_stage = "vpack_set_workspace";
    } else if ((st = api.backend_finalize(vpack)) != kCudnnStatusSuccess) {
        fail_stage = "vpack_finalize";
    } else if ((st = api.backend_execute(ds.handle, it->second.plan, vpack)) !=
               kCudnnStatusSuccess) {
        fail_stage = "backend_execute";
    }

    api.backend_destroy_desc(vpack);
    if (fail_stage != nullptr) {
        char detail[192];
        std::snprintf(
            detail, sizeof(detail),
            "N=%d Cin=%d Din=%d Hin=%d Win=%d Cout=%d kt=%d kh=%d kw=%d",
            key.n, key.c_in, key.d_in, key.h_in, key.w_in, key.c_out, key.kt, key.kh, key.kw);
        log_cudnn_exec_failure(
            api, "conv3d_ndhwc", fail_stage, st, key.device, ws_needed, ws_ptr, ds.workspace_cap, detail);
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaSuccess);
}

int execute_conv3d_ndhwc_impl(
    const void* x_ndhwc,
    const void* w_ndhwc,
    void* y_ndhwc,
    int data_type,
    size_t elem_bytes,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (x_ndhwc == nullptr || w_ndhwc == nullptr || y_ndhwc == nullptr ||
        n <= 0 || c_in <= 0 || d_in <= 0 || h_in <= 0 || w_in <= 0 ||
        c_out <= 0 || kt <= 0 || kh <= 0 || kw <= 0 ||
        stride_t <= 0 || stride_h <= 0 || stride_w <= 0 ||
        pad_t_left < 0 || pad_t_right < 0 || pad_h < 0 || pad_w < 0 ||
        dilation_t <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t eff_kt = static_cast<int64_t>(kt - 1) * dilation_t + 1;
    const int64_t eff_kh = static_cast<int64_t>(kh - 1) * dilation_h + 1;
    const int64_t eff_kw = static_cast<int64_t>(kw - 1) * dilation_w + 1;
    const int64_t d_out = (static_cast<int64_t>(d_in) + pad_t_left + pad_t_right - eff_kt) / stride_t + 1;
    const int64_t h_out = (static_cast<int64_t>(h_in) + 2LL * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(w_in) + 2LL * pad_w - eff_kw) / stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const Conv3dPlanKey key{
        dev, data_type, n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        align_for_ndhwc(c_in, elem_bytes, reinterpret_cast<uintptr_t>(x_ndhwc)),
        align_for_ndhwc(c_in, elem_bytes, reinterpret_cast<uintptr_t>(w_ndhwc)),
        align_for_ndhwc(c_out, elem_bytes, reinterpret_cast<uintptr_t>(y_ndhwc)),
    };
    return execute_conv3d_ndhwc_graph_locked(
        g, *ds, key, x_ndhwc, w_ndhwc, y_ndhwc, workspace, workspace_bytes, capturing, stream);
}

int execute_conv3d_ncdhw_impl(
    const void* x,
    const void* w,
    void* y,
    int data_type,
    size_t elem_bytes,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* ndhwc_scratch,
    size_t ndhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (x == nullptr || w == nullptr || y == nullptr ||
        n <= 0 || c_in <= 0 || d_in <= 0 || h_in <= 0 || w_in <= 0 ||
        c_out <= 0 || kt <= 0 || kh <= 0 || kw <= 0 ||
        stride_t <= 0 || stride_h <= 0 || stride_w <= 0 ||
        pad_t_left < 0 || pad_t_right < 0 || pad_h < 0 || pad_w < 0 ||
        dilation_t <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t eff_kt = static_cast<int64_t>(kt - 1) * dilation_t + 1;
    const int64_t eff_kh = static_cast<int64_t>(kh - 1) * dilation_h + 1;
    const int64_t eff_kw = static_cast<int64_t>(kw - 1) * dilation_w + 1;
    const int64_t d_out = (static_cast<int64_t>(d_in) + pad_t_left + pad_t_right - eff_kt) / stride_t + 1;
    const int64_t h_out = (static_cast<int64_t>(h_in) + 2LL * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(w_in) + 2LL * pad_w - eff_kw) / stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const size_t x_bytes = align_up_256(
        static_cast<size_t>(n) * c_in * d_in * h_in * w_in * elem_bytes);
    const size_t w_bytes = align_up_256(
        static_cast<size_t>(c_out) * c_in * kt * kh * kw * elem_bytes);
    const size_t y_bytes = align_up_256(
        static_cast<size_t>(n) * c_out * static_cast<size_t>(d_out) *
        static_cast<size_t>(h_out) * static_cast<size_t>(w_out) * elem_bytes);
    const size_t scratch_needed = x_bytes + w_bytes + y_bytes;

    const int x_align = align_for_ndhwc(c_in, elem_bytes, 0);
    const int y_align = align_for_ndhwc(c_out, elem_bytes, 0);
    const Conv3dPlanKey key{
        dev, data_type, n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        x_align, x_align, y_align,
    };

    auto it = find_conv3d_plan_locked(g, key);
    if (it == g.conv3d_plans.end() && !capturing) {
        auto built = build_conv3d_ndhwc_plan_locked(g, *ds, key);
        it = insert_conv3d_plan_locked(g, key, built);
    }
    if (it == g.conv3d_plans.end() || !it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const size_t ws_needed =
        it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
    void* scratch_base = nullptr;
    void* conv_ws = workspace;
    size_t conv_ws_bytes = workspace_bytes;
    bool using_shared_scratch = false;
    if (ndhwc_scratch != nullptr && ndhwc_scratch_bytes >= scratch_needed) {
        scratch_base = ndhwc_scratch;
    } else if (workspace != nullptr && workspace_bytes >= scratch_needed + ws_needed) {
        scratch_base = workspace;
        conv_ws = static_cast<uint8_t*>(workspace) + scratch_needed;
        conv_ws_bytes = workspace_bytes - scratch_needed;
    } else if (ds->conv_nhwc_scratch != nullptr && ds->conv_nhwc_scratch_cap >= scratch_needed) {
        scratch_base = ds->conv_nhwc_scratch;
        using_shared_scratch = true;
    } else {
        return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
    }

    // Verify cuDNN execution workspace capacity BEFORE acquiring/launching NCDHW -> NDHWC
    // transposes so an undersized workspace returns `cudaErrorMemoryAllocation` immediately.
    if (ws_needed > 0) {
        const bool caller_ws_ok = (conv_ws != nullptr && conv_ws_bytes >= ws_needed);
        const bool device_ws_ok =
            (ds->workspace != nullptr && ds->workspace_cap >= ws_needed &&
             (!capturing || ds->workspace_last_stream == nullptr ||
              ds->workspace_last_stream == stream));
        if (!caller_ws_ok && !device_ws_ok) {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
        }
    }

    SharedDeviceBufGuard scratch_guard;
    if (using_shared_scratch) {
        if (!acquire_shared_device_buf_locked(
                stream, capturing, ds->conv_scratch_last_stream, ds->conv_scratch_done_event)) {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorUnknown);
        }
        scratch_guard.arm(
            stream, capturing, &ds->conv_scratch_last_stream, &ds->conv_scratch_done_event);
    }

    auto* base = static_cast<uint8_t*>(scratch_base);
    void* x_ndhwc = base;
    void* w_ndhwc_buf = base + x_bytes;
    void* y_ndhwc = base + x_bytes + w_bytes;

    const bool skip_w_transpose =
        (kt == 1 && kh == 1 && kw == 1 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const void* w_ndhwc = skip_w_transpose ? w : w_ndhwc_buf;

    const auto launch_tx = [&](const void* src, void* dst, int batch, int64_t rows, int64_t cols) {
        return (data_type == kCudnnDataFloat)
            ? launch_batched_transpose_f32(src, dst, batch, rows, cols, stream)
            : launch_batched_transpose_bf16(src, dst, batch, rows, cols, stream);
    };

    const cudaError_t tx_err = launch_tx(
        x, x_ndhwc, n, c_in, static_cast<int64_t>(d_in) * h_in * w_in);
    if (tx_err != cudaSuccess) {
        return static_cast<int>(tx_err);
    }
    if (!skip_w_transpose) {
        const cudaError_t tw_err = launch_tx(
            w, w_ndhwc_buf, c_out, c_in, static_cast<int64_t>(kt) * kh * kw);
        if (tw_err != cudaSuccess) {
            return static_cast<int>(tw_err);
        }
    }
    const int conv_rc = execute_conv3d_ndhwc_graph_locked(
        g, *ds, key, x_ndhwc, w_ndhwc, y_ndhwc, conv_ws, conv_ws_bytes, capturing, stream);
    if (conv_rc != static_cast<int>(cudaSuccess)) {
        return conv_rc;
    }
    const cudaError_t ty_err = launch_tx(
        y_ndhwc, y, n, d_out * h_out * w_out, c_out);
    return static_cast<int>(ty_err);
}

}  // namespace strassen_cudnn

extern "C" {

STRASSEN_EXPORT uint64_t strassen_cudnn_scratch_generation(int device) {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    const int dev = device >= 0 ? device : strassen_cudnn::current_cuda_device();
    auto it = g.devices.find(dev);
    if (it == g.devices.end()) {
        return 0;
    }
    return it->second.scratch_generation;
}

STRASSEN_EXPORT int strassen_cudnn_set_external_workspace(
    int device,
    void* workspace,
    size_t workspace_bytes,
    void* conv_scratch,
    size_t conv_scratch_bytes) {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    const int target_dev = device >= 0 ? device : strassen_cudnn::current_cuda_device();
    auto& ds = g.devices[target_dev];
    const bool ws_changed =
        (ds.workspace != nullptr && ds.workspace != workspace);
    const bool conv_changed =
        (ds.conv_nhwc_scratch != nullptr && ds.conv_nhwc_scratch != conv_scratch);
    ds.workspace = workspace;
    ds.workspace_cap = workspace != nullptr ? workspace_bytes : 0u;
    if (ws_changed || workspace == nullptr) {
        ds.workspace_last_stream = nullptr;
    }
    ds.conv_nhwc_scratch = conv_scratch;
    ds.conv_nhwc_scratch_cap = conv_scratch != nullptr ? conv_scratch_bytes : 0u;
    if (conv_changed || conv_scratch == nullptr) {
        ds.conv_scratch_last_stream = nullptr;
    }
    if (ws_changed || conv_changed) {
        ds.scratch_generation += 1;
    }
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_cudnn_release_scratch(int device) {
    return strassen_cudnn_set_external_workspace(device, nullptr, 0, nullptr, 0);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_available() {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return 0;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    return strassen_cudnn::ensure_device_handle_locked(g, dev, true) != nullptr ? 1 : 0;
}

STRASSEN_EXPORT int64_t strassen_cudnn_sdpa_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    int causal) {
    return strassen_cudnn::sdpa_workspace_bytes_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, causal != 0);
}

STRASSEN_EXPORT int64_t strassen_cudnn_sdpa_f16_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    int causal) {
    return strassen_cudnn::sdpa_workspace_bytes_impl(
        strassen_cudnn::kCudnnDataHalf,
        batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, causal != 0);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_prepare(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride) {
    return strassen_cudnn::prepare_sdpa_impl(
        batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, false);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_causal_prepare(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride) {
    return strassen_cudnn::prepare_sdpa_impl(
        batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, true);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        q, k, v, out, batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale, false, stream);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_impl(
        strassen_cudnn::kCudnnDataHalf,
        q, k, v, out, batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale, false, stream);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_causal_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        q, k, v, out, batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale, true, stream);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_causal_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_impl(
        strassen_cudnn::kCudnnDataHalf,
        q, k, v, out, batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale, true, stream);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_bf16_ex(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int h_q,
    int h_kv,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_batch_stride,
    int64_t q_seq_stride,
    int64_t k_batch_stride,
    int64_t k_seq_stride,
    int64_t v_batch_stride,
    int64_t v_seq_stride,
    int64_t o_batch_stride,
    int64_t o_seq_stride,
    float scale,
    int causal,
    const void* bias,
    int bias_b,
    int bias_h,
    int bias_q,
    int bias_k,
    int bias_is_f32,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        q, k, v, out, batch, h_q, h_kv, seq_q, seq_k, head_dim,
        q_batch_stride, q_seq_stride, k_batch_stride, k_seq_stride,
        v_batch_stride, v_seq_stride, o_batch_stride, o_seq_stride,
        scale, causal != 0, bias, bias_b, bias_h, bias_q, bias_k, bias_is_f32 != 0,
        workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_sdpa_f16_ex(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int h_q,
    int h_kv,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_batch_stride,
    int64_t q_seq_stride,
    int64_t k_batch_stride,
    int64_t k_seq_stride,
    int64_t v_batch_stride,
    int64_t v_seq_stride,
    int64_t o_batch_stride,
    int64_t o_seq_stride,
    float scale,
    int causal,
    const void* bias,
    int bias_b,
    int bias_h,
    int bias_q,
    int bias_k,
    int bias_is_f32,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kCudnnDataHalf,
        q, k, v, out, batch, h_q, h_kv, seq_q, seq_k, head_dim,
        q_batch_stride, q_seq_stride, k_batch_stride, k_seq_stride,
        v_batch_stride, v_seq_stride, o_batch_stride, o_seq_stride,
        scale, causal != 0, bias, bias_b, bias_h, bias_q, bias_k, bias_is_f32 != 0,
        workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_available() {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready && !g.api.cnn_ready) {
        return 0;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    return strassen_cudnn::ensure_device_handle_locked(g, dev, true) != nullptr ? 1 : 0;
}

static int64_t conv2d_workspace_bytes_impl(
    int data_type,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int is_nhwc,
    size_t* out_nhwc_scratch_bytes) {
    if (out_nhwc_scratch_bytes != nullptr) {
        *out_nhwc_scratch_bytes = 0u;
    }
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 ||
        stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return -1;
    }
    const int eff_kh = (kh - 1) * dilation_h + 1;
    const int eff_kw = (kw - 1) * dilation_w + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return -1;
    }

    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return -1;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return -1;
    }
    const int x_align = strassen_cudnn::align_for_nhwc(c_in, 0);
    const int y_align = strassen_cudnn::align_for_nhwc(c_out, 0);
    const strassen_cudnn::ConvPlanKey key{
        dev, data_type, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        x_align, x_align, y_align,
    };
    auto it = strassen_cudnn::find_conv_plan_locked(g, key);
    if (it == g.conv_plans.end()) {
        auto built = strassen_cudnn::build_conv2d_nhwc_plan_locked(g, *ds, key);
        it = strassen_cudnn::insert_conv_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return -1;
    }
    if (is_nhwc == 0 && out_nhwc_scratch_bytes != nullptr) {
        const size_t x_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_in * h_in * w_in * 2u);
        const size_t w_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(c_out) * c_in * kh * kw * 2u);
        const size_t y_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_out * h_out * w_out * 2u);
        *out_nhwc_scratch_bytes = x_bytes + w_bytes + y_bytes;
    }
    return it->second.workspace_bytes > 0 ? it->second.workspace_bytes : 0;
}

STRASSEN_EXPORT int64_t strassen_cudnn_conv2d_workspace_bytes(
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int is_nhwc,
    size_t* out_nhwc_scratch_bytes) {
    return conv2d_workspace_bytes_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        is_nhwc, out_nhwc_scratch_bytes);
}

STRASSEN_EXPORT int64_t strassen_cudnn_conv2d_f16_workspace_bytes(
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int is_nhwc,
    size_t* out_nhwc_scratch_bytes) {
    return conv2d_workspace_bytes_impl(
        strassen_cudnn::kCudnnDataHalf,
        n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        is_nhwc, out_nhwc_scratch_bytes);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_nhwc_prepare(
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 ||
        stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t ws = strassen_cudnn_conv2d_workspace_bytes(
        n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, 1, nullptr);
    return ws >= 0 ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_prepare(
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
    return strassen_cudnn_conv2d_nhwc_prepare(
        n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_nhwc_bf16(
    const void* x_nhwc,
    const void* w_nhwc,
    void* y_nhwc,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nhwc_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        x_nhwc, w_nhwc, y_nhwc, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_nhwc_f16(
    const void* x_nhwc,
    const void* w_nhwc,
    void* y_nhwc,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nhwc_impl(
        strassen_cudnn::kCudnnDataHalf,
        x_nhwc, w_nhwc, y_nhwc, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_bf16_ex(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* nhwc_scratch,
    size_t nhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        x, w, y, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        nhwc_scratch, nhwc_scratch_bytes, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_f16_ex(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* nhwc_scratch,
    size_t nhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kCudnnDataHalf,
        x, w, y, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        nhwc_scratch, nhwc_scratch_bytes, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_bf16(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kCudnnDataBfloat16,
        x, w, y, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        nullptr, 0u, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv2d_f16(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int h_in,
    int w_in,
    int c_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kCudnnDataHalf,
        x, w, y, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        nullptr, 0u, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int64_t strassen_cudnn_conv3d_workspace_bytes(
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    int is_f32,
    int is_ndhwc,
    size_t* out_ndhwc_scratch_bytes) {
    if (out_ndhwc_scratch_bytes != nullptr) {
        *out_ndhwc_scratch_bytes = 0u;
    }
    if (n <= 0 || c_in <= 0 || d_in <= 0 || h_in <= 0 || w_in <= 0 ||
        c_out <= 0 || kt <= 0 || kh <= 0 || kw <= 0 ||
        stride_t <= 0 || stride_h <= 0 || stride_w <= 0 ||
        pad_t_left < 0 || pad_t_right < 0 || pad_h < 0 || pad_w < 0 ||
        dilation_t <= 0 || dilation_h <= 0 || dilation_w <= 0) {
        return -1;
    }
    const int64_t eff_kt = static_cast<int64_t>(kt - 1) * dilation_t + 1;
    const int64_t eff_kh = static_cast<int64_t>(kh - 1) * dilation_h + 1;
    const int64_t eff_kw = static_cast<int64_t>(kw - 1) * dilation_w + 1;
    const int64_t d_out = (static_cast<int64_t>(d_in) + pad_t_left + pad_t_right - eff_kt) / stride_t + 1;
    const int64_t h_out = (static_cast<int64_t>(h_in) + 2LL * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(w_in) + 2LL * pad_w - eff_kw) / stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) {
        return -1;
    }

    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return -1;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return -1;
    }
    const int data_type = (is_f32 == 1)
        ? strassen_cudnn::kCudnnDataFloat
        : ((is_f32 == 2) ? strassen_cudnn::kCudnnDataHalf : strassen_cudnn::kCudnnDataBfloat16);
    const size_t elem_bytes = (is_f32 == 1) ? 4u : 2u;
    const int x_align = strassen_cudnn::align_for_ndhwc(c_in, elem_bytes, 0);
    const int y_align = strassen_cudnn::align_for_ndhwc(c_out, elem_bytes, 0);
    const strassen_cudnn::Conv3dPlanKey key{
        dev, data_type, n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        x_align, x_align, y_align,
    };
    auto it = strassen_cudnn::find_conv3d_plan_locked(g, key);
    if (it == g.conv3d_plans.end()) {
        auto built = strassen_cudnn::build_conv3d_ndhwc_plan_locked(g, *ds, key);
        it = strassen_cudnn::insert_conv3d_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return -1;
    }
    if (is_ndhwc == 0 && out_ndhwc_scratch_bytes != nullptr) {
        const size_t x_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_in * d_in * h_in * w_in * elem_bytes);
        const size_t w_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(c_out) * c_in * kt * kh * kw * elem_bytes);
        const size_t y_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_out * static_cast<size_t>(d_out) *
            static_cast<size_t>(h_out) * static_cast<size_t>(w_out) * elem_bytes);
        *out_ndhwc_scratch_bytes = x_bytes + w_bytes + y_bytes;
    }
    return it->second.workspace_bytes > 0 ? it->second.workspace_bytes : 0;
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_ndhwc_bf16(
    const void* x_ndhwc,
    const void* w_ndhwc,
    void* y_ndhwc,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x_ndhwc, w_ndhwc, y_ndhwc, strassen_cudnn::kCudnnDataBfloat16, 2u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_ndhwc_f16(
    const void* x_ndhwc,
    const void* w_ndhwc,
    void* y_ndhwc,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x_ndhwc, w_ndhwc, y_ndhwc, strassen_cudnn::kCudnnDataHalf, 2u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_ndhwc_f32(
    const void* x_ndhwc,
    const void* w_ndhwc,
    void* y_ndhwc,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x_ndhwc, w_ndhwc, y_ndhwc, strassen_cudnn::kCudnnDataFloat, 4u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_bf16_ex(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* ndhwc_scratch,
    size_t ndhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kCudnnDataBfloat16, 2u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        ndhwc_scratch, ndhwc_scratch_bytes, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_f16_ex(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* ndhwc_scratch,
    size_t ndhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kCudnnDataHalf, 2u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        ndhwc_scratch, ndhwc_scratch_bytes, workspace, workspace_bytes, stream);
}

STRASSEN_EXPORT int strassen_cudnn_conv3d_f32_ex(
    const void* x,
    const void* w,
    void* y,
    int n,
    int c_in,
    int d_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    int dilation_t,
    int dilation_h,
    int dilation_w,
    void* ndhwc_scratch,
    size_t ndhwc_scratch_bytes,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kCudnnDataFloat, 4u,
        n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw,
        stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w,
        dilation_t, dilation_h, dilation_w,
        ndhwc_scratch, ndhwc_scratch_bytes, workspace, workspace_bytes, stream);
}

}  // extern "C"
