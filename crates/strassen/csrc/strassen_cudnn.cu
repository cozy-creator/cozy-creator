// SPDX-License-Identifier: Apache-2.0
// Runtime-loaded cuDNN 9 Flash SDPA (Hopper sm_90 WGMMA / Blackwell sm_100/sm_103 tcgen05 UMMA)
// and NHWC cuDNN 9 Graph Tensor Core BF16 Conv2d backend via `dlopen("libcudnn.so.9")`.
//
// Zero compile-time cuDNN header dependency, zero Python, zero PyTorch:
// - All cuDNN 9 C-API enum constants are verified directly against NVIDIA cuDNN 9 headers.
// - Falls back gracefully (returning non-zero) whenever cuDNN 9 is absent or does not support a
//   given shape, allowing callers to fall back seamlessly to Strassen's portable PTX MMA FA2 /
//   strip-tiled im2col+cuBLASLt paths.
// - Execution plans, NHWC scratch, and workspaces are cached and pre-built outside CUDA Graph
//   capture so steady-state `strassen_cudnn_sdpa_bf16`, `strassen_cudnn_conv2d_nhwc_bf16`, and
//   `strassen_cudnn_conv2d_bf16` calls are 100% CUDA Graph capturable.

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

// Tensor UIDs for NHWC Conv2d variant pack
constexpr int64_t kUidConvX = 201;
constexpr int64_t kUidConvW = 202;
constexpr int64_t kUidConvY = 203;

// Cap automatic persistent NHWC layout-transpose scratch so strict 6 GiB streaming never hoards VRAM.
constexpr size_t kMaxAutoConvScratchBytes = 256ULL * 1024ULL * 1024ULL;
// Cap stream-ordered transient NHWC scratch (cudaMallocAsync/cudaFreeAsync) for large eager
// Conv2d shapes (e.g. SDXL/FLUX.2 1024x1024 VAE decoder layers requiring 257-769 MiB) so they
// run on cuDNN 9 NHWC Tensor Core engines without persistently holding VRAM.
constexpr size_t kMaxTransientConvScratchBytes = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kMinFreeHeadroomForTransientBytes = 256ULL * 1024ULL * 1024ULL;

// ---------------------------------------------------------------------------
// Fast Bank-Conflict-Free 32x32 Shared-Memory Tiled BF16 Layout Transposes
//   NCHW -> NHWC: batched transpose of [C, HW] -> [HW, C]
//   NHWC -> NCHW: batched transpose of [HW, C] -> [C, HW]
// ---------------------------------------------------------------------------

constexpr int kTransTile = 32;
constexpr int kTransBlockRows = 8;

__global__ void tiled_transpose_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int batch,
    int64_t rows,
    int64_t cols) {
    __shared__ __nv_bfloat16 tile[kTransTile][kTransTile + 1];
    const int64_t mat_elems = rows * cols;
    const int64_t num_tiles_y = (rows + kTransTile - 1) / kTransTile;
    const int64_t bx = static_cast<int64_t>(blockIdx.x);

    for (int b = static_cast<int>(blockIdx.z); b < batch; b += static_cast<int>(gridDim.z)) {
        const int64_t b_off = static_cast<int64_t>(b) * mat_elems;
        for (int64_t by = static_cast<int64_t>(blockIdx.y); by < num_tiles_y; by += gridDim.y) {
            const int64_t x_in = bx * kTransTile + threadIdx.x;
            const int64_t y_in_base = by * kTransTile + threadIdx.y;
#pragma unroll
            for (int j = 0; j < kTransTile; j += kTransBlockRows) {
                const int64_t y = y_in_base + j;
                if (y < rows && x_in < cols) {
                    tile[threadIdx.y + j][threadIdx.x] = src[b_off + y * cols + x_in];
                }
            }
            __syncthreads();

            const int64_t x_out = by * kTransTile + threadIdx.x;
            const int64_t y_out_base = bx * kTransTile + threadIdx.y;
#pragma unroll
            for (int j = 0; j < kTransTile; j += kTransBlockRows) {
                const int64_t y = y_out_base + j;
                if (y < cols && x_out < rows) {
                    dst[b_off + y * rows + x_out] = tile[threadIdx.x][threadIdx.y + j];
                }
            }
            __syncthreads();
        }
    }
}

cudaError_t launch_batched_transpose_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (batch <= 0 || rows <= 0 || cols <= 0) {
        return cudaSuccess;
    }
    const int64_t tiles_x = (cols + kTransTile - 1) / kTransTile;
    const int64_t tiles_y = (rows + kTransTile - 1) / kTransTile;
    const unsigned int gy = static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535);
    const unsigned int gz = static_cast<unsigned int>(batch < 65535 ? batch : 65535);
    const dim3 grid(static_cast<unsigned int>(tiles_x), gy, gz);
    const dim3 block(kTransTile, kTransBlockRows, 1);
    tiled_transpose_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch,
        rows,
        cols);
    return cudaGetLastError();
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

    void ensure_loaded() {
        if (init_attempted) {
            return;
        }
        init_attempted = true;

        // Load cuDNN 9 umbrella + split libraries (works with both system packages and wheels).
#ifdef _WIN32
        try_dlopen("cudnn64_9.dll");
        try_dlopen("cudnn_graph64_9.dll");
        try_dlopen("cudnn_ops64_9.dll");
        try_dlopen("cudnn_cnn64_9.dll");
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

        try_dlopen("libcudnn.so.9");
        if (num_libs > 0) {
            try_dlopen("libcudnn_ops.so.9");
            try_dlopen("libcudnn_graph.so.9");
            try_dlopen("libcudnn_cnn.so.9");
        } else {
            try_dir(std::getenv("CUDNN_LIB_DIR"));
            static const char* kFallbackDirs[] = {
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
                "/usr/local/cuda/lib64",
                "/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib",
                "/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib",
                "/usr/local/lib/python3.13/dist-packages/nvidia/cudnn/lib",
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
                "[strassen_cudnn] WARNING: cuDNN 9 (libcudnn.so.9) not found on LD_LIBRARY_PATH, "
                "CUDNN_LIB_DIR, or standard Linux/wheel paths; falling back to strip-tiled im2col + cuBLASLt\n");
            return;
        }

        const bool core_ok =
            load_sym("cudnnGetVersion", get_version) &&
            load_sym("cudnnCreate", create) &&
            load_sym("cudnnDestroy", destroy) &&
            load_sym("cudnnSetStream", set_stream);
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
    int batch;
    int heads;
    int seq_q;
    int seq_k;
    int head_dim;
    int64_t q_stride;
    int64_t k_stride;
    int64_t v_stride;
    int64_t o_stride;
    bool causal;

    bool operator==(const SdpaPlanKey& o) const {
        return device == o.device && batch == o.batch && heads == o.heads &&
               seq_q == o.seq_q && seq_k == o.seq_k && head_dim == o.head_dim &&
               q_stride == o.q_stride && k_stride == o.k_stride &&
               v_stride == o.v_stride && o_stride == o.o_stride &&
               causal == o.causal;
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
        mix(static_cast<uint64_t>(k.batch));
        mix(static_cast<uint64_t>(k.heads));
        mix(static_cast<uint64_t>(k.seq_q));
        mix(static_cast<uint64_t>(k.seq_k));
        mix(static_cast<uint64_t>(k.head_dim));
        mix(static_cast<uint64_t>(k.q_stride));
        mix(static_cast<uint64_t>(k.k_stride));
        mix(static_cast<uint64_t>(k.v_stride));
        mix(static_cast<uint64_t>(k.o_stride));
        mix(k.causal ? 1ULL : 0ULL);
        return static_cast<size_t>(h);
    }
};

// Hard cap on cached cuDNN 9 execution plan descriptors per process to prevent unbounded
// host/driver descriptor growth across multi-day multi-resolution / multi-aspect workloads.
constexpr size_t kMaxCachedSdpaPlans = 512;
constexpr size_t kMaxCachedConvPlans = 512;

struct CachedSdpaPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_bytes = 0;
    bool supported = false;
    std::list<SdpaPlanKey>::iterator lru_it;
};

struct ConvPlanKey {
    int device;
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
        return device == o.device && n == o.n && c_in == o.c_in && h_in == o.h_in &&
               w_in == o.w_in && c_out == o.c_out && kh == o.kh && kw == o.kw &&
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
    bool supported = false;
    std::list<ConvPlanKey>::iterator lru_it;
};

struct DeviceCudnnState {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    void* conv_nhwc_scratch = nullptr;
    size_t conv_nhwc_scratch_cap = 0;
    uint64_t scratch_generation = 0;
    bool conv_warmed = false;
    bool failed = false;
};

struct GlobalState {
    std::mutex mu;
    CudnnApi api;
    std::unordered_map<int, DeviceCudnnState> devices;
    std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash> sdpa_plans;
    std::list<SdpaPlanKey> sdpa_lru;
    std::unordered_map<ConvPlanKey, CachedConvPlan, ConvPlanKeyHash> conv_plans;
    std::list<ConvPlanKey> conv_lru;
};

using SdpaPlanMap = std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash>;
using ConvPlanMap = std::unordered_map<ConvPlanKey, CachedConvPlan, ConvPlanKeyHash>;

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
    auto existing = g.sdpa_plans.find(key);
    if (existing != g.sdpa_plans.end()) {
        if (existing->second.plan != nullptr && existing->second.plan != built.plan) {
            g.api.backend_destroy_desc(existing->second.plan);
        }
        g.sdpa_lru.splice(g.sdpa_lru.begin(), g.sdpa_lru, existing->second.lru_it);
        built.lru_it = existing->second.lru_it;
        existing->second = built;
        return existing;
    }
    while (g.sdpa_plans.size() >= kMaxCachedSdpaPlans && !g.sdpa_lru.empty()) {
        const SdpaPlanKey evict_key = g.sdpa_lru.back();
        g.sdpa_lru.pop_back();
        auto evict_it = g.sdpa_plans.find(evict_key);
        if (evict_it != g.sdpa_plans.end()) {
            if (evict_it->second.plan != nullptr) {
                g.api.backend_destroy_desc(evict_it->second.plan);
            }
            g.sdpa_plans.erase(evict_it);
        }
    }
    g.sdpa_lru.push_front(key);
    built.lru_it = g.sdpa_lru.begin();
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
    auto existing = g.conv_plans.find(key);
    if (existing != g.conv_plans.end()) {
        if (existing->second.plan != nullptr && existing->second.plan != built.plan) {
            g.api.backend_destroy_desc(existing->second.plan);
        }
        g.conv_lru.splice(g.conv_lru.begin(), g.conv_lru, existing->second.lru_it);
        built.lru_it = existing->second.lru_it;
        existing->second = built;
        return existing;
    }
    while (g.conv_plans.size() >= kMaxCachedConvPlans && !g.conv_lru.empty()) {
        const ConvPlanKey evict_key = g.conv_lru.back();
        g.conv_lru.pop_back();
        auto evict_it = g.conv_plans.find(evict_key);
        if (evict_it != g.conv_plans.end()) {
            if (evict_it->second.plan != nullptr) {
                g.api.backend_destroy_desc(evict_it->second.plan);
            }
            g.conv_plans.erase(evict_it);
        }
    }
    g.conv_lru.push_front(key);
    built.lru_it = g.conv_lru.begin();
    return g.conv_plans.emplace(key, built).first;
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

cudnnBackendDescriptor_t make_tensor_desc(
    DescScope& scope,
    int64_t uid,
    int data_type,
    const int64_t dims[4],
    const int64_t strides[4],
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
        api.backend_set_attr(t, kCudnnAttrTensorDimensions, kCudnnTypeInt64, 4, dims) != kCudnnStatusSuccess ||
        api.backend_set_attr(t, kCudnnAttrTensorStrides, kCudnnTypeInt64, 4, strides) != kCudnnStatusSuccess ||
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

// RAII helper declared BEFORE `std::lock_guard<std::mutex> lock(g.mu);` so C++ reverse-order
// destruction guarantees `g.mu` is unlocked BEFORE `cudaDeviceSynchronize()` + `cudaFree(...)`
// runs (preventing multi-GPU NCCL / peer-stream deadlocks while still eliminating UAFs).
struct DeferredDeviceFrees {
    int device = -1;
    std::vector<void*> ptrs;

    void push(int dev, void* ptr) {
        if (ptr != nullptr) {
            if (device < 0) {
                device = dev;
            }
            ptrs.push_back(ptr);
        }
    }

    ~DeferredDeviceFrees() {
        if (ptrs.empty()) {
            return;
        }
        int prev_dev = -1;
        bool switched = false;
        if (device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device) {
            if (cudaSetDevice(device) == cudaSuccess) {
                switched = true;
            }
        }
        (void)cudaDeviceSynchronize();
        for (void* p : ptrs) {
            (void)cudaFree(p);
        }
        if (switched) {
            (void)cudaSetDevice(prev_dev);
        }
    }
};

// Build and finalize a cuDNN 9 Composite SDPA execution plan matching NVIDIA `cudnn-frontend`'s
// canonical 10-op graph (BMM1 -> MUL(scale) -> MAX -> SUB -> EXP -> SUM -> LOG -> ADD(stats) ->
// DIV(bf16) -> BMM2), which cuDNN 9 fuses into WGMMA FA3 on sm_90 and tcgen05 UMMA on sm_100/103.
CachedSdpaPlan build_sdpa_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const SdpaPlanKey& key,
    DeferredDeviceFrees& deferred_frees) {
    CachedSdpaPlan result;
    const auto& api = g.api;
    DescScope scope(api);

    const int64_t b = key.batch;
    const int64_t h = key.heads;
    const int64_t sq = key.seq_q;
    const int64_t sk = key.seq_k;
    const int64_t d = key.head_dim;

    // Bottom-right causal mask is undefined when seq_q > seq_k.
    if (key.causal && sq > sk) {
        return result;
    }

    // Input/output tensors in Strassen's `[B, S, H, D]` strided layout.
    const int64_t q_dims[4] = {b, h, sq, d};
    const int64_t q_strides[4] = {sq * key.q_stride, d, key.q_stride, 1};
    const int64_t kt_dims[4] = {b, h, d, sk};
    const int64_t kt_strides[4] = {sk * key.k_stride, d, 1, key.k_stride};
    const int64_t v_dims[4] = {b, h, sk, d};
    const int64_t v_strides[4] = {sk * key.v_stride, d, key.v_stride, 1};
    const int64_t o_dims[4] = {b, h, sq, d};
    const int64_t o_strides[4] = {sq * key.o_stride, d, key.o_stride, 1};
    const int64_t scalar_dims[4] = {1, 1, 1, 1};
    const int64_t scalar_strides[4] = {1, 1, 1, 1};

    // Virtual intermediate shapes.
    const int64_t s_dims[4] = {b, h, sq, sk};
    const int64_t s_strides[4] = {h * sq * sk, sq * sk, sk, 1};
    const int64_t r_dims[4] = {b, h, sq, 1};
    const int64_t r_strides[4] = {h * sq, sq, 1, 1};

    auto t_q = make_tensor_desc(scope, kUidQ, kCudnnDataBfloat16, q_dims, q_strides, 16, false, false);
    auto t_kt = make_tensor_desc(scope, kUidK, kCudnnDataBfloat16, kt_dims, kt_strides, 16, false, false);
    auto t_v = make_tensor_desc(scope, kUidV, kCudnnDataBfloat16, v_dims, v_strides, 16, false, false);
    auto t_scale = make_tensor_desc(scope, kUidScale, kCudnnDataFloat, scalar_dims, scalar_strides, 4, false, true);
    auto t_o = make_tensor_desc(scope, kUidO, kCudnnDataBfloat16, o_dims, o_strides, 16, false, false);

    auto t_bmm1 = make_tensor_desc(scope, kUidBmm1Out, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_scaled = make_tensor_desc(scope, kUidScaledOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_max = make_tensor_desc(scope, kUidMaxOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_sub = make_tensor_desc(scope, kUidSubOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_exp = make_tensor_desc(scope, kUidExpOut, kCudnnDataFloat, s_dims, s_strides, 16, true, false);
    auto t_sum = make_tensor_desc(scope, kUidSumOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_log = make_tensor_desc(scope, kUidLogOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    auto t_stats = make_tensor_desc(scope, kUidStatsOut, kCudnnDataFloat, r_dims, r_strides, 16, true, false);
    // cuDNN 9 requires BMM2 input A to match Q's BF16 I/O datatype.
    auto t_prob = make_tensor_desc(scope, kUidProbOut, kCudnnDataBfloat16, s_dims, s_strides, 16, true, false);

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
            scope, kCudnnPointwiseBinarySelect, kCudnnDataFloat, -1, t_scaled, t_neg_inf, t_mask, t_masked));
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
                if (ws_bytes > 0 && static_cast<size_t>(ws_bytes) > ds.workspace_cap) {
                    void* new_ws = nullptr;
                    if (cudaMalloc(&new_ws, static_cast<size_t>(ws_bytes)) != cudaSuccess) {
                        api.backend_destroy_desc(plan);
                        continue;
                    }
                    if (ds.workspace != nullptr) {
                        deferred_frees.push(key.device, ds.workspace);
                        ds.scratch_generation += 1;
                    }
                    ds.workspace = new_ws;
                    ds.workspace_cap = static_cast<size_t>(ws_bytes);
                }
                result.plan = plan;
                result.workspace_bytes = ws_bytes;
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
CachedConvPlan build_conv2d_nhwc_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const ConvPlanKey& key,
    DeferredDeviceFrees& deferred_frees) {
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
        scope, kUidConvX, kCudnnDataBfloat16, x_dims, x_strides, key.x_align, false, false);
    auto t_w = make_tensor_desc(
        scope, kUidConvW, kCudnnDataBfloat16, w_dims, w_strides, key.w_align, false, false);
    auto t_y = make_tensor_desc(
        scope, kUidConvY, kCudnnDataBfloat16, y_dims, y_strides, key.y_align, false, false);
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
                if (ws_bytes > 0 && static_cast<size_t>(ws_bytes) > ds.workspace_cap) {
                    void* new_ws = nullptr;
                    if (cudaMalloc(&new_ws, static_cast<size_t>(ws_bytes)) != cudaSuccess) {
                        api.backend_destroy_desc(plan);
                        continue;
                    }
                    if (ds.workspace != nullptr) {
                        deferred_frees.push(key.device, ds.workspace);
                        ds.scratch_generation += 1;
                    }
                    ds.workspace = new_ws;
                    ds.workspace_cap = static_cast<size_t>(ws_bytes);
                }
                result.plan = plan;
                result.workspace_bytes = ws_bytes;
                result.supported = true;
                return result;
            }
            api.backend_destroy_desc(plan);
        }
    }

    return result;
}

bool ensure_workspace_locked(
    int dev,
    DeviceCudnnState& ds,
    size_t needed_bytes,
    bool allow_alloc,
    DeferredDeviceFrees& deferred_frees) {
    if (needed_bytes == 0 || (ds.workspace != nullptr && needed_bytes <= ds.workspace_cap)) {
        return true;
    }
    if (!allow_alloc) {
        return false;
    }
    void* new_ws = nullptr;
    if (cudaMalloc(&new_ws, needed_bytes) != cudaSuccess) {
        return false;
    }
    if (ds.workspace != nullptr) {
        deferred_frees.push(dev, ds.workspace);
        ds.scratch_generation += 1;
    }
    ds.workspace = new_ws;
    ds.workspace_cap = needed_bytes;
    return true;
}

bool ensure_conv_nhwc_scratch_locked(
    int dev,
    DeviceCudnnState& ds,
    size_t needed_bytes,
    bool allow_alloc,
    DeferredDeviceFrees& deferred_frees) {
    if (needed_bytes <= ds.conv_nhwc_scratch_cap) {
        return true;
    }
    if (!allow_alloc || needed_bytes > kMaxAutoConvScratchBytes) {
        return false;
    }
    void* new_buf = nullptr;
    if (cudaMalloc(&new_buf, needed_bytes) != cudaSuccess) {
        return false;
    }
    if (ds.conv_nhwc_scratch != nullptr) {
        deferred_frees.push(dev, ds.conv_nhwc_scratch);
        ds.scratch_generation += 1;
    }
    ds.conv_nhwc_scratch = new_buf;
    ds.conv_nhwc_scratch_cap = needed_bytes;
    return true;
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
    cudaStream_t stream,
    DeferredDeviceFrees& deferred_frees) {
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    auto it = find_conv_plan_locked(g, key);
    if (it == g.conv_plans.end()) {
        if (capturing) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = build_conv2d_nhwc_plan_locked(g, ds, key, deferred_frees);
        it = insert_conv_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    void* ws_ptr = nullptr;
    const size_t ws_needed =
        it->second.workspace_bytes > 0 ? static_cast<size_t>(it->second.workspace_bytes) : 0u;
    if (ws_needed > 0) {
        if (caller_ws != nullptr && caller_ws_bytes >= ws_needed) {
            ws_ptr = caller_ws;
        } else if (ensure_workspace_locked(
                       key.device, ds, ws_needed, !capturing, deferred_frees)) {
            ws_ptr = ds.workspace;
        } else {
            return static_cast<int>(cudaErrorNotSupported);
        }
    }

    const auto& api = g.api;
    if (api.set_stream(ds.handle, stream) != kCudnnStatusSuccess) {
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnBackendDescriptor_t vpack = nullptr;
    if (api.backend_create_desc(kCudnnBackendVariantPackDesc, &vpack) != kCudnnStatusSuccess ||
        vpack == nullptr) {
        return static_cast<int>(cudaErrorUnknown);
    }

    const int64_t uids[3] = {kUidConvX, kUidConvW, kUidConvY};
    void* ptrs[3] = {
        const_cast<void*>(x_nhwc),
        const_cast<void*>(w_nhwc),
        y_nhwc,
    };

    int rc = static_cast<int>(cudaErrorUnknown);
    if (api.backend_set_attr(vpack, kCudnnAttrVariantPackUniqueIds, kCudnnTypeInt64, 3, uids) ==
            kCudnnStatusSuccess &&
        api.backend_set_attr(vpack, kCudnnAttrVariantPackDataPtrs, kCudnnTypeVoidPtr, 3, ptrs) ==
            kCudnnStatusSuccess &&
        api.backend_set_attr(vpack, kCudnnAttrVariantPackWorkspace, kCudnnTypeVoidPtr, 1, &ws_ptr) ==
            kCudnnStatusSuccess &&
        api.backend_finalize(vpack) == kCudnnStatusSuccess &&
        api.backend_execute(ds.handle, it->second.plan, vpack) == kCudnnStatusSuccess) {
        rc = static_cast<int>(cudaSuccess);
    }
    api.backend_destroy_desc(vpack);
    return rc;
}

int execute_conv2d_classic_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    int tensor_format,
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

    if (api.set_tensor_4d_desc(x_desc, tensor_format, kCudnnDataBfloat16, n, c_in, h_in, w_in) !=
            kCudnnStatusSuccess ||
        api.set_tensor_4d_desc(y_desc, tensor_format, kCudnnDataBfloat16, n, c_out, h_out, w_out) !=
            kCudnnStatusSuccess ||
        api.set_filter_4d_desc(w_desc, kCudnnDataBfloat16, tensor_format, c_out, c_in, kh, kw) !=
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
    auto& g = state();
    DeferredDeviceFrees deferred_frees;
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const SdpaPlanKey key{
        dev,
        batch,
        heads,
        seq_q,
        seq_k,
        head_dim,
        q_seq_stride > 0 ? q_seq_stride : default_stride,
        k_seq_stride > 0 ? k_seq_stride : default_stride,
        v_seq_stride > 0 ? v_seq_stride : default_stride,
        o_seq_stride > 0 ? o_seq_stride : default_stride,
        causal,
    };
    auto it = find_sdpa_plan_locked(g, key);
    if (it == g.sdpa_plans.end()) {
        auto built = build_sdpa_plan_locked(g, *ds, key, deferred_frees);
        it = insert_sdpa_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (it->second.workspace_bytes > 0 &&
        !ensure_workspace_locked(
            dev, *ds, static_cast<size_t>(it->second.workspace_bytes), true, deferred_frees)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaSuccess);
}

int execute_sdpa_bf16_impl(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (causal && seq_q > seq_k) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q) |
        reinterpret_cast<uintptr_t>(k) |
        reinterpret_cast<uintptr_t>(v) |
        reinterpret_cast<uintptr_t>(out);
    if ((ptr_align & 15u) != 0u) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    if ((eff_q & 7) != 0 || (eff_k & 7) != 0 || (eff_v & 7) != 0 || (eff_o & 7) != 0) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    DeferredDeviceFrees deferred_frees;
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
        dev, batch, heads, seq_q, seq_k, head_dim, eff_q, eff_k, eff_v, eff_o, causal,
    };
    auto it = find_sdpa_plan_locked(g, key);
    if (it == g.sdpa_plans.end()) {
        if (capturing) {
            // Never finalize new cuDNN plans or allocate workspace during CUDA Graph capture.
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = build_sdpa_plan_locked(g, *ds, key, deferred_frees);
        it = insert_sdpa_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (it->second.workspace_bytes > 0 &&
        !ensure_workspace_locked(
            dev, *ds, static_cast<size_t>(it->second.workspace_bytes), !capturing, deferred_frees)) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const auto& api = g.api;
    if (api.set_stream(ds->handle, stream) != kCudnnStatusSuccess) {
        return static_cast<int>(cudaErrorUnknown);
    }

    cudnnBackendDescriptor_t vpack = nullptr;
    if (api.backend_create_desc(kCudnnBackendVariantPackDesc, &vpack) != kCudnnStatusSuccess ||
        vpack == nullptr) {
        return static_cast<int>(cudaErrorUnknown);
    }

    float neg_inf = (api.version < 91000)
        ? std::numeric_limits<float>::lowest()
        : -std::numeric_limits<float>::infinity();
    int32_t seq_k_i32 = static_cast<int32_t>(seq_k);
    int32_t seq_q_i32 = static_cast<int32_t>(seq_q);

    int64_t uids[8] = {kUidQ, kUidK, kUidV, kUidScale, kUidO, 0, 0, 0};
    void* ptrs[8] = {
        const_cast<void*>(q),
        const_cast<void*>(k),
        const_cast<void*>(v),
        &eff_scale,
        out,
        nullptr,
        nullptr,
        nullptr,
    };
    int64_t num_ptrs = 5;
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
    void* ws_ptr = it->second.workspace_bytes > 0 ? ds->workspace : nullptr;

    int rc = static_cast<int>(cudaErrorUnknown);
    if (api.backend_set_attr(
            vpack, kCudnnAttrVariantPackUniqueIds, kCudnnTypeInt64, num_ptrs, uids) ==
            kCudnnStatusSuccess &&
        api.backend_set_attr(
            vpack, kCudnnAttrVariantPackDataPtrs, kCudnnTypeVoidPtr, num_ptrs, ptrs) ==
            kCudnnStatusSuccess &&
        api.backend_set_attr(
            vpack, kCudnnAttrVariantPackWorkspace, kCudnnTypeVoidPtr, 1, &ws_ptr) ==
            kCudnnStatusSuccess &&
        api.backend_finalize(vpack) == kCudnnStatusSuccess &&
        api.backend_execute(ds->handle, it->second.plan, vpack) == kCudnnStatusSuccess) {
        rc = static_cast<int>(cudaSuccess);
    }
    api.backend_destroy_desc(vpack);
    return rc;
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

STRASSEN_EXPORT int strassen_cudnn_release_scratch(int device) {
    auto& g = strassen_cudnn::state();
    int target_dev = device;
    {
        // `deferred_frees` is declared BEFORE `lock` so `g.mu` is unlocked before
        // `cudaDeviceSynchronize()` + `cudaFree()` run on scope exit.
        strassen_cudnn::DeferredDeviceFrees deferred_frees;
        std::lock_guard<std::mutex> lock(g.mu);
        target_dev = device >= 0 ? device : strassen_cudnn::current_cuda_device();
        auto it = g.devices.find(target_dev);
        if (it != g.devices.end()) {
            auto& ds = it->second;
            bool released_any = false;
            if (ds.workspace != nullptr) {
                deferred_frees.push(target_dev, ds.workspace);
                ds.workspace = nullptr;
                ds.workspace_cap = 0;
                released_any = true;
            }
            if (ds.conv_nhwc_scratch != nullptr) {
                deferred_frees.push(target_dev, ds.conv_nhwc_scratch);
                ds.conv_nhwc_scratch = nullptr;
                ds.conv_nhwc_scratch_cap = 0;
                released_any = true;
            }
            if (released_any) {
                ds.scratch_generation += 1;
            }
        }
    }
    if (target_dev >= 0) {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, target_dev) == cudaSuccess && pool != nullptr) {
            (void)cudaMemPoolTrimTo(pool, 0);
        }
    }
    return static_cast<int>(cudaSuccess);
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
    return strassen_cudnn::execute_sdpa_bf16_impl(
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
    return strassen_cudnn::execute_sdpa_bf16_impl(
        q, k, v, out, batch, heads, seq_q, seq_k, head_dim,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale, true, stream);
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
    const int eff_kh = (kh - 1) * dilation_h + 1;
    const int eff_kw = (kw - 1) * dilation_w + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    auto& g = strassen_cudnn::state();
    strassen_cudnn::DeferredDeviceFrees deferred_frees;
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int x_align = strassen_cudnn::align_for_nhwc(c_in, 0);
    const int y_align = strassen_cudnn::align_for_nhwc(c_out, 0);
    const strassen_cudnn::ConvPlanKey key{
        dev, n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        x_align, x_align, y_align,
    };
    auto it = strassen_cudnn::find_conv_plan_locked(g, key);
    if (it == g.conv_plans.end()) {
        auto built = strassen_cudnn::build_conv2d_nhwc_plan_locked(g, *ds, key, deferred_frees);
        it = strassen_cudnn::insert_conv_plan_locked(g, key, built);
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (it->second.workspace_bytes > 0 &&
        !strassen_cudnn::ensure_workspace_locked(
            dev, *ds, static_cast<size_t>(it->second.workspace_bytes), true, deferred_frees)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaSuccess);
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
    const int rc = strassen_cudnn_conv2d_nhwc_prepare(
        n, c_in, h_in, w_in, c_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w);
    if (rc != static_cast<int>(cudaSuccess)) {
        return rc;
    }
    const int eff_kh = (kh - 1) * dilation_h + 1;
    const int eff_kw = (kw - 1) * dilation_w + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    const size_t x_bytes = strassen_cudnn::align_up_256(
        static_cast<size_t>(n) * c_in * h_in * w_in * 2u);
    const size_t w_bytes = strassen_cudnn::align_up_256(
        static_cast<size_t>(c_out) * c_in * kh * kw * 2u);
    const size_t y_bytes = strassen_cudnn::align_up_256(
        static_cast<size_t>(n) * c_out * h_out * w_out * 2u);
    const size_t scratch_needed = x_bytes + w_bytes + y_bytes;

    auto& g = strassen_cudnn::state();
    strassen_cudnn::DeferredDeviceFrees deferred_frees;
    std::lock_guard<std::mutex> lock(g.mu);
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, true);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (scratch_needed <= strassen_cudnn::kMaxAutoConvScratchBytes) {
        return strassen_cudnn::ensure_conv_nhwc_scratch_locked(
                   dev, *ds, scratch_needed, true, deferred_frees)
                   ? static_cast<int>(cudaSuccess)
                   : static_cast<int>(cudaErrorNotSupported);
    }
    return scratch_needed <= strassen_cudnn::kMaxTransientConvScratchBytes
               ? static_cast<int>(cudaSuccess)
               : static_cast<int>(cudaErrorNotSupported);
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

    const bool capturing = strassen_cudnn::stream_is_capturing(stream);
    auto& g = strassen_cudnn::state();
    strassen_cudnn::DeferredDeviceFrees deferred_frees;
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    if (g.api.graph_ready) {
        const strassen_cudnn::ConvPlanKey key{
            dev, n, c_in, h_in, w_in, c_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
            strassen_cudnn::align_for_nhwc(c_in, reinterpret_cast<uintptr_t>(x_nhwc)),
            strassen_cudnn::align_for_nhwc(c_in, reinterpret_cast<uintptr_t>(w_nhwc)),
            strassen_cudnn::align_for_nhwc(c_out, reinterpret_cast<uintptr_t>(y_nhwc)),
        };
        const int rc = strassen_cudnn::execute_conv2d_nhwc_graph_locked(
            g, *ds, key, x_nhwc, w_nhwc, y_nhwc, workspace, workspace_bytes, capturing, stream,
            deferred_frees);
        if (rc == static_cast<int>(cudaSuccess)) {
            return rc;
        }
    }

    return strassen_cudnn::execute_conv2d_classic_locked(
        g, *ds, strassen_cudnn::kCudnnTensorNhwc,
        x_nhwc, w_nhwc, y_nhwc,
        n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, capturing, stream);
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

    const bool capturing = strassen_cudnn::stream_is_capturing(stream);
    auto& g = strassen_cudnn::state();
    strassen_cudnn::DeferredDeviceFrees deferred_frees;
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    // Fast path: NHWC cuDNN 9 Graph Conv2d with bank-conflict-free 32x32 tiled BF16 transposes.
    if (g.api.graph_ready) {
        const size_t x_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_in * h_in * w_in * 2u);
        const size_t w_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(c_out) * c_in * kh * kw * 2u);
        const size_t y_bytes = strassen_cudnn::align_up_256(
            static_cast<size_t>(n) * c_out * h_out * w_out * 2u);
        const size_t scratch_needed = x_bytes + w_bytes + y_bytes;

        const int x_align = strassen_cudnn::align_for_nhwc(c_in, 0);
        const int y_align = strassen_cudnn::align_for_nhwc(c_out, 0);
        const strassen_cudnn::ConvPlanKey key{
            dev, n, c_in, h_in, w_in, c_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
            x_align, x_align, y_align,
        };

        // Verify/build plan BEFORE allocating scratch or launching transposes so a declined shape
        // wastes zero VRAM or GPU work.
        auto it = strassen_cudnn::find_conv_plan_locked(g, key);
        if (it == g.conv_plans.end() && !capturing) {
            auto built = strassen_cudnn::build_conv2d_nhwc_plan_locked(g, *ds, key, deferred_frees);
            it = strassen_cudnn::insert_conv_plan_locked(g, key, built);
        }
        if (it != g.conv_plans.end() && it->second.supported && it->second.plan != nullptr) {
            void* scratch_base = nullptr;
            bool transient_scratch = false;
            if (strassen_cudnn::ensure_conv_nhwc_scratch_locked(
                    dev, *ds, scratch_needed, !capturing, deferred_frees)) {
                scratch_base = ds->conv_nhwc_scratch;
            } else if (!capturing && scratch_needed <= strassen_cudnn::kMaxTransientConvScratchBytes) {
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess
                    && free_bytes >= scratch_needed + strassen_cudnn::kMinFreeHeadroomForTransientBytes
                    && cudaMallocAsync(&scratch_base, scratch_needed, stream) == cudaSuccess) {
                    transient_scratch = true;
                }
            }

            if (scratch_base != nullptr) {
                auto* base = static_cast<uint8_t*>(scratch_base);
                void* x_nhwc = base;
                void* w_nhwc_buf = base + x_bytes;
                void* y_nhwc = base + x_bytes + w_bytes;

                const bool skip_w_transpose =
                    (kh == 1 && kw == 1 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
                const void* w_nhwc = skip_w_transpose ? w : w_nhwc_buf;

                bool ok = false;
                const cudaError_t tx_err = strassen_cudnn::launch_batched_transpose_bf16(
                    x, x_nhwc, n, c_in, static_cast<int64_t>(h_in) * w_in, stream);
                cudaError_t tw_err = cudaSuccess;
                if (tx_err == cudaSuccess && !skip_w_transpose) {
                    tw_err = strassen_cudnn::launch_batched_transpose_bf16(
                        w, w_nhwc_buf, c_out, c_in, static_cast<int64_t>(kh) * kw, stream);
                }
                if (tx_err == cudaSuccess && tw_err == cudaSuccess) {
                    const int conv_rc = strassen_cudnn::execute_conv2d_nhwc_graph_locked(
                        g, *ds, key, x_nhwc, w_nhwc, y_nhwc,
                        workspace, workspace_bytes, capturing, stream, deferred_frees);
                    if (conv_rc == static_cast<int>(cudaSuccess)) {
                        const cudaError_t ty_err = strassen_cudnn::launch_batched_transpose_bf16(
                            y_nhwc, y, n, static_cast<int64_t>(h_out) * w_out, c_out, stream);
                        if (ty_err == cudaSuccess) {
                            ok = true;
                        }
                    }
                }
                if (transient_scratch) {
                    cudaFreeAsync(scratch_base, stream);
                }
                if (ok) {
                    return static_cast<int>(cudaSuccess);
                }
            }
        }
    }

    // Fallback: classic cuDNN CNN NCHW Tensor Core Conv2d.
    return strassen_cudnn::execute_conv2d_classic_locked(
        g, *ds, strassen_cudnn::kCudnnTensorNchw,
        x, w, y,
        n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        workspace, workspace_bytes, capturing, stream);
}

}  // extern "C"
