// SPDX-License-Identifier: Apache-2.0
// Runtime-loaded cuDNN 9 Flash SDPA (Hopper sm_90 WGMMA / Blackwell sm_100/sm_103 tcgen05 UMMA)
// and Tensor Core NCHW BF16 Conv2d backend via `dlopen("libcudnn.so.9")`.
//
// Zero compile-time cuDNN header dependency, zero Python, zero PyTorch:
// - All cuDNN 9 C-API enum constants are verified directly against NVIDIA cuDNN 9 headers.
// - Falls back gracefully (returning non-zero) whenever cuDNN 9 is absent or does not support a
//   given shape, allowing callers to fall back seamlessly to Strassen's portable PTX MMA FA2 /
//   strip-tiled im2col+cuBLASLt paths.
// - Execution plans & workspaces are cached and pre-built outside CUDA Graph capture so steady-state
//   `strassen_cudnn_sdpa_bf16` and `strassen_cudnn_conv2d_bf16` calls are 100% CUDA Graph capturable.

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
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
constexpr int kCudnnDataBfloat16 = 9;

// cudnnTensorFormat_t
constexpr int kCudnnTensorNchw = 0;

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

// cudnnReduceTensorOp_t
constexpr int kCudnnReduceTensorAdd = 0;
constexpr int kCudnnReduceTensorMax = 3;

// cudnnBackendHeurMode_t
constexpr int kCudnnHeurModeFallback = 2;
constexpr int kCudnnHeurModeA = 3;

// cudnnBackendDescriptorType_t
constexpr int kCudnnBackendPointwiseDesc = 0;
constexpr int kCudnnBackendEngineCfgDesc = 3;
constexpr int kCudnnBackendEngineHeurDesc = 4;
constexpr int kCudnnBackendExecutionPlanDesc = 5;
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
constexpr int kCudnnTypeVoidPtr = 6;
constexpr int kCudnnTypeHeurMode = 8;
constexpr int kCudnnTypePointwiseMode = 14;
constexpr int kCudnnTypeBackendDescriptor = 15;
constexpr int kCudnnTypeReductionOp = 18;

// cudnnBackendAttributeName_t
constexpr int kCudnnAttrPointwiseMode = 0;
constexpr int kCudnnAttrPointwiseMathPrec = 1;
constexpr int kCudnnAttrEngineHeurMode = 200;
constexpr int kCudnnAttrEngineHeurOpGraph = 201;
constexpr int kCudnnAttrEngineHeurResults = 202;
constexpr int kCudnnAttrExecPlanHandle = 400;
constexpr int kCudnnAttrExecPlanEngineConfig = 401;
constexpr int kCudnnAttrExecPlanWorkspaceSize = 402;
constexpr int kCudnnAttrOpPointwisePwDesc = 750;
constexpr int kCudnnAttrOpPointwiseXDesc = 751;
constexpr int kCudnnAttrOpPointwiseBDesc = 752;
constexpr int kCudnnAttrOpPointwiseYDesc = 753;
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
constexpr int64_t kUidBmm1Out = 100;
constexpr int64_t kUidScaledOut = 101;
constexpr int64_t kUidMaxOut = 102;
constexpr int64_t kUidSubOut = 103;
constexpr int64_t kUidExpOut = 104;
constexpr int64_t kUidSumOut = 105;
constexpr int64_t kUidLogOut = 106;
constexpr int64_t kUidStatsOut = 107;
constexpr int64_t kUidProbOut = 108;

// ---------------------------------------------------------------------------
// Dynamic symbol table loaded from libcudnn.so.9 (+ split cuDNN 9 libs)
// ---------------------------------------------------------------------------

struct CudnnApi {
    void* libs[4] = {nullptr, nullptr, nullptr, nullptr};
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
            void* p = dlsym(libs[i], name);
            if (p != nullptr) {
                out = reinterpret_cast<Fn>(p);
                return true;
            }
        }
        return false;
    }

    void try_dlopen(const char* soname) {
        if (num_libs >= 4) {
            return;
        }
        void* h = dlopen(soname, RTLD_LAZY | RTLD_GLOBAL);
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
        try_dlopen("libcudnn.so.9");
        if (num_libs == 0) {
            try_dlopen("libcudnn.so");
        }
        try_dlopen("libcudnn_graph.so.9");
        try_dlopen("libcudnn_cnn.so.9");
        try_dlopen("libcudnn_ops.so.9");

        if (num_libs == 0) {
            return;
        }

        const bool core_ok =
            load_sym("cudnnGetVersion", get_version) &&
            load_sym("cudnnCreate", create) &&
            load_sym("cudnnDestroy", destroy) &&
            load_sym("cudnnSetStream", set_stream);
        if (!core_ok) {
            return;
        }

        version = get_version();
        if (version < 90000) {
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

    bool operator==(const SdpaPlanKey& o) const {
        return device == o.device && batch == o.batch && heads == o.heads &&
               seq_q == o.seq_q && seq_k == o.seq_k && head_dim == o.head_dim &&
               q_stride == o.q_stride && k_stride == o.k_stride &&
               v_stride == o.v_stride && o_stride == o.o_stride;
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
        return static_cast<size_t>(h);
    }
};

struct CachedSdpaPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_bytes = 0;
    bool supported = false;
};

struct DeviceCudnnState {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    bool conv_warmed = false;
    bool failed = false;
};

struct GlobalState {
    std::mutex mu;
    CudnnApi api;
    std::unordered_map<int, DeviceCudnnState> devices;
    std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash> sdpa_plans;
};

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

cudnnBackendDescriptor_t make_pointwise_op(
    DescScope& scope,
    int mode,
    cudnnBackendDescriptor_t x,
    cudnnBackendDescriptor_t b_opt,
    cudnnBackendDescriptor_t y) {
    const auto& api = scope.api;
    cudnnBackendDescriptor_t pw = scope.create(kCudnnBackendPointwiseDesc);
    cudnnBackendDescriptor_t op = scope.create(kCudnnBackendOpPointwiseDesc);
    if (pw == nullptr || op == nullptr) {
        return nullptr;
    }
    const int prec = kCudnnDataFloat;
    if (api.backend_set_attr(pw, kCudnnAttrPointwiseMode, kCudnnTypePointwiseMode, 1, &mode) != kCudnnStatusSuccess ||
        api.backend_set_attr(pw, kCudnnAttrPointwiseMathPrec, kCudnnTypeDataType, 1, &prec) != kCudnnStatusSuccess ||
        api.backend_finalize(pw) != kCudnnStatusSuccess) {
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
    if (api.backend_finalize(op) != kCudnnStatusSuccess) {
        return nullptr;
    }
    return op;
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
CachedSdpaPlan build_sdpa_plan_locked(
    GlobalState& g,
    DeviceCudnnState& ds,
    const SdpaPlanKey& key) {
    CachedSdpaPlan result;
    const auto& api = g.api;
    DescScope scope(api);

    const int64_t b = key.batch;
    const int64_t h = key.heads;
    const int64_t sq = key.seq_q;
    const int64_t sk = key.seq_k;
    const int64_t d = key.head_dim;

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

    cudnnBackendDescriptor_t ops[10] = {
        make_matmul_op(scope, t_q, t_kt, t_bmm1),
        make_pointwise_op(scope, kCudnnPointwiseMul, t_bmm1, t_scale, t_scaled),
        make_reduction_op(scope, kCudnnReduceTensorMax, t_scaled, t_max),
        make_pointwise_op(scope, kCudnnPointwiseSub, t_scaled, t_max, t_sub),
        make_pointwise_op(scope, kCudnnPointwiseExp, t_sub, nullptr, t_exp),
        make_reduction_op(scope, kCudnnReduceTensorAdd, t_exp, t_sum),
        make_pointwise_op(scope, kCudnnPointwiseLog, t_sum, nullptr, t_log),
        make_pointwise_op(scope, kCudnnPointwiseAdd, t_max, t_log, t_stats),
        make_pointwise_op(scope, kCudnnPointwiseDiv, t_exp, t_sum, t_prob),
        make_matmul_op(scope, t_prob, t_v, t_o),
    };
    for (auto* op : ops) {
        if (op == nullptr) {
            return result;
        }
    }

    auto op_graph = scope.create(kCudnnBackendOpGraphDesc);
    if (op_graph == nullptr ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphHandle, kCudnnTypeHandle, 1, &ds.handle) != kCudnnStatusSuccess ||
        api.backend_set_attr(op_graph, kCudnnAttrOpGraphOps, kCudnnTypeBackendDescriptor, 10, ops) != kCudnnStatusSuccess ||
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
                        cudaFree(ds.workspace);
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

}  // namespace strassen_cudnn

extern "C" {

int strassen_cudnn_sdpa_available() {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return 0;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    return strassen_cudnn::ensure_device_handle_locked(g, dev, true) != nullptr ? 1 : 0;
}

int strassen_cudnn_sdpa_prepare(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& g = strassen_cudnn::state();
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
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const strassen_cudnn::SdpaPlanKey key{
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
    };
    auto it = g.sdpa_plans.find(key);
    if (it == g.sdpa_plans.end()) {
        auto built = strassen_cudnn::build_sdpa_plan_locked(g, *ds, key);
        it = g.sdpa_plans.emplace(key, built).first;
    }
    return it->second.supported ? static_cast<int>(cudaSuccess)
                                : static_cast<int>(cudaErrorNotSupported);
}

int strassen_cudnn_sdpa_bf16(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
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

    const bool capturing = strassen_cudnn::stream_is_capturing(stream);
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.graph_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const strassen_cudnn::SdpaPlanKey key{
        dev, batch, heads, seq_q, seq_k, head_dim, eff_q, eff_k, eff_v, eff_o,
    };
    auto it = g.sdpa_plans.find(key);
    if (it == g.sdpa_plans.end()) {
        if (capturing) {
            // Never finalize new cuDNN plans or allocate workspace during CUDA Graph capture.
            return static_cast<int>(cudaErrorNotSupported);
        }
        auto built = strassen_cudnn::build_sdpa_plan_locked(g, *ds, key);
        it = g.sdpa_plans.emplace(key, built).first;
    }
    if (!it->second.supported || it->second.plan == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (it->second.workspace_bytes > 0 &&
        static_cast<size_t>(it->second.workspace_bytes) > ds->workspace_cap) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const auto& api = g.api;
    if (api.set_stream(ds->handle, stream) != strassen_cudnn::kCudnnStatusSuccess) {
        return static_cast<int>(cudaErrorUnknown);
    }

    strassen_cudnn::cudnnBackendDescriptor_t vpack = nullptr;
    if (api.backend_create_desc(strassen_cudnn::kCudnnBackendVariantPackDesc, &vpack) !=
            strassen_cudnn::kCudnnStatusSuccess ||
        vpack == nullptr) {
        return static_cast<int>(cudaErrorUnknown);
    }

    const int64_t uids[5] = {
        strassen_cudnn::kUidQ,
        strassen_cudnn::kUidK,
        strassen_cudnn::kUidV,
        strassen_cudnn::kUidScale,
        strassen_cudnn::kUidO,
    };
    void* ptrs[5] = {
        const_cast<void*>(q),
        const_cast<void*>(k),
        const_cast<void*>(v),
        &eff_scale,
        out,
    };
    void* ws_ptr = it->second.workspace_bytes > 0 ? ds->workspace : nullptr;

    int rc = static_cast<int>(cudaErrorUnknown);
    if (api.backend_set_attr(
            vpack, strassen_cudnn::kCudnnAttrVariantPackUniqueIds, strassen_cudnn::kCudnnTypeInt64, 5, uids) ==
            strassen_cudnn::kCudnnStatusSuccess &&
        api.backend_set_attr(
            vpack, strassen_cudnn::kCudnnAttrVariantPackDataPtrs, strassen_cudnn::kCudnnTypeVoidPtr, 5, ptrs) ==
            strassen_cudnn::kCudnnStatusSuccess &&
        api.backend_set_attr(
            vpack, strassen_cudnn::kCudnnAttrVariantPackWorkspace, strassen_cudnn::kCudnnTypeVoidPtr, 1, &ws_ptr) ==
            strassen_cudnn::kCudnnStatusSuccess &&
        api.backend_finalize(vpack) == strassen_cudnn::kCudnnStatusSuccess &&
        api.backend_execute(ds->handle, it->second.plan, vpack) == strassen_cudnn::kCudnnStatusSuccess) {
        rc = static_cast<int>(cudaSuccess);
    }
    api.backend_destroy_desc(vpack);
    return rc;
}

int strassen_cudnn_conv2d_available() {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.cnn_ready) {
        return 0;
    }
    const int dev = strassen_cudnn::current_cuda_device();
    return strassen_cudnn::ensure_device_handle_locked(g, dev, true) != nullptr ? 1 : 0;
}

int strassen_cudnn_conv2d_bf16(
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
    std::lock_guard<std::mutex> lock(g.mu);
    g.api.ensure_loaded();
    if (!g.api.cnn_ready) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, !capturing);
    if (ds == nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (capturing && !ds->conv_warmed) {
        // Avoid lazy cuDNN CNN engine initialization inside CUDA Graph capture.
        return static_cast<int>(cudaErrorNotSupported);
    }

    const auto& api = g.api;
    if (api.set_stream(ds->handle, stream) != strassen_cudnn::kCudnnStatusSuccess) {
        return static_cast<int>(cudaErrorUnknown);
    }

    strassen_cudnn::cudnnTensorDescriptor_t x_desc = nullptr;
    strassen_cudnn::cudnnTensorDescriptor_t y_desc = nullptr;
    strassen_cudnn::cudnnFilterDescriptor_t w_desc = nullptr;
    strassen_cudnn::cudnnConvolutionDescriptor_t c_desc = nullptr;

    auto cleanup = [&]() {
        if (c_desc != nullptr) api.destroy_conv_desc(c_desc);
        if (w_desc != nullptr) api.destroy_filter_desc(w_desc);
        if (y_desc != nullptr) api.destroy_tensor_desc(y_desc);
        if (x_desc != nullptr) api.destroy_tensor_desc(x_desc);
    };

    if (api.create_tensor_desc(&x_desc) != strassen_cudnn::kCudnnStatusSuccess ||
        api.create_tensor_desc(&y_desc) != strassen_cudnn::kCudnnStatusSuccess ||
        api.create_filter_desc(&w_desc) != strassen_cudnn::kCudnnStatusSuccess ||
        api.create_conv_desc(&c_desc) != strassen_cudnn::kCudnnStatusSuccess) {
        cleanup();
        return static_cast<int>(cudaErrorUnknown);
    }

    if (api.set_tensor_4d_desc(
            x_desc, strassen_cudnn::kCudnnTensorNchw, strassen_cudnn::kCudnnDataBfloat16, n, c_in, h_in, w_in) !=
            strassen_cudnn::kCudnnStatusSuccess ||
        api.set_tensor_4d_desc(
            y_desc, strassen_cudnn::kCudnnTensorNchw, strassen_cudnn::kCudnnDataBfloat16, n, c_out, h_out, w_out) !=
            strassen_cudnn::kCudnnStatusSuccess ||
        api.set_filter_4d_desc(
            w_desc, strassen_cudnn::kCudnnDataBfloat16, strassen_cudnn::kCudnnTensorNchw, c_out, c_in, kh, kw) !=
            strassen_cudnn::kCudnnStatusSuccess ||
        api.set_conv_2d_desc(
            c_desc,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            strassen_cudnn::kCudnnCrossCorrelation,
            strassen_cudnn::kCudnnDataFloat) != strassen_cudnn::kCudnnStatusSuccess) {
        cleanup();
        return static_cast<int>(cudaErrorNotSupported);
    }
    // Enable Tensor Core BF16 MMA math; ignore failure on GPUs that fall back to default math.
    (void)api.set_conv_math_type(c_desc, strassen_cudnn::kCudnnTensorOpMath);

    int algo = strassen_cudnn::kCudnnConvFwdImplicitPrecompGemm;
    size_t ws_needed = 0;
    bool algo_ok =
        api.get_conv_fwd_ws_size(ds->handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed) ==
            strassen_cudnn::kCudnnStatusSuccess &&
        ws_needed <= workspace_bytes &&
        (ws_needed == 0 || workspace != nullptr);
    if (!algo_ok) {
        algo = strassen_cudnn::kCudnnConvFwdImplicitGemm;
        ws_needed = 0;
        algo_ok =
            api.get_conv_fwd_ws_size(ds->handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed) ==
                strassen_cudnn::kCudnnStatusSuccess &&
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
        ds->handle,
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
    if (status == strassen_cudnn::kCudnnStatusSuccess) {
        if (!capturing) {
            ds->conv_warmed = true;
        }
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(cudaErrorNotSupported);
}

}  // extern "C"
