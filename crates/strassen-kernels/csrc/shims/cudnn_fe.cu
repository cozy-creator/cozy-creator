// SPDX-License-Identifier: Apache-2.0
// Official NVIDIA `cudnn-frontend` v1.35.1 backend for Strassen Flash SDPA (BF16/F16, GQA,
// causal, optional bias) and Graph Tensor Core Conv2d (NHWC) / Conv3d (NDHWC, asymmetric
// temporal causal padding).
//
// Zero link-time `libcudnn` dependency (symbols resolved lazily via `cudnn_dlopen_trampoline.cpp`),
// zero `cudaMalloc` (caller-supplied `varena` workspace), bounded LRU plan cache, and 100% CUDA
// Graph capture safety.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "export.h"

#define CUDNN_FRONTEND_SKIP_JSON_LIB
#define NV_CUDNN_DISABLE_EXCEPTION
#if !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
#include <cudnn_frontend.h>
#if !defined(_WIN32)
#pragma GCC visibility pop
#endif

namespace strassen_cudnn_loader {
STRASSEN_EXPORT bool ensure_loaded();
STRASSEN_EXPORT size_t loaded_version();
}  // namespace strassen_cudnn_loader

// Single shared 32x32 bank-conflict-free tiled transpose kernel (`custom/layout.cu`).
extern cudaError_t launch_batched_transpose_bf16(
    const void* src, void* dst, int batch, int64_t rows, int64_t cols, cudaStream_t stream);
extern cudaError_t launch_batched_transpose_f32(
    const void* src, void* dst, int batch, int64_t rows, int64_t cols, cudaStream_t stream);

namespace strassen_cudnn {
namespace {

namespace fe = cudnn_frontend;

constexpr int64_t kUidQ = 1, kUidK = 2, kUidV = 3, kUidScale = 4, kUidO = 5, kUidBias = 6;
constexpr int64_t kUidConvX = 201, kUidConvW = 202, kUidConvY = 203;
constexpr size_t kMaxCachedPlans = 512;
constexpr size_t kMaxCachedPlanBytesPerPool = 64u * 1024u * 1024u;
constexpr size_t kEstimatedPlanDescBytes = 256u * 1024u;
constexpr size_t kEstimatedNegativeEntryBytes = 4u * 1024u;

inline size_t align_up_256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline int align_for_channels(int channels, size_t elem_bytes, uintptr_t ptr) {
    const size_t cb = static_cast<size_t>(channels) * elem_bytes;
    if ((cb & 15u) == 0u && (ptr & 15u) == 0u) return 16;
    if ((cb & 7u) == 0u && (ptr & 7u) == 0u) return 8;
    if ((cb & 3u) == 0u && (ptr & 3u) == 0u) return 4;
    return static_cast<int>(elem_bytes);
}

inline int current_cuda_device() {
    int dev = 0;
    return (cudaGetDevice(&dev) == cudaSuccess) ? dev : 0;
}

inline bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}

inline size_t fnv1a_hash(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return static_cast<size_t>(h);
}

struct SdpaPlanKey {
    int device, dt, batch, h_q, h_kv, seq_q, seq_k, head_dim;
    int64_t q_bs, q_s, k_bs, k_s, v_bs, v_s, o_bs, o_s;
    int causal, has_bias, bias_b, bias_h, bias_q, bias_k, bias_is_f32, _pad;
    bool operator==(const SdpaPlanKey&) const = default;
};
struct ConvPlanKey {
    int device, dt, n, c_in, h_in, w_in, c_out, kh, kw;
    int stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w;
    int x_align, w_align, y_align;
    bool operator==(const ConvPlanKey&) const = default;
};
struct Conv3dPlanKey {
    int device, dt, n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw;
    int stride_t, stride_h, stride_w, pad_t_left, pad_t_right, pad_h, pad_w;
    int dilation_t, dilation_h, dilation_w, x_align, w_align, y_align;
    bool operator==(const Conv3dPlanKey&) const = default;
};

static_assert(std::has_unique_object_representations_v<SdpaPlanKey>);
static_assert(std::has_unique_object_representations_v<ConvPlanKey>);
static_assert(std::has_unique_object_representations_v<Conv3dPlanKey>);

template <typename T>
struct PodHash {
    size_t operator()(const T& k) const { return fnv1a_hash(&k, sizeof(T)); }
};

constexpr int kDtFloat = 0, kDtHalf = 2, kDtBfloat16 = 9;
inline fe::DataType_t to_fe_dt(int dt) {
    if (dt == kDtFloat) return fe::DataType_t::FLOAT;
    if (dt == kDtHalf) return fe::DataType_t::HALF;
    return fe::DataType_t::BFLOAT16;
}

template <typename Key>
struct PlanCache {
    struct Entry {
        std::shared_ptr<fe::graph::Graph> graph;
        int64_t workspace_bytes = 0;
        size_t host_bytes = 0;
        bool supported = false;
        typename std::list<Key>::iterator lru_it;
    };
    using Map = std::unordered_map<Key, Entry, PodHash<Key>>;
    Map map;
    std::list<Key> lru;
    size_t bytes = 0;

    static size_t estimate_bytes(const std::shared_ptr<fe::graph::Graph>& g, int64_t ws) {
        if (!g) return kEstimatedNegativeEntryBytes;
        const size_t meta = ws > 0 ? std::min<size_t>(static_cast<size_t>(ws) / 64u, 512u * 1024u) : 0u;
        return kEstimatedPlanDescBytes + meta;
    }

    typename Map::iterator end() { return map.end(); }

    typename Map::iterator find(const Key& k) {
        auto it = map.find(k);
        if (it != map.end()) lru.splice(lru.begin(), lru, it->second.lru_it);
        return it;
    }

    typename Map::iterator insert(const Key& k, Entry e) {
        e.host_bytes = estimate_bytes(e.graph, e.workspace_bytes);
        if (auto it = map.find(k); it != map.end()) {
            bytes = bytes >= it->second.host_bytes ? bytes - it->second.host_bytes : 0u;
            lru.splice(lru.begin(), lru, it->second.lru_it);
            e.lru_it = it->second.lru_it;
            it->second = std::move(e);
            bytes += it->second.host_bytes;
            return it;
        }
        while ((map.size() >= kMaxCachedPlans || (bytes + e.host_bytes > kMaxCachedPlanBytesPerPool && !map.empty())) &&
               !lru.empty()) {
            auto ev = map.find(lru.back());
            lru.pop_back();
            if (ev != map.end()) {
                bytes = bytes >= ev->second.host_bytes ? bytes - ev->second.host_bytes : 0u;
                map.erase(ev);
            }
        }
        lru.push_front(k);
        e.lru_it = lru.begin();
        bytes += e.host_bytes;
        return map.emplace(k, std::move(e)).first;
    }
};

struct DeviceState {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    cudaStream_t workspace_last_stream = nullptr;
    cudaEvent_t workspace_done_event = nullptr;
    void* conv_scratch = nullptr;
    size_t conv_scratch_cap = 0;
    cudaStream_t conv_scratch_last_stream = nullptr;
    cudaEvent_t conv_scratch_done_event = nullptr;
    uint64_t scratch_generation = 0;
    bool failed = false;
};

struct SharedBufGuard {
    cudaStream_t stream = nullptr;
    bool capturing = false, active = false;
    cudaStream_t* last_stream = nullptr;
    cudaEvent_t* done_event = nullptr;
    SharedBufGuard() = default;
    SharedBufGuard(const SharedBufGuard&) = delete;
    SharedBufGuard& operator=(const SharedBufGuard&) = delete;
    bool acquire(cudaStream_t s, bool cap, cudaStream_t& ls, cudaEvent_t& ev) {
        if (ls != nullptr && ls != s) {
            if (cap) return false;
            if (ev != nullptr && cudaStreamWaitEvent(s, ev, 0) != cudaSuccess) return false;
        }
        stream = s; capturing = cap; last_stream = &ls; done_event = &ev; active = true;
        return true;
    }
    ~SharedBufGuard() {
        if (!active) return;
        *last_stream = stream;
        if (!capturing) {
            if (*done_event == nullptr) (void)cudaEventCreateWithFlags(done_event, cudaEventDisableTiming);
            if (*done_event != nullptr) (void)cudaEventRecord(*done_event, stream);
        }
    }
};

struct GlobalState {
    std::mutex mu;
    std::unordered_map<int, DeviceState> devices;
    PlanCache<SdpaPlanKey> sdpa_plans;
    PlanCache<ConvPlanKey> conv_plans;
    PlanCache<Conv3dPlanKey> conv3d_plans;
};

GlobalState& state() {
    static auto* g = new GlobalState();
    return *g;
}

DeviceState* ensure_device_handle_locked(GlobalState& g, int dev, bool allow_create) {
    auto& ds = g.devices[dev];
    if (ds.handle != nullptr) return &ds;
    if (ds.failed || !allow_create) return nullptr;
    if (cudnnCreate(&ds.handle) != CUDNN_STATUS_SUCCESS || ds.handle == nullptr) {
        ds.failed = true;
        return nullptr;
    }
    return &ds;
}

bool finalize_fe_graph(
    fe::graph::Graph& graph,
    cudnnHandle_t handle,
    const std::vector<fe::HeurMode_t>& modes,
    int64_t& out_ws) {
    if (graph.validate().is_bad()) return false;
    if (graph.build_operation_graph(handle).is_bad()) return false;
    if (graph.create_execution_plans(modes).is_bad()) return false;
    if (graph.check_support().is_bad()) return false;
    if (graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE).is_bad()) return false;
    int64_t ws = 0;
    if (graph.get_workspace_size(ws).is_bad()) return false;
    out_ws = ws > 0 ? ws : 0;
    return true;
}

PlanCache<SdpaPlanKey>::Entry build_sdpa_plan_locked(DeviceState& ds, const SdpaPlanKey& k) {
    PlanCache<SdpaPlanKey>::Entry res;
    if (k.h_q <= 0 || k.h_kv <= 0 || (k.h_q % k.h_kv) != 0 || (k.causal && k.seq_q > k.seq_k)) return res;

    const auto io_dt = to_fe_dt(k.dt);
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(io_dt)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    auto t_q = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("Q").set_uid(kUidQ).set_alignment(16)
        .set_dim({k.batch, k.h_q, k.seq_q, k.head_dim})
        .set_stride({k.q_bs, k.head_dim, k.q_s, 1}));
    auto t_k = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("K").set_uid(kUidK).set_alignment(16)
        .set_dim({k.batch, k.h_kv, k.seq_k, k.head_dim})
        .set_stride({k.k_bs, k.head_dim, k.k_s, 1}));
    auto t_v = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("V").set_uid(kUidV).set_alignment(16)
        .set_dim({k.batch, k.h_kv, k.seq_k, k.head_dim})
        .set_stride({k.v_bs, k.head_dim, k.v_s, 1}));
    auto t_scale = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("attn_scale").set_uid(kUidScale)
        .set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1})
        .set_data_type(fe::DataType_t::FLOAT).set_is_pass_by_value(true));

    auto opts = fe::graph::SDPA_attributes()
        .set_name("sdpa").set_generate_stats(false).set_attn_scale(t_scale);

    if (k.has_bias) {
        if (k.bias_b <= 0 || k.bias_h <= 0 || k.bias_q <= 0 || k.bias_k != k.seq_k) return res;
        const int64_t bb = k.bias_b, hb = k.bias_h, qb = k.bias_q, kb = k.bias_k;
        const int64_t eb = k.bias_is_f32 ? 4 : 2;
        auto t_bias = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("bias").set_uid(kUidBias)
            .set_data_type(k.bias_is_f32 ? fe::DataType_t::FLOAT : io_dt)
            .set_dim({bb, hb, qb, kb}).set_stride({hb * qb * kb, qb * kb, kb, 1})
            .set_alignment(((kb * eb) % 16 == 0) ? 16 : eb));
        opts.set_bias(t_bias);
    }
    if (k.causal) {
        opts.set_diagonal_alignment(
                k.seq_q == k.seq_k ? fe::DiagonalAlignment_t::TOP_LEFT : fe::DiagonalAlignment_t::BOTTOM_RIGHT)
            .set_diagonal_band_right_bound(0);
    }

    auto [t_o, t_stats] = graph->sdpa(t_q, t_k, t_v, opts);
    (void)t_stats;
    t_o->set_output(true).set_uid(kUidO).set_alignment(16)
        .set_dim({k.batch, k.h_q, k.seq_q, k.head_dim})
        .set_stride({k.o_bs, k.head_dim, k.o_s, 1});

    int64_t ws = 0;
    if (finalize_fe_graph(*graph, ds.handle, {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}, ws)) {
        res.graph = std::move(graph);
        res.workspace_bytes = ws;
        res.supported = true;
    }
    return res;
}

template <typename EntryT>
EntryT build_conv_nd_plan_locked(
    DeviceState& ds,
    int dt,
    const std::vector<int64_t>& x_dims,
    const std::vector<int64_t>& x_strides,
    const std::vector<int64_t>& w_dims,
    const std::vector<int64_t>& w_strides,
    const std::vector<int64_t>& y_dims,
    const std::vector<int64_t>& y_strides,
    const std::vector<int64_t>& pre_pads,
    const std::vector<int64_t>& post_pads,
    const std::vector<int64_t>& strides,
    const std::vector<int64_t>& dilations,
    int x_align, int w_align, int y_align) {
    EntryT res;
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(to_fe_dt(dt))
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    auto t_x = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("X").set_uid(kUidConvX).set_dim(x_dims).set_stride(x_strides).set_alignment(x_align));
    auto t_w = graph->tensor(fe::graph::Tensor_attributes()
        .set_name("W").set_uid(kUidConvW).set_dim(w_dims).set_stride(w_strides).set_alignment(w_align));
    auto t_y = graph->conv_fprop(
        t_x, t_w,
        fe::graph::Conv_fprop_attributes()
            .set_name("conv_fprop").set_pre_padding(pre_pads).set_post_padding(post_pads)
            .set_stride(strides).set_dilation(dilations)
            .set_compute_data_type(fe::DataType_t::FLOAT));
    t_y->set_output(true).set_uid(kUidConvY).set_dim(y_dims).set_stride(y_strides).set_alignment(y_align);

    int64_t ws = 0;
    if (finalize_fe_graph(*graph, ds.handle, {fe::HeurMode_t::A, fe::HeurMode_t::B, fe::HeurMode_t::FALLBACK}, ws)) {
        res.graph = std::move(graph);
        res.workspace_bytes = ws;
        res.supported = true;
    }
    return res;
}

PlanCache<ConvPlanKey>::Entry build_conv2d_plan_locked(DeviceState& ds, const ConvPlanKey& k) {
    const int64_t h_out = (static_cast<int64_t>(k.h_in) + 2LL * k.pad_h - (static_cast<int64_t>(k.kh - 1) * k.dilation_h + 1)) / k.stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(k.w_in) + 2LL * k.pad_w - (static_cast<int64_t>(k.kw - 1) * k.dilation_w + 1)) / k.stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return {};
    return build_conv_nd_plan_locked<PlanCache<ConvPlanKey>::Entry>(
        ds, k.dt,
        {k.n, k.c_in, k.h_in, k.w_in}, {int64_t(k.h_in) * k.w_in * k.c_in, 1, int64_t(k.w_in) * k.c_in, k.c_in},
        {k.c_out, k.c_in, k.kh, k.kw}, {int64_t(k.kh) * k.kw * k.c_in, 1, int64_t(k.kw) * k.c_in, k.c_in},
        {k.n, k.c_out, h_out, w_out}, {h_out * w_out * k.c_out, 1, w_out * k.c_out, k.c_out},
        {k.pad_h, k.pad_w}, {k.pad_h, k.pad_w}, {k.stride_h, k.stride_w}, {k.dilation_h, k.dilation_w},
        k.x_align, k.w_align, k.y_align);
}

PlanCache<Conv3dPlanKey>::Entry build_conv3d_plan_locked(DeviceState& ds, const Conv3dPlanKey& k) {
    const int64_t d_out = (static_cast<int64_t>(k.d_in) + k.pad_t_left + k.pad_t_right - (static_cast<int64_t>(k.kt - 1) * k.dilation_t + 1)) / k.stride_t + 1;
    const int64_t h_out = (static_cast<int64_t>(k.h_in) + 2LL * k.pad_h - (static_cast<int64_t>(k.kh - 1) * k.dilation_h + 1)) / k.stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(k.w_in) + 2LL * k.pad_w - (static_cast<int64_t>(k.kw - 1) * k.dilation_w + 1)) / k.stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) return {};
    return build_conv_nd_plan_locked<PlanCache<Conv3dPlanKey>::Entry>(
        ds, k.dt,
        {k.n, k.c_in, k.d_in, k.h_in, k.w_in},
        {int64_t(k.d_in) * k.h_in * k.w_in * k.c_in, 1, int64_t(k.h_in) * k.w_in * k.c_in, int64_t(k.w_in) * k.c_in, k.c_in},
        {k.c_out, k.c_in, k.kt, k.kh, k.kw},
        {int64_t(k.kt) * k.kh * k.kw * k.c_in, 1, int64_t(k.kh) * k.kw * k.c_in, int64_t(k.kw) * k.c_in, k.c_in},
        {k.n, k.c_out, d_out, h_out, w_out},
        {d_out * h_out * w_out * k.c_out, 1, h_out * w_out * k.c_out, w_out * k.c_out, k.c_out},
        {k.pad_t_left, k.pad_h, k.pad_w}, {k.pad_t_right, k.pad_h, k.pad_w},
        {k.stride_t, k.stride_h, k.stride_w}, {k.dilation_t, k.dilation_h, k.dilation_w},
        k.x_align, k.w_align, k.y_align);
}

int execute_graph_with_workspace(
    DeviceState& ds,
    const fe::graph::Graph& graph,
    int64_t ws_bytes,
    std::unordered_map<int64_t, void*>& vpack,
    void* caller_ws,
    size_t caller_ws_bytes,
    bool capturing,
    cudaStream_t stream) {
    void* ws_ptr = nullptr;
    SharedBufGuard ws_guard;
    const size_t ws_needed = ws_bytes > 0 ? static_cast<size_t>(ws_bytes) : 0u;
    if (ws_needed > 0) {
        if (caller_ws != nullptr && caller_ws_bytes >= ws_needed) {
            ws_ptr = caller_ws;
        } else if (ds.workspace != nullptr && ds.workspace_cap >= ws_needed &&
                   ws_guard.acquire(stream, capturing, ds.workspace_last_stream, ds.workspace_done_event)) {
            ws_ptr = ds.workspace;
        } else {
            return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
        }
    }
    if (cudnnSetStream(ds.handle, stream) != CUDNN_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
    auto st = graph.execute(ds.handle, vpack, ws_ptr);
    if (st.is_bad()) {
        std::fprintf(stderr, "[strassen_cudnn_fe] execute failed: %s\n", st.get_message().c_str());
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaSuccess);
}

int64_t sdpa_ws_impl(
    int dt, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, bool causal) {
    if (b <= 0 || h <= 0 || sq <= 0 || sk <= 0 || d <= 0 || (causal && sq > sk)) return -1;
    if (!strassen_cudnn_loader::ensure_loaded()) return -1;
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, true);
    if (!ds) return -1;
    const int64_t def = int64_t(h) * d;
    const int64_t eq = qs > 0 ? qs : def, ek = ks > 0 ? ks : def, ev = vs > 0 ? vs : def, eo = os > 0 ? os : def;
    const SdpaPlanKey key{dev, dt, b, h, h, sq, sk, d, sq * eq, eq, sk * ek, ek, sk * ev, ev, sq * eo, eo,
                          causal ? 1 : 0, 0, 0, 0, 0, 0, 0, 0};
    auto it = g.sdpa_plans.find(key);
    if (it == g.sdpa_plans.end()) it = g.sdpa_plans.insert(key, build_sdpa_plan_locked(*ds, key));
    return (it->second.supported && it->second.graph) ? it->second.workspace_bytes : -1;
}

int execute_sdpa_ex_impl(
    int dt, const void* q, const void* k, const void* v, void* out,
    int b, int h_q, int h_kv, int sq, int sk, int d,
    int64_t qbs, int64_t qs, int64_t kbs, int64_t ks, int64_t vbs, int64_t vs, int64_t obs, int64_t os,
    float scale, bool causal, const void* bias, int bb, int bh, int bq, int bk, bool bias_f32,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (b <= 0 || h_q <= 0 || h_kv <= 0 || (h_q % h_kv) != 0 || sq <= 0 || sk <= 0 || d <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (causal && sq > sk) return static_cast<int>(cudaErrorNotSupported);
    const bool has_bias = bias != nullptr;
    if (has_bias) {
        const size_t eb = bias_f32 ? 4u : 2u;
        const size_t req = (bk > 0 && ((size_t(bk) * eb) % 16u == 0u)) ? 16u : eb;
        if (bb <= 0 || bh <= 0 || bq <= 0 || bk != sk || (reinterpret_cast<uintptr_t>(bias) % req) != 0u)
            return static_cast<int>(cudaErrorNotSupported);
    }
    const uintptr_t pa = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                         reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(out);
    if ((pa & 15u) != 0u) return static_cast<int>(cudaErrorNotSupported);
    const int64_t dq = int64_t(h_q) * d, dkv = int64_t(h_kv) * d;
    const int64_t eq = qs > 0 ? qs : dq, ek = ks > 0 ? ks : dkv, ev = vs > 0 ? vs : dkv, eo = os > 0 ? os : dq;
    const int64_t eqb = qbs >= 0 ? qbs : sq * eq, ekb = kbs >= 0 ? kbs : sk * ek;
    const int64_t evb = vbs >= 0 ? vbs : sk * ev, eob = obs >= 0 ? obs : sq * eo;
    if ((eq | ek | ev | eo | eqb | ekb | evb | eob) & 7) return static_cast<int>(cudaErrorNotSupported);
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (!ds) return static_cast<int>(cudaErrorNotSupported);

    const SdpaPlanKey key{dev, dt, b, h_q, h_kv, sq, sk, d, eqb, eq, ekb, ek, evb, ev, eob, eo,
                          causal ? 1 : 0, has_bias ? 1 : 0, has_bias ? bb : 0, has_bias ? bh : 0,
                          has_bias ? bq : 0, has_bias ? bk : 0, (has_bias && bias_f32) ? 1 : 0, 0};
    auto it = g.sdpa_plans.find(key);
    if (it == g.sdpa_plans.end()) {
        if (capturing) return static_cast<int>(cudaErrorNotSupported);
        it = g.sdpa_plans.insert(key, build_sdpa_plan_locked(*ds, key));
    }
    if (!it->second.supported || !it->second.graph) return static_cast<int>(cudaErrorNotSupported);

    float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(d)));
    std::unordered_map<int64_t, void*> vpack = {
        {kUidQ, const_cast<void*>(q)}, {kUidK, const_cast<void*>(k)}, {kUidV, const_cast<void*>(v)},
        {kUidScale, &eff_scale}, {kUidO, out},
    };
    if (has_bias) vpack[kUidBias] = const_cast<void*>(bias);
    return execute_graph_with_workspace(*ds, *it->second.graph, it->second.workspace_bytes, vpack, ws, ws_bytes, capturing, stream);
}

int execute_conv2d_nhwc_impl(
    int dt, const void* x, const void* w, void* y,
    int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (n <= 0 || ci <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int ho = (hi + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1;
    const int wo = (wi + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
    if (ho <= 0 || wo <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (!ds) return static_cast<int>(cudaErrorNotSupported);

    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, reinterpret_cast<uintptr_t>(x)),
                          align_for_channels(ci, 2u, reinterpret_cast<uintptr_t>(w)),
                          align_for_channels(co, 2u, reinterpret_cast<uintptr_t>(y))};
    auto it = g.conv_plans.find(key);
    if (it == g.conv_plans.end()) {
        if (capturing) return static_cast<int>(cudaErrorNotSupported);
        it = g.conv_plans.insert(key, build_conv2d_plan_locked(*ds, key));
    }
    if (!it->second.supported || !it->second.graph) return static_cast<int>(cudaErrorNotSupported);
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, const_cast<void*>(x)}, {kUidConvW, const_cast<void*>(w)}, {kUidConvY, y}};
    return execute_graph_with_workspace(*ds, *it->second.graph, it->second.workspace_bytes, vpack, ws, ws_bytes, capturing, stream);
}

int execute_conv2d_nchw_impl(
    int dt, const void* x, const void* w, void* y,
    int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw,
    void* scratch, size_t scratch_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (n <= 0 || ci <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int ho = (hi + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1;
    const int wo = (wi + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
    if (ho <= 0 || wo <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (!ds) return static_cast<int>(cudaErrorNotSupported);

    const size_t xb = align_up_256(size_t(n) * ci * hi * wi * 2u);
    const size_t wb = align_up_256(size_t(co) * ci * kh * kw * 2u);
    const size_t yb = align_up_256(size_t(n) * co * ho * wo * 2u);
    const size_t need = xb + wb + yb;
    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, 0), align_for_channels(ci, 2u, 0), align_for_channels(co, 2u, 0)};
    auto it = g.conv_plans.find(key);
    if (it == g.conv_plans.end() && !capturing) it = g.conv_plans.insert(key, build_conv2d_plan_locked(*ds, key));
    if (it == g.conv_plans.end() || !it->second.supported || !it->second.graph)
        return static_cast<int>(cudaErrorNotSupported);

    const size_t ws_need = it->second.workspace_bytes > 0 ? size_t(it->second.workspace_bytes) : 0u;
    void* base_ptr = nullptr;
    void* cws = ws;
    size_t cws_bytes = ws_bytes;
    SharedBufGuard scratch_guard;
    if (scratch != nullptr && scratch_bytes >= need) {
        base_ptr = scratch;
    } else if (ws != nullptr && ws_bytes >= need + ws_need) {
        base_ptr = ws;
        cws = static_cast<uint8_t*>(ws) + need;
        cws_bytes = ws_bytes - need;
    } else if (ds->conv_scratch != nullptr && ds->conv_scratch_cap >= need &&
               scratch_guard.acquire(stream, capturing, ds->conv_scratch_last_stream, ds->conv_scratch_done_event)) {
        base_ptr = ds->conv_scratch;
    } else {
        return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
    }

    auto* base = static_cast<uint8_t*>(base_ptr);
    void *x_nhwc = base, *w_buf = base + xb, *y_nhwc = base + xb + wb;
    const bool skip_w = (kh == 1 && kw == 1 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    if (auto err = launch_batched_transpose_bf16(x, x_nhwc, n, ci, int64_t(hi) * wi, stream); err != cudaSuccess)
        return static_cast<int>(err);
    if (!skip_w) {
        if (auto err = launch_batched_transpose_bf16(w, w_buf, co, ci, int64_t(kh) * kw, stream); err != cudaSuccess)
            return static_cast<int>(err);
    }
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, x_nhwc}, {kUidConvW, const_cast<void*>(skip_w ? w : w_buf)}, {kUidConvY, y_nhwc}};
    const int rc = execute_graph_with_workspace(*ds, *it->second.graph, it->second.workspace_bytes, vpack, cws, cws_bytes, capturing, stream);
    if (rc != static_cast<int>(cudaSuccess)) return rc;
    return static_cast<int>(launch_batched_transpose_bf16(y_nhwc, y, n, int64_t(ho) * wo, co, stream));
}

int execute_conv3d_ndhwc_impl(
    const void* x, const void* w, void* y, int dt, size_t eb,
    int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (!x || !w || !y || n <= 0 || ci <= 0 || di <= 0 || hi <= 0 || wi <= 0 || co <= 0 ||
        kt <= 0 || kh <= 0 || kw <= 0 || st <= 0 || sh <= 0 || sw <= 0 ||
        ptl < 0 || ptr < 0 || ph < 0 || pw < 0 || dlt <= 0 || dlh <= 0 || dlw <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int64_t d_out = (int64_t(di) + ptl + ptr - (int64_t(kt - 1) * dlt + 1)) / st + 1;
    const int64_t h_out = (int64_t(hi) + 2LL * ph - (int64_t(kh - 1) * dlh + 1)) / sh + 1;
    const int64_t w_out = (int64_t(wi) + 2LL * pw - (int64_t(kw - 1) * dlw + 1)) / sw + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (!ds) return static_cast<int>(cudaErrorNotSupported);

    const Conv3dPlanKey key{dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
                            align_for_channels(ci, eb, reinterpret_cast<uintptr_t>(x)),
                            align_for_channels(ci, eb, reinterpret_cast<uintptr_t>(w)),
                            align_for_channels(co, eb, reinterpret_cast<uintptr_t>(y))};
    auto it = g.conv3d_plans.find(key);
    if (it == g.conv3d_plans.end()) {
        if (capturing) return static_cast<int>(cudaErrorNotSupported);
        it = g.conv3d_plans.insert(key, build_conv3d_plan_locked(*ds, key));
    }
    if (!it->second.supported || !it->second.graph) return static_cast<int>(cudaErrorNotSupported);
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, const_cast<void*>(x)}, {kUidConvW, const_cast<void*>(w)}, {kUidConvY, y}};
    return execute_graph_with_workspace(*ds, *it->second.graph, it->second.workspace_bytes, vpack, ws, ws_bytes, capturing, stream);
}

int execute_conv3d_ncdhw_impl(
    const void* x, const void* w, void* y, int dt, size_t eb,
    int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* scratch, size_t scratch_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (!x || !w || !y || n <= 0 || ci <= 0 || di <= 0 || hi <= 0 || wi <= 0 || co <= 0 ||
        kt <= 0 || kh <= 0 || kw <= 0 || st <= 0 || sh <= 0 || sw <= 0 ||
        ptl < 0 || ptr < 0 || ph < 0 || pw < 0 || dlt <= 0 || dlh <= 0 || dlw <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int64_t d_out = (int64_t(di) + ptl + ptr - (int64_t(kt - 1) * dlt + 1)) / st + 1;
    const int64_t h_out = (int64_t(hi) + 2LL * ph - (int64_t(kh - 1) * dlh + 1)) / sh + 1;
    const int64_t w_out = (int64_t(wi) + 2LL * pw - (int64_t(kw - 1) * dlw + 1)) / sw + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, !capturing);
    if (!ds) return static_cast<int>(cudaErrorNotSupported);

    const size_t xb = align_up_256(size_t(n) * ci * di * hi * wi * eb);
    const size_t wb = align_up_256(size_t(co) * ci * kt * kh * kw * eb);
    const size_t yb = align_up_256(size_t(n) * co * size_t(d_out) * size_t(h_out) * size_t(w_out) * eb);
    const size_t need = xb + wb + yb;
    const Conv3dPlanKey key{dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
                            align_for_channels(ci, eb, 0), align_for_channels(ci, eb, 0), align_for_channels(co, eb, 0)};
    auto it = g.conv3d_plans.find(key);
    if (it == g.conv3d_plans.end() && !capturing) it = g.conv3d_plans.insert(key, build_conv3d_plan_locked(*ds, key));
    if (it == g.conv3d_plans.end() || !it->second.supported || !it->second.graph)
        return static_cast<int>(cudaErrorNotSupported);

    const size_t ws_need = it->second.workspace_bytes > 0 ? size_t(it->second.workspace_bytes) : 0u;
    void* base_ptr = nullptr;
    void* cws = ws;
    size_t cws_bytes = ws_bytes;
    bool use_shared = false;
    if (scratch != nullptr && scratch_bytes >= need) {
        base_ptr = scratch;
    } else if (ws != nullptr && ws_bytes >= need + ws_need) {
        base_ptr = ws;
        cws = static_cast<uint8_t*>(ws) + need;
        cws_bytes = ws_bytes - need;
    } else if (ds->conv_scratch != nullptr && ds->conv_scratch_cap >= need) {
        base_ptr = ds->conv_scratch;
        use_shared = true;
    } else {
        return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
    }

    if (ws_need > 0) {
        const bool c_ok = (cws != nullptr && cws_bytes >= ws_need);
        const bool d_ok = (ds->workspace != nullptr && ds->workspace_cap >= ws_need &&
                           (!capturing || ds->workspace_last_stream == nullptr || ds->workspace_last_stream == stream));
        if (!c_ok && !d_ok) return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorMemoryAllocation);
    }
    SharedBufGuard scratch_guard;
    if (use_shared && !scratch_guard.acquire(stream, capturing, ds->conv_scratch_last_stream, ds->conv_scratch_done_event))
        return static_cast<int>(capturing ? cudaErrorNotSupported : cudaErrorUnknown);

    auto* base = static_cast<uint8_t*>(base_ptr);
    void *x_ndhwc = base, *w_buf = base + xb, *y_ndhwc = base + xb + wb;
    const bool skip_w = (kt == 1 && kh == 1 && kw == 1 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    auto launch_tx = [&](const void* s, void* d, int b, int64_t r, int64_t c) {
        return (dt == kDtFloat) ? launch_batched_transpose_f32(s, d, b, r, c, stream)
                                : launch_batched_transpose_bf16(s, d, b, r, c, stream);
    };
    if (auto err = launch_tx(x, x_ndhwc, n, ci, int64_t(di) * hi * wi); err != cudaSuccess) return static_cast<int>(err);
    if (!skip_w) {
        if (auto err = launch_tx(w, w_buf, co, ci, int64_t(kt) * kh * kw); err != cudaSuccess) return static_cast<int>(err);
    }
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, x_ndhwc}, {kUidConvW, const_cast<void*>(skip_w ? w : w_buf)}, {kUidConvY, y_ndhwc}};
    const int rc = execute_graph_with_workspace(*ds, *it->second.graph, it->second.workspace_bytes, vpack, cws, cws_bytes, capturing, stream);
    if (rc != static_cast<int>(cudaSuccess)) return rc;
    return static_cast<int>(launch_tx(y_ndhwc, y, n, d_out * h_out * w_out, co));
}

int64_t conv2d_ws_impl(
    int dt, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, int is_nhwc, size_t* out_scratch) {
    if (out_scratch) *out_scratch = 0u;
    if (n <= 0 || ci <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0)
        return -1;
    const int ho = (hi + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1;
    const int wo = (wi + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
    if (ho <= 0 || wo <= 0 || !strassen_cudnn_loader::ensure_loaded()) return -1;
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = current_cuda_device();
    auto* ds = ensure_device_handle_locked(g, dev, true);
    if (!ds) return -1;
    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, 0), align_for_channels(ci, 2u, 0), align_for_channels(co, 2u, 0)};
    auto it = g.conv_plans.find(key);
    if (it == g.conv_plans.end()) it = g.conv_plans.insert(key, build_conv2d_plan_locked(*ds, key));
    if (!it->second.supported || !it->second.graph) return -1;
    if (is_nhwc == 0 && out_scratch) {
        *out_scratch = align_up_256(size_t(n) * ci * hi * wi * 2u) +
                       align_up_256(size_t(co) * ci * kh * kw * 2u) +
                       align_up_256(size_t(n) * co * ho * wo * 2u);
    }
    return it->second.workspace_bytes;
}

}  // namespace
}  // namespace strassen_cudnn

extern "C" {

STRASSEN_EXPORT uint64_t cudnn_scratch_generation(int device) {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lk(g.mu);
    auto it = g.devices.find(device >= 0 ? device : strassen_cudnn::current_cuda_device());
    return it == g.devices.end() ? 0 : it->second.scratch_generation;
}

STRASSEN_EXPORT int cudnn_set_external_workspace(
    int device, void* workspace, size_t workspace_bytes, void* conv_scratch, size_t conv_scratch_bytes) {
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& ds = g.devices[device >= 0 ? device : strassen_cudnn::current_cuda_device()];
    const bool ws_ch = (ds.workspace != nullptr && ds.workspace != workspace);
    const bool cs_ch = (ds.conv_scratch != nullptr && ds.conv_scratch != conv_scratch);
    ds.workspace = workspace;
    ds.workspace_cap = workspace ? workspace_bytes : 0u;
    if (ws_ch || !workspace) ds.workspace_last_stream = nullptr;
    ds.conv_scratch = conv_scratch;
    ds.conv_scratch_cap = conv_scratch ? conv_scratch_bytes : 0u;
    if (cs_ch || !conv_scratch) ds.conv_scratch_last_stream = nullptr;
    if (ws_ch || cs_ch) ds.scratch_generation += 1;
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int cudnn_release_scratch(int device) {
    return cudnn_set_external_workspace(device, nullptr, 0, nullptr, 0);
}

STRASSEN_EXPORT int cudnn_sdpa_available() {
    if (!strassen_cudnn_loader::ensure_loaded()) return 0;
    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lk(g.mu);
    return strassen_cudnn::ensure_device_handle_locked(g, strassen_cudnn::current_cuda_device(), true) ? 1 : 0;
}

STRASSEN_EXPORT int cudnn_conv2d_available() { return cudnn_sdpa_available(); }

STRASSEN_EXPORT int64_t cudnn_sdpa_workspace_bytes(
    int b, int h, int sq, int sk, int d, int64_t qs, int64_t ks, int64_t vs, int64_t os, int causal) {
    return strassen_cudnn::sdpa_ws_impl(strassen_cudnn::kDtBfloat16, b, h, sq, sk, d, qs, ks, vs, os, causal != 0);
}
STRASSEN_EXPORT int64_t cudnn_sdpa_f16_workspace_bytes(
    int b, int h, int sq, int sk, int d, int64_t qs, int64_t ks, int64_t vs, int64_t os, int causal) {
    return strassen_cudnn::sdpa_ws_impl(strassen_cudnn::kDtHalf, b, h, sq, sk, d, qs, ks, vs, os, causal != 0);
}
STRASSEN_EXPORT int cudnn_sdpa_prepare(
    int b, int h, int sq, int sk, int d, int64_t qs, int64_t ks, int64_t vs, int64_t os) {
    if (b <= 0 || h <= 0 || sq <= 0 || sk <= 0 || d <= 0) return static_cast<int>(cudaErrorInvalidValue);
    return cudnn_sdpa_workspace_bytes(b, h, sq, sk, d, qs, ks, vs, os, 0) >= 0
        ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorNotSupported);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_prepare(
    int b, int h, int sq, int sk, int d, int64_t qs, int64_t ks, int64_t vs, int64_t os) {
    if (b <= 0 || h <= 0 || sq <= 0 || sk <= 0 || d <= 0) return static_cast<int>(cudaErrorInvalidValue);
    return cudnn_sdpa_workspace_bytes(b, h, sq, sk, d, qs, ks, vs, os, 1) >= 0
        ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int cudnn_sdpa_bf16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtBfloat16, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, false, nullptr, 0, 0, 0, 0, false, nullptr, 0, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_f16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtHalf, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, false, nullptr, 0, 0, 0, 0, false, nullptr, 0, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_bf16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtBfloat16, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, true, nullptr, 0, 0, 0, 0, false, nullptr, 0, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_f16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtHalf, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, true, nullptr, 0, 0, 0, 0, false, nullptr, 0, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_bf16_ex(
    const void* q, const void* k, const void* v, void* out, int b, int hq, int hkv, int sq, int sk, int d,
    int64_t qbs, int64_t qs, int64_t kbs, int64_t ks, int64_t vbs, int64_t vs, int64_t obs, int64_t os,
    float scale, int causal, const void* bias, int bb, int bh, int bq, int bk, int bias_f32,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtBfloat16, q, k, v, out, b, hq, hkv, sq, sk, d,
        qbs, qs, kbs, ks, vbs, vs, obs, os, scale, causal != 0, bias, bb, bh, bq, bk, bias_f32 != 0, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_f16_ex(
    const void* q, const void* k, const void* v, void* out, int b, int hq, int hkv, int sq, int sk, int d,
    int64_t qbs, int64_t qs, int64_t kbs, int64_t ks, int64_t vbs, int64_t vs, int64_t obs, int64_t os,
    float scale, int causal, const void* bias, int bb, int bh, int bq, int bk, int bias_f32,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtHalf, q, k, v, out, b, hq, hkv, sq, sk, d,
        qbs, qs, kbs, ks, vbs, vs, obs, os, scale, causal != 0, bias, bb, bh, bq, bk, bias_f32 != 0, ws, ws_bytes, stream);
}

STRASSEN_EXPORT int64_t cudnn_conv2d_workspace_bytes(
    int n, int ci, int hi, int wi, int co, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw,
    int is_nhwc, size_t* out_scratch) {
    return strassen_cudnn::conv2d_ws_impl(strassen_cudnn::kDtBfloat16, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, is_nhwc, out_scratch);
}
STRASSEN_EXPORT int64_t cudnn_conv2d_f16_workspace_bytes(
    int n, int ci, int hi, int wi, int co, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw,
    int is_nhwc, size_t* out_scratch) {
    return strassen_cudnn::conv2d_ws_impl(strassen_cudnn::kDtHalf, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, is_nhwc, out_scratch);
}
STRASSEN_EXPORT int cudnn_conv2d_nhwc_prepare(
    int n, int ci, int hi, int wi, int co, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw) {
    if (n <= 0 || ci <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    return cudnn_conv2d_workspace_bytes(n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, 1, nullptr) >= 0
        ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorNotSupported);
}
STRASSEN_EXPORT int cudnn_conv2d_prepare(
    int n, int ci, int hi, int wi, int co, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw) {
    return cudnn_conv2d_nhwc_prepare(n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw);
}
STRASSEN_EXPORT int cudnn_conv2d_nhwc_bf16(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nhwc_impl(
        strassen_cudnn::kDtBfloat16, x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv2d_nhwc_f16(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nhwc_impl(
        strassen_cudnn::kDtHalf, x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv2d_bf16_ex(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* scratch, size_t scratch_bytes,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kDtBfloat16, x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
        scratch, scratch_bytes, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv2d_f16_ex(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* scratch, size_t scratch_bytes,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv2d_nchw_impl(
        strassen_cudnn::kDtHalf, x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
        scratch, scratch_bytes, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv2d_bf16(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return cudnn_conv2d_bf16_ex(x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, nullptr, 0, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv2d_f16(
    const void* x, const void* w, void* y, int n, int ci, int hi, int wi, int co, int kh, int kw,
    int sh, int sw, int ph, int pw, int dh, int dw, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return cudnn_conv2d_f16_ex(x, w, y, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, nullptr, 0, ws, ws_bytes, stream);
}

STRASSEN_EXPORT int64_t cudnn_conv3d_workspace_bytes(
    int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    int is_f32, int is_ndhwc, size_t* out_scratch) {
    if (out_scratch) *out_scratch = 0u;
    if (n <= 0 || ci <= 0 || di <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kt <= 0 || kh <= 0 || kw <= 0 ||
        st <= 0 || sh <= 0 || sw <= 0 || ptl < 0 || ptr < 0 || ph < 0 || pw < 0 || dlt <= 0 || dlh <= 0 || dlw <= 0)
        return -1;
    const int64_t d_out = (int64_t(di) + ptl + ptr - (int64_t(kt - 1) * dlt + 1)) / st + 1;
    const int64_t h_out = (int64_t(hi) + 2LL * ph - (int64_t(kh - 1) * dlh + 1)) / sh + 1;
    const int64_t w_out = (int64_t(wi) + 2LL * pw - (int64_t(kw - 1) * dlw + 1)) / sw + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0 || !strassen_cudnn_loader::ensure_loaded()) return -1;

    auto& g = strassen_cudnn::state();
    std::lock_guard<std::mutex> lk(g.mu);
    const int dev = strassen_cudnn::current_cuda_device();
    auto* ds = strassen_cudnn::ensure_device_handle_locked(g, dev, true);
    if (!ds) return -1;
    const int dt = (is_f32 == 1) ? strassen_cudnn::kDtFloat
                                 : ((is_f32 == 2) ? strassen_cudnn::kDtHalf : strassen_cudnn::kDtBfloat16);
    const size_t eb = (is_f32 == 1) ? 4u : 2u;
    const strassen_cudnn::Conv3dPlanKey key{
        dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
        strassen_cudnn::align_for_channels(ci, eb, 0),
        strassen_cudnn::align_for_channels(ci, eb, 0),
        strassen_cudnn::align_for_channels(co, eb, 0)};
    auto it = g.conv3d_plans.find(key);
    if (it == g.conv3d_plans.end()) it = g.conv3d_plans.insert(key, strassen_cudnn::build_conv3d_plan_locked(*ds, key));
    if (!it->second.supported || !it->second.graph) return -1;
    if (is_ndhwc == 0 && out_scratch) {
        *out_scratch = strassen_cudnn::align_up_256(size_t(n) * ci * di * hi * wi * eb) +
                       strassen_cudnn::align_up_256(size_t(co) * ci * kt * kh * kw * eb) +
                       strassen_cudnn::align_up_256(size_t(n) * co * size_t(d_out) * size_t(h_out) * size_t(w_out) * eb);
    }
    return it->second.workspace_bytes;
}

STRASSEN_EXPORT int cudnn_conv3d_ndhwc_bf16(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x, w, y, strassen_cudnn::kDtBfloat16, 2u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv3d_ndhwc_f16(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x, w, y, strassen_cudnn::kDtHalf, 2u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv3d_ndhwc_f32(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ndhwc_impl(
        x, w, y, strassen_cudnn::kDtFloat, 4u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv3d_bf16_ex(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* scratch, size_t scratch_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kDtBfloat16, 2u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, scratch, scratch_bytes, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv3d_f16_ex(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* scratch, size_t scratch_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kDtHalf, 2u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, scratch, scratch_bytes, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_conv3d_f32_ex(
    const void* x, const void* w, void* y, int n, int ci, int di, int hi, int wi, int co, int kt, int kh, int kw,
    int st, int sh, int sw, int ptl, int ptr, int ph, int pw, int dlt, int dlh, int dlw,
    void* scratch, size_t scratch_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_conv3d_ncdhw_impl(
        x, w, y, strassen_cudnn::kDtFloat, 4u, n, ci, di, hi, wi, co, kt, kh, kw,
        st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, scratch, scratch_bytes, ws, ws_bytes, stream);
}

}  // extern "C"
