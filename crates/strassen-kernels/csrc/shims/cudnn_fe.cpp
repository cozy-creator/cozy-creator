// SPDX-License-Identifier: Apache-2.0
// Official NVIDIA `cudnn-frontend` v1.35.1 backend for Strassen Flash SDPA (BF16/F16, GQA,
// causal, optional bias) and Graph Tensor Core Conv2d (NHWC) / Conv3d (NDHWC, asymmetric
// temporal causal padding).
//
// Zero link-time `libcudnn` dependency (symbols resolved lazily via `cudnn_dlopen_trampoline.cpp`),
// zero `cudaMalloc`, zero hidden per-device fallback workspace (strictly caller-owned workspace
// & scratch), disallowed numeric notes deselected + post-build verified, total workspace cap
// (`engine workspace + fe_workspace_size`), bounded LRU plan cache (compiling once at prepare/warm
// time rather than on the inference critical path), and 100% CUDA Graph capture safety.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "export.h"
#include "kernel_table.hpp"

#ifndef NV_CUDNN_DISABLE_EXCEPTION
#define NV_CUDNN_DISABLE_EXCEPTION
#endif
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
constexpr size_t kMaxDiskPlanBlobBytes = 64u * 1024u * 1024u, kMaxIdleHandlesPerDevice = 8u;
constexpr int64_t kMaxTotalWorkspaceBytes = 256LL * 1024LL * 1024LL;

// Subclass `fe::graph::Graph` strictly to read the protected frontend-subtree workspace size
// (`INode::get_fe_workspace_size_subtree`) and the selected candidate's numerical notes populated
// from `CUDNN_ATTR_ENGINE_NUMERICAL_NOTE` (`ICudnn::plans`), without patching upstream headers.
class StrassenFeGraph : public fe::graph::Graph {
public:
    int64_t fe_workspace_bytes() const { return get_fe_workspace_size_subtree(); }
    int64_t selected_backend_workspace_bytes() const { return selected_plan_is_valid() ? plans.execution_plans[static_cast<size_t>(plans.candidate)]->getWorkspaceSize() : -1; }

    bool selected_plan_is_valid() const {
        return plans.candidate >= 0 &&
               static_cast<size_t>(plans.candidate) < plans.execution_plans.size() &&
               plans.execution_plans[static_cast<size_t>(plans.candidate)] != nullptr;
    }

    bool selected_numeric_notes(std::vector<fe::NumericalNote_t>& out) const {
        if (plans.candidate < 0 ||
            static_cast<size_t>(plans.candidate) >= plans.numeric_notes.size()) {
            return false;
        }
        out = plans.numeric_notes[static_cast<size_t>(plans.candidate)];
        return true;
    }
};

inline const std::vector<fe::NumericalNote_t>& denied_numeric_notes() {
    static const std::vector<fe::NumericalNote_t> kNotes = {
        fe::NumericalNote_t::DOWN_CONVERT_INPUTS,
        fe::NumericalNote_t::REDUCED_PRECISION_REDUCTION,
        fe::NumericalNote_t::NONDETERMINISTIC,
        fe::NumericalNote_t::FFT,
        fe::NumericalNote_t::WINOGRAD,
        fe::NumericalNote_t::WINOGRAD_TILE_4x4,
        fe::NumericalNote_t::WINOGRAD_TILE_6x6,
        fe::NumericalNote_t::WINOGRAD_TILE_13x13,
    };
    return kNotes;
}

inline bool is_denied_numeric_note(fe::NumericalNote_t note) {
    const auto& denied = denied_numeric_notes();
    return std::find(denied.begin(), denied.end(), note) != denied.end();
}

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
inline uint64_t fnv1a_hash_seeded(const void* data, size_t len, uint64_t h) {
    const auto* p = static_cast<const uint8_t*>(data); for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 0x100000001b3ULL; } return h;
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

enum class PlanStatus;

template <typename Key>
struct PlanCache {
    struct Entry {
        std::shared_ptr<StrassenFeGraph> graph;
        int64_t workspace_bytes = 0;
        int64_t fe_workspace_bytes = 0;
        size_t host_bytes = 0;
        bool supported = false;
        typename std::list<Key>::iterator lru_it;
    };
    struct InFlightBuild { std::mutex mu; std::condition_variable cv; bool done = false; PlanStatus status{}; Entry entry; };
    using Map = std::unordered_map<Key, Entry, PodHash<Key>>;
    Map map;
    std::unordered_map<Key, std::shared_ptr<InFlightBuild>, PodHash<Key>> in_flight;
    std::list<Key> lru;
    size_t bytes = 0;

    static size_t estimate_bytes(const std::shared_ptr<StrassenFeGraph>& g, int64_t ws) {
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
    // Separate exec/build handle pools so slow compiles never block concurrent execution/capture (P1.6).
    std::vector<cudnnHandle_t> exec_handles, build_handles;
    std::condition_variable exec_cv;
    int active_exec_handles = 0, cc_major = 0, cc_minor = 0;
    bool cc_queried = false;
};

struct GlobalState {
    std::mutex mu;
    std::unordered_map<int, DeviceState> devices;
    std::filesystem::path cache_dir;
    PlanCache<SdpaPlanKey> sdpa_plans;
    PlanCache<ConvPlanKey> conv_plans;
    PlanCache<Conv3dPlanKey> conv3d_plans;
    std::atomic<uint64_t> stats_compile_us{0}, stats_compiles{0}, stats_cache_hits{0}, stats_disk_hits{0};
};

thread_local uint64_t tl_compile_us = 0, tl_compiles = 0, tl_cache_hits = 0, tl_disk_hits = 0;

GlobalState& state() {
    static auto* g = new GlobalState();
    return *g;
}

inline void record_cache_hit(GlobalState& g) { tl_cache_hits += 1; g.stats_cache_hits.fetch_add(1, std::memory_order_relaxed); }
inline void record_compile_event(GlobalState& g, uint64_t elapsed_us, bool from_disk) {
    const uint64_t us = std::max<uint64_t>(elapsed_us, 1u); tl_compile_us += us; g.stats_compile_us.fetch_add(us, std::memory_order_relaxed);
    if (from_disk) { tl_disk_hits += 1; g.stats_disk_hits.fetch_add(1, std::memory_order_relaxed); } else { tl_compiles += 1; g.stats_compiles.fetch_add(1, std::memory_order_relaxed); }
}

enum class PlanStatus {
    Ok,
    Unsupported,        // Deterministic shape/graph/arch rejection (safe to negative-cache)
    InvalidDescriptor,  // Invalid caller descriptor (never cached)
    Oom,                // Recoverable allocation failure (never cached)
    Transient,          // Recoverable runtime/context/backend failure (never cached)
};

inline int plan_status_to_cuda_error(PlanStatus s) {
    switch (s) {
        case PlanStatus::Ok: return static_cast<int>(cudaSuccess);
        case PlanStatus::Unsupported: return static_cast<int>(cudaErrorNotSupported);
        case PlanStatus::InvalidDescriptor: return static_cast<int>(cudaErrorInvalidValue);
        case PlanStatus::Oom: return static_cast<int>(cudaErrorMemoryAllocation);
        case PlanStatus::Transient: return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaErrorUnknown);
}

inline bool message_looks_like_oom(const std::string& msg) {
    return msg.find("ALLOC_FAILED") != std::string::npos ||
           msg.find("out of memory") != std::string::npos ||
           msg.find("OUT_OF_MEMORY") != std::string::npos ||
           msg.find("MemoryAllocation") != std::string::npos;
}

inline bool message_indicates_missing_nvrtc_or_sublibrary(const std::string& msg) {
    return msg.find("libnvrtc") != std::string::npos ||
           msg.find("nvrtc") != std::string::npos ||
           msg.find("NVRTC") != std::string::npos ||
           msg.find("SUBLIBRARY_LOADING_FAILED") != std::string::npos ||
           msg.find("SUBLIBRARY_UNAVAILABLE") != std::string::npos ||
           msg.find("SUBLIBRARY_VERSION_MISMATCH") != std::string::npos ||
           msg.find("RUNTIME_PREREQUISITE_MISSING") != std::string::npos ||
           msg.find("Unable to load any of") != std::string::npos;
}

inline PlanStatus classify_fe_error(fe::error_object err) {
    if (err.is_good()) return PlanStatus::Ok;
    const std::string& msg = err.get_message();
    if (message_looks_like_oom(msg)) return PlanStatus::Oom;
    switch (err.get_code()) {
        case fe::error_code_t::OK:
            return PlanStatus::Ok;
        case fe::error_code_t::GRAPH_NOT_SUPPORTED:
        case fe::error_code_t::UNSUPPORTED_GRAPH_FORMAT:
        case fe::error_code_t::SHAPE_DEDUCTION_FAILED:
        case fe::error_code_t::ATTRIBUTE_NOT_SET:
        case fe::error_code_t::NVRTC_COMPILATION_FAILED:
            return PlanStatus::Unsupported;
        case fe::error_code_t::INVALID_VALUE:
        case fe::error_code_t::INVALID_TENSOR_NAME:
        case fe::error_code_t::INVALID_VARIANT_PACK:
            return PlanStatus::InvalidDescriptor;
        case fe::error_code_t::HEURISTIC_QUERY_FAILED:
        case fe::error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED:
        case fe::error_code_t::CUDNN_BACKEND_API_FAILED:
            // Driver-only hosts lacking NVRTC or optional cuDNN sublibraries fail
            // deterministically during heuristic/plan creation; return `Unsupported` (801) so the
            // negative result is cached and Strassen native kernels take over without retrying.
            if (message_indicates_missing_nvrtc_or_sublibrary(msg) ||
                (err.get_code() == fe::error_code_t::HEURISTIC_QUERY_FAILED &&
                 msg.find("NOT_SUPPORTED") != std::string::npos)) {
                return PlanStatus::Unsupported;
            }
            return PlanStatus::Transient;
        default:
            // `CUDA_API_FAILED`, `HANDLE_ERROR`, `GRAPH_EXECUTION_FAILED`, etc.
            // may be caused by transient OOM or context state — NEVER poison the cache.
            return PlanStatus::Transient;
    }
}

// RAII per-device `cudnnHandle_t` lease; never calls `cudnnCreate`/`cudnnDestroy` under `g.mu`.
class ScopedCudnnHandle {
public:
    ScopedCudnnHandle(GlobalState& g, int dev, bool for_build, bool allow_create, cudaError_t* out_err = nullptr) : g_(g), dev_(dev), for_build_(for_build) {
        if (out_err) *out_err = cudaSuccess;
        { std::unique_lock<std::mutex> lk(g_.mu); auto& ds = g_.devices[dev_]; auto& pool = for_build_ ? ds.build_handles : ds.exec_handles;
          if (pool.empty() && !allow_create && !for_build_) ds.exec_cv.wait(lk, [&]() { return !ds.exec_handles.empty() || !ds.build_handles.empty() || ds.active_exec_handles == 0; });
          auto& src = (!pool.empty() || for_build_ || allow_create) ? pool : ds.build_handles;
          if (!src.empty()) { handle_ = src.back(); src.pop_back(); if (!for_build_) ds.active_exec_handles += 1; return; }
          if (!allow_create) { if (out_err) *out_err = cudaErrorNotSupported; return; } }
        cudnnHandle_t created = nullptr; const cudnnStatus_t st = cudnnCreate(&created);
        if (st != CUDNN_STATUS_SUCCESS || !created) {
            if (out_err) *out_err = (st == CUDNN_STATUS_ALLOC_FAILED) ? cudaErrorMemoryAllocation : (st == CUDNN_STATUS_NOT_INITIALIZED ? cudaErrorNotSupported : cudaErrorUnknown);
            return;
        }
        handle_ = created;
        if (!for_build_) { std::lock_guard<std::mutex> lk(g_.mu); g_.devices[dev_].active_exec_handles += 1; }
    }
    ~ScopedCudnnHandle() {
        if (!handle_) return;
        bool destroy = false;
        { std::lock_guard<std::mutex> lk(g_.mu); auto& ds = g_.devices[dev_]; auto& pool = for_build_ ? ds.build_handles : ds.exec_handles;
          if (pool.size() < kMaxIdleHandlesPerDevice) pool.push_back(handle_); else destroy = true;
          if (!for_build_ && ds.active_exec_handles > 0) ds.active_exec_handles -= 1; ds.exec_cv.notify_one(); }
        if (destroy) cudnnDestroy(handle_);
    }
    ScopedCudnnHandle(const ScopedCudnnHandle&) = delete; ScopedCudnnHandle& operator=(const ScopedCudnnHandle&) = delete;
    cudnnHandle_t get() const { return handle_; } explicit operator bool() const { return handle_ != nullptr; }
private:
    GlobalState& g_; int dev_; bool for_build_; cudnnHandle_t handle_ = nullptr;
};

template <typename Key>
std::string disk_plan_filename(GlobalState& g, const char* kind, Key k) {
    int maj = 0, min = 0; bool ok = false;
    { std::lock_guard<std::mutex> lk(g.mu); if (auto it = g.devices.find(k.device); it != g.devices.end() && it->second.cc_queried) { maj = it->second.cc_major; min = it->second.cc_minor; ok = true; } }
    if (!ok && cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, k.device) == cudaSuccess && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, k.device) == cudaSuccess) {
        std::lock_guard<std::mutex> lk(g.mu); auto& ds = g.devices[k.device]; ds.cc_major = maj; ds.cc_minor = min; ds.cc_queried = true;
    }
    k.device = 0; char buf[160];
    std::snprintf(buf, sizeof(buf), "cudnn_plan_" STRASSEN_CUDNN_GRAPHS "_fe%d_sm%d%d_cudnn%zu_%s_%016llx%016llx.ubjson", CUDNN_FRONTEND_VERSION, maj, min, strassen_cudnn_loader::loaded_version(), kind,
                  static_cast<unsigned long long>(fnv1a_hash_seeded(&k, sizeof(Key), 0xcbf29ce484222325ULL)),
                  static_cast<unsigned long long>(fnv1a_hash_seeded(&k, sizeof(Key), 0xaf63dc4c8601ec8cULL)));
    return buf;
}

inline PlanStatus classify_check_support_error(fe::error_object err) {
    const PlanStatus base = classify_fe_error(err);
    if (base == PlanStatus::Transient &&
        err.get_code() == fe::error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED) {
        // `check_support()` on cuDNN 9.2+ only inspects deselected note filters, shared memory,
        // and workspace caps (`plans.h:check_support_at_index`); non-OOM rejection means no
        // eligible engine satisfies the policy and total workspace cap.
        return PlanStatus::Unsupported;
    }
    return base;
}

inline PlanStatus classify_build_plans_error(fe::error_object err) {
    const PlanStatus base = classify_fe_error(err);
    if (base == PlanStatus::Transient &&
        err.get_code() == fe::error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED) {
        const std::string& msg = err.get_message();
        if (msg.find("NOT_SUPPORTED") != std::string::npos ||
            msg.find("Deselecting execution plan") != std::string::npos ||
            msg.find("workspace violation") != std::string::npos ||
            msg.find("Workspace size is too large") != std::string::npos ||
            msg.find("shared memory violation") != std::string::npos) {
            return PlanStatus::Unsupported;
        }
    }
    return base;
}

PlanStatus finalize_fe_graph(
    StrassenFeGraph& graph,
    cudnnHandle_t handle,
    const std::vector<fe::HeurMode_t>& modes,
    int64_t max_total_ws_bytes,
    int64_t& out_ws,
    int64_t& out_fe_ws) {
    if (auto err = graph.validate(); err.is_bad()) return classify_fe_error(err);
    if (auto err = graph.build_operation_graph(handle); err.is_bad()) return classify_fe_error(err);
    if (auto err = graph.create_execution_plans(modes); err.is_bad()) return classify_fe_error(err);

    // cudnn-frontend note filters mutate existing `engine_configs`, so they MUST run strictly
    // AFTER `create_execution_plans(...)` and BEFORE `check_support()`.
    // Runtime-compiled cuDNN engines (e.g., Hopper FA3 / Blackwell FMHA via NVIDIA's
    // `libcudnn_engines_runtime_compiled`) are permitted and cached in `PlanCache` so plan
    // build/compile happens once at prepare/warm time rather than on the inference critical path
    // (Owner decision 2026-12-20).
    graph.deselect_numeric_notes(denied_numeric_notes());

    // Cap TOTAL workspace (`engine workspace + fe_workspace_size`): `deselect_workspace_greater_than`
    // only checks backend engine workspace (`plans.h`), while `get_workspace_size()` adds
    // `fe_workspace_size` (`graph_interface.h`).
    const int64_t fe_ws = graph.fe_workspace_bytes();
    if (fe_ws < 0) return PlanStatus::Transient;
    if (max_total_ws_bytes >= 0) {
        if (fe_ws > max_total_ws_bytes) return PlanStatus::Unsupported;
        graph.deselect_workspace_greater_than(max_total_ws_bytes - fe_ws);
    }

    if (auto err = graph.check_support(); err.is_bad()) return classify_check_support_error(err);
    if (auto err = graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE); err.is_bad())
        return classify_build_plans_error(err);

    // Explicitly inspect the selected execution plan after `build_plans(...)` because
    // `deselect_*` returns `*this` without error propagation.
    if (!graph.selected_plan_is_valid()) {
        return PlanStatus::Unsupported;
    }
    std::vector<fe::NumericalNote_t> selected_num_notes;
    if (!graph.selected_numeric_notes(selected_num_notes)) {
        return PlanStatus::Unsupported;
    }
    for (fe::NumericalNote_t note : selected_num_notes) {
        if (is_denied_numeric_note(note)) {
            std::fprintf(
                stderr,
                "[strassen_cudnn_fe] refusing execution plan with forbidden numerical note (%d)\n",
                static_cast<int>(note));
            return PlanStatus::Unsupported;
        }
    }

    int64_t ws = 0;
    if (auto err = graph.get_workspace_size(ws); err.is_bad()) return classify_fe_error(err);
    if (ws < 0 || ws < fe_ws) return PlanStatus::Transient;
    if (max_total_ws_bytes >= 0 && ws > max_total_ws_bytes) {
        return PlanStatus::Unsupported;
    }
    out_ws = ws;
    out_fe_ws = fe_ws;
    return PlanStatus::Ok;
}

bool try_load_cached_plan(const std::filesystem::path& dir, const std::string& file, cudnnHandle_t handle, int64_t max_ws, std::shared_ptr<StrassenFeGraph>& out_g, int64_t& out_ws, int64_t& out_fe_ws) {
    std::error_code ec; const auto path = dir / file;
    const auto sz = dir.empty() ? 0u : std::filesystem::file_size(path, ec);
    if (dir.empty() || ec || sz == 0 || sz > kMaxDiskPlanBlobBytes) return false;
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> blob(static_cast<size_t>(sz));
    if (!in.is_open() || !in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(sz)) || static_cast<size_t>(in.gcount()) != static_cast<size_t>(sz)) return false;
    auto graph = std::make_shared<StrassenFeGraph>(); std::vector<fe::NumericalNote_t> notes; int64_t ws = 0;
    auto dst = graph->deserialize(handle, blob, false, false);  // `run_warmup=false`: zero GPU alloc
    const bool ok = dst.is_good() && graph->selected_plan_is_valid() && graph->selected_numeric_notes(notes) && std::none_of(notes.begin(), notes.end(), is_denied_numeric_note) && graph->get_workspace_size(ws).is_good() && ws >= 0 && (max_ws < 0 || ws <= max_ws);
    if (!ok) { if (dst.is_good() || dst.get_code() == fe::error_code_t::INVALID_VALUE) std::filesystem::remove(path, ec); return false; }
    const int64_t bws = graph->selected_backend_workspace_bytes();
    out_ws = ws; out_fe_ws = std::max<int64_t>(graph->fe_workspace_bytes(), (bws >= 0 && ws >= bws) ? (ws - bws) : 0); out_g = std::move(graph);
    return true;
}
void persist_plan_best_effort(const std::filesystem::path& dir, const std::string& file, const StrassenFeGraph& graph) {
    std::error_code ec; std::vector<uint8_t> blob;
    if (dir.empty() || !graph.serialize(blob, false).is_good() || blob.empty() || (std::filesystem::create_directories(dir, ec), ec)) return;
    static std::atomic<uint64_t> tmp_seq{0};
    const auto tmp = dir / (file + ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed)));
    { std::ofstream out(tmp, std::ios::binary | std::ios::trunc); if (!out.is_open()) return; out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size())); if (!out.flush().good()) { out.close(); std::filesystem::remove(tmp, ec); return; } }
    std::filesystem::rename(tmp, dir / file, ec); if (ec) { std::error_code rm_ec; std::filesystem::remove(tmp, rm_ec); }
}

template <typename EntryT>
struct PlanBuildResult {
    PlanStatus status = PlanStatus::Unsupported;
    EntryT entry;
};

// Single canonical SDPA descriptor -> `SdpaPlanKey` mapping shared by BOTH workspace planning
// (`cudnn_sdpa_prepare_desc` / `cudnn_sdpa_workspace_bytes`) and execution (`execute_sdpa_ex_impl`).
PlanStatus make_sdpa_plan_key(int dev, const StrassenCudnnSdpaDesc& desc, SdpaPlanKey& out_key) {
    if (desc.dtype != StrassenCudnnSdpaDesc::DTYPE_BF16 &&
        desc.dtype != StrassenCudnnSdpaDesc::DTYPE_F16) {
        return PlanStatus::InvalidDescriptor;
    }
    if (desc.batch <= 0 || desc.h_q <= 0 || desc.h_kv <= 0 || (desc.h_q % desc.h_kv) != 0 ||
        desc.seq_q <= 0 || desc.seq_k <= 0 || desc.head_dim <= 0) {
        return PlanStatus::InvalidDescriptor;
    }
    const bool causal = desc.causal != 0;
    if (causal && desc.seq_q > desc.seq_k) {
        return PlanStatus::Unsupported;
    }
    const bool has_bias = desc.has_bias != 0;
    if (has_bias) {
        if (desc.bias_b <= 0 || desc.bias_h <= 0 || desc.bias_q <= 0 || desc.bias_k != desc.seq_k) {
            return PlanStatus::Unsupported;
        }
    }
    const int64_t dq = int64_t(desc.h_q) * desc.head_dim;
    const int64_t dkv = int64_t(desc.h_kv) * desc.head_dim;
    const int64_t eq = desc.q_seq_stride > 0 ? desc.q_seq_stride : dq;
    const int64_t ek = desc.k_seq_stride > 0 ? desc.k_seq_stride : dkv;
    const int64_t ev = desc.v_seq_stride > 0 ? desc.v_seq_stride : dkv;
    const int64_t eo = desc.o_seq_stride > 0 ? desc.o_seq_stride : dq;
    const int64_t eqb = desc.q_batch_stride >= 0 ? desc.q_batch_stride : int64_t(desc.seq_q) * eq;
    const int64_t ekb = desc.k_batch_stride >= 0 ? desc.k_batch_stride : int64_t(desc.seq_k) * ek;
    const int64_t evb = desc.v_batch_stride >= 0 ? desc.v_batch_stride : int64_t(desc.seq_k) * ev;
    const int64_t eob = desc.o_batch_stride >= 0 ? desc.o_batch_stride : int64_t(desc.seq_q) * eo;
    if ((eq | ek | ev | eo | eqb | ekb | evb | eob) & 7) {
        return PlanStatus::Unsupported;
    }
    out_key = SdpaPlanKey{
        dev, desc.dtype, desc.batch, desc.h_q, desc.h_kv, desc.seq_q, desc.seq_k, desc.head_dim,
        eqb, eq, ekb, ek, evb, ev, eob, eo,
        causal ? 1 : 0, has_bias ? 1 : 0,
        has_bias ? desc.bias_b : 0, has_bias ? desc.bias_h : 0,
        has_bias ? desc.bias_q : 0, has_bias ? desc.bias_k : 0,
        (has_bias && desc.bias_is_f32 != 0) ? 1 : 0, 0};
    return PlanStatus::Ok;
}

PlanBuildResult<PlanCache<SdpaPlanKey>::Entry> build_sdpa_plan(
    cudnnHandle_t handle, const SdpaPlanKey& k) {
    PlanBuildResult<PlanCache<SdpaPlanKey>::Entry> out;
    if (k.h_q <= 0 || k.h_kv <= 0 || (k.h_q % k.h_kv) != 0 || (k.causal && k.seq_q > k.seq_k)) {
        out.status = PlanStatus::Unsupported;
        return out;
    }

    const auto io_dt = to_fe_dt(k.dt);
    auto try_build = [&](fe::AttentionImplementation_t impl) -> PlanBuildResult<PlanCache<SdpaPlanKey>::Entry> {
        PlanBuildResult<PlanCache<SdpaPlanKey>::Entry> res;
        auto graph = std::make_shared<StrassenFeGraph>();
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
            .set_name("sdpa").set_generate_stats(false).set_attn_scale(t_scale)
            .set_implementation(impl);

        if (k.has_bias) {
            if (k.bias_b <= 0 || k.bias_h <= 0 || k.bias_q <= 0 || k.bias_k != k.seq_k) {
                res.status = PlanStatus::Unsupported;
                return res;
            }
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
        int64_t fe_ws = 0;
        res.status = finalize_fe_graph(
            *graph, handle, {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK},
            kMaxTotalWorkspaceBytes, ws, fe_ws);
        if (res.status == PlanStatus::Ok) {
            res.entry.graph = std::move(graph);
            res.entry.workspace_bytes = ws;
            res.entry.fe_workspace_bytes = fe_ws;
            res.entry.supported = true;
        }
        return res;
    };

    // Row-bias SDPA (`Fibo-2`, `Krea-2`) passes broadcast bias `(1, 1, 1, S_kv)`. cuDNN 9.21+
    // `AUTO` selects `UNIFIED` without checking bias broadcast dims and fails with Unsupported;
    // force `COMPOSITE` whenever a bias tensor is present (`cr-413`), and fall back once to
    // `COMPOSITE` if `AUTO` returns deterministic `Unsupported` before caching a negative entry.
    if (k.has_bias) {
        return try_build(fe::AttentionImplementation_t::COMPOSITE);
    }
    out = try_build(fe::AttentionImplementation_t::AUTO);
    if (out.status == PlanStatus::Unsupported) {
        return try_build(fe::AttentionImplementation_t::COMPOSITE);
    }
    return out;
}

template <typename EntryT>
PlanBuildResult<EntryT> build_conv_nd_plan(
    cudnnHandle_t handle,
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
    PlanBuildResult<EntryT> out;
    auto graph = std::make_shared<StrassenFeGraph>();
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
    int64_t fe_ws = 0;
    out.status = finalize_fe_graph(
        *graph, handle, {fe::HeurMode_t::A, fe::HeurMode_t::B, fe::HeurMode_t::FALLBACK},
        kMaxTotalWorkspaceBytes, ws, fe_ws);
    if (out.status == PlanStatus::Ok) {
        out.entry.graph = std::move(graph);
        out.entry.workspace_bytes = ws;
        out.entry.fe_workspace_bytes = fe_ws;
        out.entry.supported = true;
    }
    return out;
}

PlanBuildResult<PlanCache<ConvPlanKey>::Entry> build_conv2d_plan(
    cudnnHandle_t handle, const ConvPlanKey& k) {
    const int64_t h_out = (static_cast<int64_t>(k.h_in) + 2LL * k.pad_h - (static_cast<int64_t>(k.kh - 1) * k.dilation_h + 1)) / k.stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(k.w_in) + 2LL * k.pad_w - (static_cast<int64_t>(k.kw - 1) * k.dilation_w + 1)) / k.stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return {PlanStatus::InvalidDescriptor, {}};
    return build_conv_nd_plan<PlanCache<ConvPlanKey>::Entry>(
        handle, k.dt,
        {k.n, k.c_in, k.h_in, k.w_in}, {int64_t(k.h_in) * k.w_in * k.c_in, 1, int64_t(k.w_in) * k.c_in, k.c_in},
        {k.c_out, k.c_in, k.kh, k.kw}, {int64_t(k.kh) * k.kw * k.c_in, 1, int64_t(k.kw) * k.c_in, k.c_in},
        {k.n, k.c_out, h_out, w_out}, {h_out * w_out * k.c_out, 1, w_out * k.c_out, k.c_out},
        {k.pad_h, k.pad_w}, {k.pad_h, k.pad_w}, {k.stride_h, k.stride_w}, {k.dilation_h, k.dilation_w},
        k.x_align, k.w_align, k.y_align);
}

PlanBuildResult<PlanCache<Conv3dPlanKey>::Entry> build_conv3d_plan(
    cudnnHandle_t handle, const Conv3dPlanKey& k) {
    const int64_t d_out = (static_cast<int64_t>(k.d_in) + k.pad_t_left + k.pad_t_right - (static_cast<int64_t>(k.kt - 1) * k.dilation_t + 1)) / k.stride_t + 1;
    const int64_t h_out = (static_cast<int64_t>(k.h_in) + 2LL * k.pad_h - (static_cast<int64_t>(k.kh - 1) * k.dilation_h + 1)) / k.stride_h + 1;
    const int64_t w_out = (static_cast<int64_t>(k.w_in) + 2LL * k.pad_w - (static_cast<int64_t>(k.kw - 1) * k.dilation_w + 1)) / k.stride_w + 1;
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) return {PlanStatus::InvalidDescriptor, {}};
    return build_conv_nd_plan<PlanCache<Conv3dPlanKey>::Entry>(
        handle, k.dt,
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

// Fetch or build a cached plan WITHOUT holding `g.mu` across compile or disk I/O (P1.6).
template <typename Key, typename BuildFn>
PlanStatus get_or_build_plan(GlobalState& g, PlanCache<Key>& cache, const Key& key, const char* disk_kind, bool capturing, BuildFn&& build_fn, typename PlanCache<Key>::Entry* out_entry) {
    using InFlight = typename PlanCache<Key>::InFlightBuild;
    std::shared_ptr<InFlight> slot; bool is_builder = false; std::filesystem::path cache_dir;
    { std::lock_guard<std::mutex> lk(g.mu);
      if (auto it = cache.find(key); it != cache.end()) { record_cache_hit(g); if (it->second.supported && it->second.graph) { *out_entry = it->second; return PlanStatus::Ok; } return PlanStatus::Unsupported; }
      if (capturing) return PlanStatus::Unsupported;
      if (auto inf = cache.in_flight.find(key); inf != cache.in_flight.end()) slot = inf->second;
      else { slot = std::make_shared<InFlight>(); slot->status = PlanStatus::Transient; cache.in_flight.emplace(key, slot); is_builder = true; cache_dir = g.cache_dir; } }
    if (!is_builder) { std::unique_lock<std::mutex> slk(slot->mu); slot->cv.wait(slk, [&]() { return slot->done; }); if (slot->status == PlanStatus::Ok) *out_entry = slot->entry; return slot->status; }
    struct Guard {
        GlobalState& g; PlanCache<Key>& c; const Key& k; std::shared_ptr<InFlight> s; bool ok = false;
        ~Guard() { if (ok) return; { std::lock_guard<std::mutex> lk(g.mu); c.in_flight.erase(k); } { std::lock_guard<std::mutex> slk(s->mu); s->status = PlanStatus::Transient; s->done = true; } s->cv.notify_all(); }
    } guard{g, cache, key, slot, false};
    PlanBuildResult<typename PlanCache<Key>::Entry> built; bool from_disk = false; const auto t0 = std::chrono::steady_clock::now();
    cudaError_t h_err = cudaSuccess; ScopedCudnnHandle build_h(g, key.device, true, true, &h_err);
    if (!build_h) {
        built.status = (h_err == cudaErrorMemoryAllocation) ? PlanStatus::Oom : (h_err == cudaErrorNotSupported ? PlanStatus::Unsupported : PlanStatus::Transient);
    } else {
        std::string cache_file = cache_dir.empty() ? std::string() : disk_plan_filename(g, disk_kind, key);
        std::shared_ptr<StrassenFeGraph> loaded; int64_t ws = 0, fe_ws = 0;
        if (!cache_dir.empty() && try_load_cached_plan(cache_dir, cache_file, build_h.get(), kMaxTotalWorkspaceBytes, loaded, ws, fe_ws)) {
            built.status = PlanStatus::Ok; built.entry = {std::move(loaded), ws, fe_ws, 0u, true, {}}; from_disk = true;
        } else {
            built = build_fn(build_h.get());
            if (built.status == PlanStatus::Ok && built.entry.graph && !cache_dir.empty()) persist_plan_best_effort(cache_dir, cache_file, *built.entry.graph);
        }
    }
    const uint64_t elapsed_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    if (built.status != PlanStatus::InvalidDescriptor) record_compile_event(g, elapsed_us, from_disk);
    typename PlanCache<Key>::Entry published;
    { std::lock_guard<std::mutex> lk(g.mu);
      if (built.status == PlanStatus::Ok) published = cache.insert(key, std::move(built.entry))->second;
      else if (built.status == PlanStatus::Unsupported) { typename PlanCache<Key>::Entry neg; neg.supported = false; cache.insert(key, std::move(neg)); }
      cache.in_flight.erase(key); }
    { std::lock_guard<std::mutex> slk(slot->mu); slot->status = built.status; if (built.status == PlanStatus::Ok) slot->entry = published; slot->done = true; }
    guard.ok = true; slot->cv.notify_all();
    if (built.status == PlanStatus::Ok) *out_entry = std::move(published);
    return built.status;
}

int execute_graph_with_workspace(
    GlobalState& g, int dev, bool capturing,
    const StrassenFeGraph& graph,
    int64_t total_ws_bytes,
    int64_t fe_ws_bytes,
    std::unordered_map<int64_t, void*>& vpack,
    void* caller_ws,
    size_t caller_ws_bytes,
    cudaStream_t stream) {
    // Enforce total workspace (`engine workspace + fe_workspace_size`) strictly against the
    // caller-supplied slice; never fall back to any hidden per-device shared buffer.
    const int64_t required_ws = std::max<int64_t>(total_ws_bytes, fe_ws_bytes);
    const size_t ws_needed = required_ws > 0 ? static_cast<size_t>(required_ws) : 0u;
    if (ws_needed > 0 && (caller_ws == nullptr || caller_ws_bytes < ws_needed)) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    cudaError_t h_err = cudaSuccess;
    ScopedCudnnHandle exec_h(g, dev, /*for_build=*/false, /*allow_create=*/!capturing, &h_err);
    if (!exec_h) return static_cast<int>(h_err);
    void* ws_ptr = ws_needed > 0 ? caller_ws : nullptr;
    if (cudnnSetStream(exec_h.get(), stream) != CUDNN_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
    auto st = graph.execute(exec_h.get(), vpack, ws_ptr);
    if (st.is_bad()) {
        std::fprintf(stderr, "[strassen_cudnn_fe] execute failed: %s\n", st.get_message().c_str());
        const PlanStatus ps = classify_fe_error(st);
        return plan_status_to_cuda_error(ps == PlanStatus::Ok ? PlanStatus::Transient : ps);
    }
    return static_cast<int>(cudaSuccess);
}

int prepare_sdpa_desc_impl(const StrassenCudnnSdpaDesc& desc, size_t* out_ws_bytes) {
    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);
    auto& g = state();
    const int dev = current_cuda_device();
    SdpaPlanKey key{};
    const PlanStatus ks = make_sdpa_plan_key(dev, desc, key);
    if (ks != PlanStatus::Ok) return plan_status_to_cuda_error(ks);
    PlanCache<SdpaPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.sdpa_plans, key, "sdpa", false, [&](cudnnHandle_t h) { return build_sdpa_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);
    if (out_ws_bytes != nullptr) {
        *out_ws_bytes = entry.workspace_bytes > 0 ? static_cast<size_t>(entry.workspace_bytes) : 0u;
    }
    return static_cast<int>(cudaSuccess);
}

int64_t sdpa_ws_impl(
    int dt, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, bool causal) {
    StrassenCudnnSdpaDesc desc{};
    desc.dtype = dt;
    desc.batch = b;
    desc.h_q = h;
    desc.h_kv = h;
    desc.seq_q = sq;
    desc.seq_k = sk;
    desc.head_dim = d;
    desc.causal = causal ? 1 : 0;
    desc.q_batch_stride = -1;
    desc.q_seq_stride = qs;
    desc.k_batch_stride = -1;
    desc.k_seq_stride = ks;
    desc.v_batch_stride = -1;
    desc.v_seq_stride = vs;
    desc.o_batch_stride = -1;
    desc.o_seq_stride = os;
    size_t ws = 0;
    const int rc = prepare_sdpa_desc_impl(desc, &ws);
    return rc == static_cast<int>(cudaSuccess) ? static_cast<int64_t>(ws) : -1;
}

int execute_sdpa_ex_impl(
    int dt, const void* q, const void* k, const void* v, void* out,
    int b, int h_q, int h_kv, int sq, int sk, int d,
    int64_t qbs, int64_t qs, int64_t kbs, int64_t ks, int64_t vbs, int64_t vs, int64_t obs, int64_t os,
    float scale, bool causal, const void* bias, int bb, int bh, int bq, int bk, bool bias_f32,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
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

    StrassenCudnnSdpaDesc desc{};
    desc.dtype = dt;
    desc.batch = b;
    desc.h_q = h_q;
    desc.h_kv = h_kv;
    desc.seq_q = sq;
    desc.seq_k = sk;
    desc.head_dim = d;
    desc.causal = causal ? 1 : 0;
    desc.q_batch_stride = qbs;
    desc.q_seq_stride = qs;
    desc.k_batch_stride = kbs;
    desc.k_seq_stride = ks;
    desc.v_batch_stride = vbs;
    desc.v_seq_stride = vs;
    desc.o_batch_stride = obs;
    desc.o_seq_stride = os;
    desc.has_bias = has_bias ? 1 : 0;
    desc.bias_b = has_bias ? bb : 0;
    desc.bias_h = has_bias ? bh : 0;
    desc.bias_q = has_bias ? bq : 0;
    desc.bias_k = has_bias ? bk : 0;
    desc.bias_is_f32 = (has_bias && bias_f32) ? 1 : 0;

    if (!strassen_cudnn_loader::ensure_loaded()) return static_cast<int>(cudaErrorNotSupported);

    const bool capturing = stream_is_capturing(stream);
    auto& g = state();
    const int dev = current_cuda_device();
    SdpaPlanKey key{};
    const PlanStatus key_st = make_sdpa_plan_key(dev, desc, key);
    if (key_st != PlanStatus::Ok) return plan_status_to_cuda_error(key_st);
    PlanCache<SdpaPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.sdpa_plans, key, "sdpa", capturing, [&](cudnnHandle_t h) { return build_sdpa_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);

    float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(d)));
    std::unordered_map<int64_t, void*> vpack = {
        {kUidQ, const_cast<void*>(q)}, {kUidK, const_cast<void*>(k)}, {kUidV, const_cast<void*>(v)},
        {kUidScale, &eff_scale}, {kUidO, out},
    };
    if (has_bias) vpack[kUidBias] = const_cast<void*>(bias);
    return execute_graph_with_workspace(
        g, dev, capturing, *entry.graph, entry.workspace_bytes, entry.fe_workspace_bytes, vpack, ws, ws_bytes, stream);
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
    const int dev = current_cuda_device();
    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, reinterpret_cast<uintptr_t>(x)),
                          align_for_channels(ci, 2u, reinterpret_cast<uintptr_t>(w)),
                          align_for_channels(co, 2u, reinterpret_cast<uintptr_t>(y))};
    PlanCache<ConvPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.conv_plans, key, "conv2d", capturing, [&](cudnnHandle_t h) { return build_conv2d_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, const_cast<void*>(x)}, {kUidConvW, const_cast<void*>(w)}, {kUidConvY, y}};
    return execute_graph_with_workspace(
        g, dev, capturing, *entry.graph, entry.workspace_bytes, entry.fe_workspace_bytes, vpack, ws, ws_bytes, stream);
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
    const int dev = current_cuda_device();
    const size_t xb = align_up_256(size_t(n) * ci * hi * wi * 2u);
    const size_t wb = align_up_256(size_t(co) * ci * kh * kw * 2u);
    const size_t yb = align_up_256(size_t(n) * co * ho * wo * 2u);
    const size_t need = xb + wb + yb;
    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, 0), align_for_channels(ci, 2u, 0), align_for_channels(co, 2u, 0)};
    PlanCache<ConvPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.conv_plans, key, "conv2d", capturing, [&](cudnnHandle_t h) { return build_conv2d_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);

    const int64_t total_ws = std::max<int64_t>(entry.workspace_bytes, entry.fe_workspace_bytes);
    const size_t ws_need = total_ws > 0 ? static_cast<size_t>(total_ws) : 0u;
    void* base_ptr = nullptr;
    void* cws = ws;
    size_t cws_bytes = ws_bytes;
    if (scratch != nullptr && scratch_bytes >= need) {
        base_ptr = scratch;
    } else if (ws != nullptr && ws_bytes >= need && (ws_bytes - need) >= ws_need) {
        base_ptr = ws;
        cws = static_cast<uint8_t*>(ws) + need;
        cws_bytes = ws_bytes - need;
    } else {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    if (ws_need > 0 && (cws == nullptr || cws_bytes < ws_need)) {
        return static_cast<int>(cudaErrorMemoryAllocation);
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
    const int rc = execute_graph_with_workspace(
        g, dev, capturing, *entry.graph, entry.workspace_bytes, entry.fe_workspace_bytes, vpack, cws, cws_bytes, stream);
    if (rc != static_cast<int>(cudaSuccess)) return rc;
    if (auto err = launch_batched_transpose_bf16(y_nhwc, y, n, int64_t(ho) * wo, co, stream); err != cudaSuccess)
        return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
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
    const int dev = current_cuda_device();
    const Conv3dPlanKey key{dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
                            align_for_channels(ci, eb, reinterpret_cast<uintptr_t>(x)),
                            align_for_channels(ci, eb, reinterpret_cast<uintptr_t>(w)),
                            align_for_channels(co, eb, reinterpret_cast<uintptr_t>(y))};
    PlanCache<Conv3dPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.conv3d_plans, key, "conv3d", capturing, [&](cudnnHandle_t h) { return build_conv3d_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);
    std::unordered_map<int64_t, void*> vpack = {
        {kUidConvX, const_cast<void*>(x)}, {kUidConvW, const_cast<void*>(w)}, {kUidConvY, y}};
    return execute_graph_with_workspace(
        g, dev, capturing, *entry.graph, entry.workspace_bytes, entry.fe_workspace_bytes, vpack, ws, ws_bytes, stream);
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
    const int dev = current_cuda_device();
    const size_t xb = align_up_256(size_t(n) * ci * di * hi * wi * eb);
    const size_t wb = align_up_256(size_t(co) * ci * kt * kh * kw * eb);
    const size_t yb = align_up_256(size_t(n) * co * size_t(d_out) * size_t(h_out) * size_t(w_out) * eb);
    const size_t need = xb + wb + yb;
    const Conv3dPlanKey key{dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
                            align_for_channels(ci, eb, 0), align_for_channels(ci, eb, 0), align_for_channels(co, eb, 0)};
    PlanCache<Conv3dPlanKey>::Entry entry;
    const PlanStatus ps = get_or_build_plan(
        g, g.conv3d_plans, key, "conv3d", capturing, [&](cudnnHandle_t h) { return build_conv3d_plan(h, key); }, &entry);
    if (ps != PlanStatus::Ok) return plan_status_to_cuda_error(ps);

    const int64_t total_ws = std::max<int64_t>(entry.workspace_bytes, entry.fe_workspace_bytes);
    const size_t ws_need = total_ws > 0 ? static_cast<size_t>(total_ws) : 0u;
    void* base_ptr = nullptr;
    void* cws = ws;
    size_t cws_bytes = ws_bytes;
    if (scratch != nullptr && scratch_bytes >= need) {
        base_ptr = scratch;
    } else if (ws != nullptr && ws_bytes >= need && (ws_bytes - need) >= ws_need) {
        base_ptr = ws;
        cws = static_cast<uint8_t*>(ws) + need;
        cws_bytes = ws_bytes - need;
    } else {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    if (ws_need > 0 && (cws == nullptr || cws_bytes < ws_need)) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }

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
    const int rc = execute_graph_with_workspace(
        g, dev, capturing, *entry.graph, entry.workspace_bytes, entry.fe_workspace_bytes, vpack, cws, cws_bytes, stream);
    if (rc != static_cast<int>(cudaSuccess)) return rc;
    if (auto err = launch_tx(y_ndhwc, y, n, d_out * h_out * w_out, co); err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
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
    const int dev = current_cuda_device();
    const ConvPlanKey key{dev, dt, n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw,
                          align_for_channels(ci, 2u, 0), align_for_channels(ci, 2u, 0), align_for_channels(co, 2u, 0)};
    PlanCache<ConvPlanKey>::Entry entry;
    if (get_or_build_plan(
            g, g.conv_plans, key, "conv2d", false, [&](cudnnHandle_t h) { return build_conv2d_plan(h, key); }, &entry) != PlanStatus::Ok) {
        return -1;
    }
    if (is_nhwc == 0 && out_scratch) {
        *out_scratch = align_up_256(size_t(n) * ci * hi * wi * 2u) +
                       align_up_256(size_t(co) * ci * kh * kw * 2u) +
                       align_up_256(size_t(n) * co * ho * wo * 2u);
    }
    return entry.workspace_bytes;
}

}  // namespace
}  // namespace strassen_cudnn

extern "C" {

STRASSEN_EXPORT int cudnn_compile_stats(int tl, int64_t* us, int64_t* c, int64_t* h, int64_t* d) {
    auto& g = strassen_cudnn::state();
    if (us) *us = static_cast<int64_t>(tl ? strassen_cudnn::tl_compile_us : g.stats_compile_us.load(std::memory_order_relaxed));
    if (c) *c = static_cast<int64_t>(tl ? strassen_cudnn::tl_compiles : g.stats_compiles.load(std::memory_order_relaxed));
    if (h) *h = static_cast<int64_t>(tl ? strassen_cudnn::tl_cache_hits : g.stats_cache_hits.load(std::memory_order_relaxed));
    if (d) *d = static_cast<int64_t>(tl ? strassen_cudnn::tl_disk_hits : g.stats_disk_hits.load(std::memory_order_relaxed));
    return static_cast<int>(cudaSuccess);
}
STRASSEN_EXPORT int cudnn_set_cache_dir(const uint8_t* p, size_t n) {
    if (n > 0 && !p) return static_cast<int>(cudaErrorInvalidValue);
    auto& g = strassen_cudnn::state(); std::lock_guard<std::mutex> lk(g.mu);
    g.cache_dir = n ? std::filesystem::path(std::string(reinterpret_cast<const char*>(p), n)) : std::filesystem::path();
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int cudnn_sdpa_available() {
    if (!strassen_cudnn_loader::ensure_loaded()) return 0;
    auto& g = strassen_cudnn::state();
    return strassen_cudnn::ScopedCudnnHandle(g, strassen_cudnn::current_cuda_device(), false, true) ? 1 : 0;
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
    StrassenCudnnSdpaDesc desc{};
    desc.dtype = StrassenCudnnSdpaDesc::DTYPE_BF16;
    desc.batch = b; desc.h_q = h; desc.h_kv = h; desc.seq_q = sq; desc.seq_k = sk; desc.head_dim = d;
    desc.causal = 0; desc.q_seq_stride = qs; desc.k_seq_stride = ks; desc.v_seq_stride = vs; desc.o_seq_stride = os;
    return strassen_cudnn::prepare_sdpa_desc_impl(desc, nullptr);
}
STRASSEN_EXPORT int cudnn_sdpa_prepare_desc(
    const StrassenCudnnSdpaDesc* desc, size_t* out_workspace_bytes) {
    if (desc == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return strassen_cudnn::prepare_sdpa_desc_impl(*desc, out_workspace_bytes);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_prepare(
    int b, int h, int sq, int sk, int d, int64_t qs, int64_t ks, int64_t vs, int64_t os) {
    if (b <= 0 || h <= 0 || sq <= 0 || sk <= 0 || d <= 0) return static_cast<int>(cudaErrorInvalidValue);
    StrassenCudnnSdpaDesc desc{};
    desc.dtype = StrassenCudnnSdpaDesc::DTYPE_BF16;
    desc.batch = b; desc.h_q = h; desc.h_kv = h; desc.seq_q = sq; desc.seq_k = sk; desc.head_dim = d;
    desc.causal = 1; desc.q_seq_stride = qs; desc.k_seq_stride = ks; desc.v_seq_stride = vs; desc.o_seq_stride = os;
    return strassen_cudnn::prepare_sdpa_desc_impl(desc, nullptr);
}

STRASSEN_EXPORT int cudnn_sdpa_bf16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtBfloat16, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, false, nullptr, 0, 0, 0, 0, false, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_f16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtHalf, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, false, nullptr, 0, 0, 0, 0, false, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_bf16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtBfloat16, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, true, nullptr, 0, 0, 0, 0, false, ws, ws_bytes, stream);
}
STRASSEN_EXPORT int cudnn_sdpa_causal_f16(
    const void* q, const void* k, const void* v, void* out, int b, int h, int sq, int sk, int d,
    int64_t qs, int64_t ks, int64_t vs, int64_t os, float scale,
    void* ws, size_t ws_bytes, cudaStream_t stream) {
    return strassen_cudnn::execute_sdpa_ex_impl(
        strassen_cudnn::kDtHalf, q, k, v, out, b, h, h, sq, sk, d,
        -1, qs, -1, ks, -1, vs, -1, os, scale, true, nullptr, 0, 0, 0, 0, false, ws, ws_bytes, stream);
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
    const int dev = strassen_cudnn::current_cuda_device();
    const int dt = (is_f32 == 1) ? strassen_cudnn::kDtFloat
                                 : ((is_f32 == 2) ? strassen_cudnn::kDtHalf : strassen_cudnn::kDtBfloat16);
    const size_t eb = (is_f32 == 1) ? 4u : 2u;
    const strassen_cudnn::Conv3dPlanKey key{
        dev, dt, n, ci, di, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw,
        strassen_cudnn::align_for_channels(ci, eb, 0),
        strassen_cudnn::align_for_channels(ci, eb, 0),
        strassen_cudnn::align_for_channels(co, eb, 0)};
    strassen_cudnn::PlanCache<strassen_cudnn::Conv3dPlanKey>::Entry entry;
    if (strassen_cudnn::get_or_build_plan(
            g, g.conv3d_plans, key, "conv3d", false,
            [&](cudnnHandle_t h) { return strassen_cudnn::build_conv3d_plan(h, key); }, &entry) !=
        strassen_cudnn::PlanStatus::Ok) {
        return -1;
    }
    if (is_ndhwc == 0 && out_scratch) {
        *out_scratch = strassen_cudnn::align_up_256(size_t(n) * ci * di * hi * wi * eb) +
                       strassen_cudnn::align_up_256(size_t(co) * ci * kt * kh * kw * eb) +
                       strassen_cudnn::align_up_256(size_t(n) * co * size_t(d_out) * size_t(h_out) * size_t(w_out) * eb);
    }
    return entry.workspace_bytes;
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
