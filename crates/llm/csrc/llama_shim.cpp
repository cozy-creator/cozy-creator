// C-ABI bridge and compile-time struct layout verification for `cozy-llm` (`crates/llm/src/ffi.rs`)
// against upstream `llama.cpp` (`b13235`).
//
// Compiled by `crates/llm/build.rs` when `--features llama` is enabled and `LLAMA_SRC_DIR` points
// to a `llama.cpp` checkout (providing `include/llama.h`, `src/llama-ext.h`, and `ggml/include/`).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#if __has_include("ggml-backend-impl.h")
#include "ggml-backend-impl.h"
#define COZY_HAS_GGML_BACKEND_IMPL_HEADER 1
#else
#define COZY_HAS_GGML_BACKEND_IMPL_HEADER 0
// Exact llama.cpp b13235 `ggml/src/ggml-backend-impl.h` ABI fallback for packaged install trees
// (e.g. Windows `$InstallDir`) that ship only public headers. Verified via `static_assert` on
// Linux/macOS builds where `ggml/src/ggml-backend-impl.h` is present.
extern "C" {

struct ggml_backend_buffer_type_i {
    const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
    ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
    ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
    size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
    size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
};

struct ggml_backend_buffer_type {
    struct ggml_backend_buffer_type_i iface;
    ggml_backend_dev_t                device;
    void *                            context;
};

struct ggml_backend_buffer_i {
    void             (*free_buffer)  (ggml_backend_buffer_t buffer);
    void *           (*get_base)     (ggml_backend_buffer_t buffer);
    enum ggml_status (*init_tensor)  (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    void             (*memset_tensor)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);
    void             (*set_tensor)   (ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    void             (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    void             (*set_tensor_2d)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    void             (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    bool             (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
    void             (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
    void             (*reset)        (ggml_backend_buffer_t buffer);
    void             (*set_tensor_n) (ggml_backend_buffer_t buffer,       struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
    void             (*get_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
    bool             (*cpy_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);
};

struct ggml_backend_buffer {
    struct ggml_backend_buffer_i   iface;
    ggml_backend_buffer_type_t     buft;
    void *                         context;
    size_t                         size;
    enum ggml_backend_buffer_usage usage;
};

GGML_API ggml_backend_buffer_t ggml_backend_buffer_init(
           ggml_backend_buffer_type_t buft,
    struct ggml_backend_buffer_i      iface,
           void *                     context,
           size_t                     size);

GGML_API ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(
    ggml_backend_buffer_t * buffers,
    size_t                  n_buffers);

} // extern "C"
#endif

#if __has_include("llama-ext.h")
#include "llama-ext.h"
#else
#error "llama_shim.cpp requires llama.cpp src/llama-ext.h in the include path (-I$LLAMA_SRC_DIR/src)"
#endif

#ifdef COZY_HAS_MTMD
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

// --------------------------------------------------------------------------- Rust ffi.rs mirrors

struct cozy_ggml_init_params {
    size_t mem_size;
    void * mem_buffer;
    bool   no_alloc;
};

struct cozy_llama_sampler_seq_config {
    llama_seq_id           seq_id;
    struct llama_sampler * sampler;
};

struct cozy_llama_model_tensor_buft_override {
    const char *               pattern;
    ggml_backend_buffer_type_t buft;
};

struct cozy_llama_model_params {
    ggml_backend_dev_t *                           devices;
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;
    int32_t                                        n_gpu_layers;
    enum llama_split_mode                          split_mode;
    enum llama_load_mode                           load_mode;
    enum llama_lazy_mode                           lazy_mode;
    int32_t                                        main_gpu;
    const float *                                  tensor_split;
    llama_progress_callback                        progress_callback;
    void *                                         progress_callback_user_data;
    const struct llama_model_kv_override *         kv_overrides;
    bool                                           vocab_only;
    bool                                           check_tensors;
    bool                                           use_extra_bufts;
    bool                                           no_host;
    bool                                           no_alloc;
    bool                                           load_mtp;
};

struct cozy_llama_context_params {
    uint32_t                           n_ctx;
    uint32_t                           n_batch;
    uint32_t                           n_ubatch;
    uint32_t                           n_seq_max;
    uint32_t                           n_rs_seq;
    uint32_t                           n_outputs_max;
    uint32_t                           n_outputs_max_per_seq;
    int32_t                            n_threads;
    int32_t                            n_threads_batch;
    enum llama_context_type            ctx_type;
    int                                rope_scaling_type;
    enum llama_pooling_type            pooling_type;
    enum llama_attention_type          attention_type;
    enum llama_flash_attn_type         flash_attn_type;
    float                              rope_freq_base;
    float                              rope_freq_scale;
    float                              yarn_ext_factor;
    float                              yarn_attn_factor;
    float                              yarn_beta_fast;
    float                              yarn_beta_slow;
    uint32_t                           yarn_orig_ctx;
    void *                             cb_eval;
    void *                             cb_eval_user_data;
    int                                type_k;
    int                                type_v;
    size_t                             moe_cache_size;
    float                              moe_cache_cpu_share;
    ggml_abort_callback                abort_callback;
    void *                             abort_callback_data;
    bool                               embeddings;
    bool                               offload_kqv;
    bool                               no_perf;
    bool                               op_offload;
    bool                               swa_full;
    bool                               kv_unified;
    struct llama_sampler_seq_config *  samplers;
    size_t                             n_samplers;
    struct llama_context *             ctx_other;
};

struct cozy_llama_batch {
    int32_t       n_tokens;
    llama_token * token;
    float *       embd;
    llama_pos *   pos;
    int32_t *     n_seq_id;
    llama_seq_id ** seq_id;
    int8_t *      logits;
};

struct cozy_llama_sampler_chain_params {
    bool no_perf;
};

// --------------------------------------------------------------------------- ABI layout assertions

#define COZY_CHECK_LAYOUT(A, B)                                                              \
    static_assert(sizeof(A) == sizeof(B), "ABI size mismatch: " #A " vs " #B);                \
    static_assert(alignof(A) == alignof(B), "ABI alignment mismatch: " #A " vs " #B)

#define COZY_CHECK_FIELD(A, B, FIELD)                                                        \
    static_assert(offsetof(A, FIELD) == offsetof(B, FIELD),                                   \
                  "ABI offset mismatch on " #B "." #FIELD);                                   \
    static_assert(sizeof(decltype(A::FIELD)) == sizeof(decltype(B::FIELD)),                   \
                  "ABI field size mismatch on " #B "." #FIELD)

// Enum width checks matching Rust `#[repr(C)]` / `c_int`.
static_assert(sizeof(enum llama_split_mode) == sizeof(int), "llama_split_mode width");
static_assert(sizeof(enum llama_load_mode) == sizeof(int), "llama_load_mode width");
static_assert(sizeof(enum llama_lazy_mode) == sizeof(int), "llama_lazy_mode width");
static_assert(sizeof(enum llama_context_type) == sizeof(int), "llama_context_type width");
static_assert(sizeof(enum llama_pooling_type) == sizeof(int), "llama_pooling_type width");
static_assert(sizeof(enum llama_attention_type) == sizeof(int), "llama_attention_type width");
static_assert(sizeof(enum llama_flash_attn_type) == sizeof(int), "llama_flash_attn_type width");
static_assert(sizeof(enum llama_rope_scaling_type) == sizeof(int), "llama_rope_scaling_type width");
static_assert(sizeof(enum ggml_type) == sizeof(int), "ggml_type width");
static_assert(sizeof(ggml_backend_sched_eval_callback) == sizeof(void *), "cb_eval ptr width");

COZY_CHECK_LAYOUT(cozy_ggml_init_params, ggml_init_params);
COZY_CHECK_FIELD(cozy_ggml_init_params, ggml_init_params, mem_size);
COZY_CHECK_FIELD(cozy_ggml_init_params, ggml_init_params, mem_buffer);
COZY_CHECK_FIELD(cozy_ggml_init_params, ggml_init_params, no_alloc);

COZY_CHECK_LAYOUT(cozy_llama_sampler_seq_config, llama_sampler_seq_config);
COZY_CHECK_FIELD(cozy_llama_sampler_seq_config, llama_sampler_seq_config, seq_id);
COZY_CHECK_FIELD(cozy_llama_sampler_seq_config, llama_sampler_seq_config, sampler);

COZY_CHECK_LAYOUT(cozy_llama_model_tensor_buft_override, llama_model_tensor_buft_override);
COZY_CHECK_FIELD(cozy_llama_model_tensor_buft_override, llama_model_tensor_buft_override, pattern);
COZY_CHECK_FIELD(cozy_llama_model_tensor_buft_override, llama_model_tensor_buft_override, buft);

COZY_CHECK_LAYOUT(cozy_llama_model_params, llama_model_params);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, devices);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, tensor_buft_overrides);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, n_gpu_layers);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, split_mode);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, load_mode);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, lazy_mode);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, main_gpu);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, tensor_split);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, progress_callback);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, progress_callback_user_data);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, kv_overrides);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, vocab_only);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, check_tensors);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, use_extra_bufts);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, no_host);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, no_alloc);
COZY_CHECK_FIELD(cozy_llama_model_params, llama_model_params, load_mtp);

COZY_CHECK_LAYOUT(cozy_llama_context_params, llama_context_params);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_ctx);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_batch);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_ubatch);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_seq_max);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_rs_seq);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_outputs_max);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_outputs_max_per_seq);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_threads);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_threads_batch);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, ctx_type);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, rope_scaling_type);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, pooling_type);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, attention_type);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, flash_attn_type);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, rope_freq_base);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, rope_freq_scale);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, yarn_ext_factor);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, yarn_attn_factor);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, yarn_beta_fast);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, yarn_beta_slow);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, yarn_orig_ctx);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, cb_eval);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, cb_eval_user_data);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, type_k);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, type_v);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, moe_cache_size);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, moe_cache_cpu_share);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, abort_callback);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, abort_callback_data);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, embeddings);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, offload_kqv);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, no_perf);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, op_offload);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, swa_full);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, kv_unified);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, samplers);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, n_samplers);
COZY_CHECK_FIELD(cozy_llama_context_params, llama_context_params, ctx_other);

COZY_CHECK_LAYOUT(cozy_llama_batch, llama_batch);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, n_tokens);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, token);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, embd);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, pos);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, n_seq_id);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, seq_id);
COZY_CHECK_FIELD(cozy_llama_batch, llama_batch, logits);

COZY_CHECK_LAYOUT(cozy_llama_sampler_chain_params, llama_sampler_chain_params);
COZY_CHECK_FIELD(cozy_llama_sampler_chain_params, llama_sampler_chain_params, no_perf);

#ifdef COZY_HAS_MTMD
struct cozy_mtmd_input_text {
    const char * text;
    size_t       text_len;
    bool         add_special;
    bool         parse_special;
};

struct cozy_mtmd_context_params {
    bool                             use_gpu;
    ggml_backend_dev_t               device;
    bool                             print_timings;
    int                              n_threads;
    const char *                     image_marker;
    const char *                     media_marker;
    enum llama_flash_attn_type       flash_attn_type;
    bool                             warmup;
    int                              image_min_tokens;
    int                              image_max_tokens;
    ggml_backend_sched_eval_callback cb_eval;
    void *                           cb_eval_user_data;
    int32_t                          batch_max_tokens;
    mtmd_progress_callback           progress_callback;
    void *                           progress_callback_user_data;
};

static_assert(sizeof(enum mtmd_input_chunk_type) == sizeof(int), "mtmd_input_chunk_type width");

COZY_CHECK_LAYOUT(cozy_mtmd_input_text, mtmd_input_text);
COZY_CHECK_FIELD(cozy_mtmd_input_text, mtmd_input_text, text);
COZY_CHECK_FIELD(cozy_mtmd_input_text, mtmd_input_text, text_len);
COZY_CHECK_FIELD(cozy_mtmd_input_text, mtmd_input_text, add_special);
COZY_CHECK_FIELD(cozy_mtmd_input_text, mtmd_input_text, parse_special);

COZY_CHECK_LAYOUT(cozy_mtmd_context_params, mtmd_context_params);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, use_gpu);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, device);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, print_timings);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, n_threads);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, image_marker);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, media_marker);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, flash_attn_type);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, warmup);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, image_min_tokens);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, image_max_tokens);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, cb_eval);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, cb_eval_user_data);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, batch_max_tokens);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, progress_callback);
COZY_CHECK_FIELD(cozy_mtmd_context_params, mtmd_context_params, progress_callback_user_data);
#endif

// --------------------------------------------------------------------------- C-ABI memory breakdown

extern "C" {

// Matches `crates/llm/src/ffi.rs::LlamaMemoryBreakdownEntry`.
struct cozy_llama_memory_breakdown_entry {
    const char * buft_name;
    bool         is_host;
    size_t       model;
    size_t       context;
    size_t       compute;
};

// Projects upstream's C++ `std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>`
// into a flat C array. Writes up to `cap` entries into `out` (if non-null) and returns the total
// number of buffer types present in `ctx`.
size_t cozy_llama_get_memory_breakdown(
    const struct llama_context *                ctx,
    struct cozy_llama_memory_breakdown_entry * out,
    size_t                                      cap) {
    if (ctx == nullptr) {
        return 0;
    }
    try {
        const auto breakdown = llama_get_memory_breakdown(ctx);
        size_t written = 0;
        if (out != nullptr) {
            for (const auto & entry : breakdown) {
                if (written >= cap) {
                    break;
                }
                ggml_backend_buffer_type_t buft = entry.first;
                const auto & data               = entry.second;
                out[written].buft_name          = buft ? ggml_backend_buft_name(buft) : nullptr;
                out[written].is_host            = buft ? ggml_backend_buft_is_host(buft) : false;
                out[written].model              = data.model;
                out[written].context            = data.context;
                out[written].compute            = data.compute;
                ++written;
            }
        }
        return breakdown.size();
    } catch (...) {
        return 0;
    }
}

// --------------------------------------------------------------------------- Zero-copy borrowed CPU buffer bridge

#if COZY_HAS_GGML_BACKEND_IMPL_HEADER
struct cozy_ggml_backend_buffer_type_i_mirror {
    const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
    ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
    ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
    size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
    size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
};

struct cozy_ggml_backend_buffer_type_mirror {
    struct cozy_ggml_backend_buffer_type_i_mirror iface;
    ggml_backend_dev_t                            device;
    void *                                        context;
};

struct cozy_ggml_backend_buffer_i_mirror {
    void             (*free_buffer)  (ggml_backend_buffer_t buffer);
    void *           (*get_base)     (ggml_backend_buffer_t buffer);
    enum ggml_status (*init_tensor)  (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    void             (*memset_tensor)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);
    void             (*set_tensor)   (ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    void             (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    void             (*set_tensor_2d)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    void             (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    bool             (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
    void             (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
    void             (*reset)        (ggml_backend_buffer_t buffer);
    void             (*set_tensor_n) (ggml_backend_buffer_t buffer,       struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
    void             (*get_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
    bool             (*cpy_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);
};

struct cozy_ggml_backend_buffer_mirror {
    struct cozy_ggml_backend_buffer_i_mirror iface;
    ggml_backend_buffer_type_t               buft;
    void *                                   context;
    size_t                                   size;
    enum ggml_backend_buffer_usage           usage;
};

COZY_CHECK_LAYOUT(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i, get_name);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i, alloc_buffer);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i, alloc_buffer_n);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i, get_alignment);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_i_mirror, ggml_backend_buffer_type_i, is_host);

COZY_CHECK_LAYOUT(cozy_ggml_backend_buffer_type_mirror, ggml_backend_buffer_type);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_mirror, ggml_backend_buffer_type, iface);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_mirror, ggml_backend_buffer_type, device);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_type_mirror, ggml_backend_buffer_type, context);

COZY_CHECK_LAYOUT(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, free_buffer);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, get_base);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, set_tensor);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, get_tensor);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, cpy_tensor);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, clear);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_i_mirror, ggml_backend_buffer_i, cpy_tensor_n);

COZY_CHECK_LAYOUT(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer, iface);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer, buft);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer, context);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer, size);
COZY_CHECK_FIELD(cozy_ggml_backend_buffer_mirror, ggml_backend_buffer, usage);
#endif

struct cozy_borrowed_cpu_buffer_context {
    void * data;
    void (*release)(void *);
    void * release_ctx;
};

static void cozy_borrowed_cpu_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) {
        return;
    }
    auto * ctx = static_cast<cozy_borrowed_cpu_buffer_context *>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->release != nullptr) {
            ctx->release(ctx->release_ctx);
        }
        delete ctx;
        buffer->context = nullptr;
    }
}

static void * cozy_borrowed_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) {
        return nullptr;
    }
    auto * ctx = static_cast<cozy_borrowed_cpu_buffer_context *>(buffer->context);
    return ctx != nullptr ? ctx->data : nullptr;
}

static void cozy_borrowed_cpu_buffer_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor *  tensor,
    uint8_t               value,
    size_t                offset,
    size_t                size) {
    (void) buffer;
    if (tensor != nullptr && tensor->data != nullptr && size > 0) {
        std::memset(static_cast<char *>(tensor->data) + offset, value, size);
    }
}

static void cozy_borrowed_cpu_buffer_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor *  tensor,
    const void *          data,
    size_t                offset,
    size_t                size) {
    (void) buffer;
    if (tensor != nullptr && tensor->data != nullptr && data != nullptr && size > 0) {
        char * dst = static_cast<char *>(tensor->data) + offset;
        if (dst != static_cast<const char *>(data)) {
            std::memcpy(dst, data, size);
        }
    }
}

static void cozy_borrowed_cpu_buffer_get_tensor(
    ggml_backend_buffer_t      buffer,
    const struct ggml_tensor * tensor,
    void *                     data,
    size_t                     offset,
    size_t                     size) {
    (void) buffer;
    if (tensor != nullptr && tensor->data != nullptr && data != nullptr && size > 0) {
        std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
    }
}

static bool cozy_borrowed_cpu_buffer_cpy_tensor(
    ggml_backend_buffer_t      buffer,
    const struct ggml_tensor * src,
    struct ggml_tensor *       dst) {
    (void) buffer;
    if (src != nullptr && dst != nullptr && src->buffer != nullptr &&
        ggml_backend_buffer_is_host(src->buffer)) {
        const size_t n = ggml_nbytes(src);
        if (n > 0 && src->data != dst->data) {
            std::memcpy(dst->data, src->data, n);
        }
        return true;
    }
    return false;
}

static void cozy_borrowed_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    void * base = cozy_borrowed_cpu_buffer_get_base(buffer);
    if (base != nullptr && buffer->size > 0) {
        std::memset(base, value, buffer->size);
    }
}

static const struct ggml_backend_buffer_i cozy_borrowed_cpu_buffer_i = {
    /* .free_buffer   = */ cozy_borrowed_cpu_buffer_free,
    /* .get_base      = */ cozy_borrowed_cpu_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ cozy_borrowed_cpu_buffer_memset_tensor,
    /* .set_tensor    = */ cozy_borrowed_cpu_buffer_set_tensor,
    /* .get_tensor    = */ cozy_borrowed_cpu_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ cozy_borrowed_cpu_buffer_cpy_tensor,
    /* .clear         = */ cozy_borrowed_cpu_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// Creates a CPU `ggml_backend_buffer_t` borrowing caller-owned aligned host memory `[ptr, ptr+size)`.
// Uses the process-static `ggml_backend_cpu_buffer_type()` as `buffer->buft` so the buffer stays
// valid even after any temporary placement buffer type is freed, and invokes `release(release_ctx)`
// exactly once when `ggml_backend_buffer_free` destroys the buffer. Returns nullptr without calling
// `release` on failure.
ggml_backend_buffer_t cozy_ggml_borrowed_cpu_buffer_from_ptr(
    void *  ptr,
    size_t  size,
    void (*release)(void *),
    void *  release_ctx) {
    if (ptr == nullptr || size == 0) {
        return nullptr;
    }
    auto * ctx = new (std::nothrow) cozy_borrowed_cpu_buffer_context{ ptr, release, release_ctx };
    if (ctx == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(
        ggml_backend_cpu_buffer_type(),
        cozy_borrowed_cpu_buffer_i,
        ctx,
        size);
    if (buf == nullptr) {
        delete ctx;
        return nullptr;
    }
    return buf;
}

typedef ggml_backend_buffer_t (*cozy_ggml_cpu_place_fn)(
    void *                ctx,
    struct ggml_tensor ** tensors,
    int                   n_tensors);

struct cozy_borrowed_cpu_buft_context {
    cozy_ggml_cpu_place_fn place_fn;
    void *                 place_ctx;
};

static const char * cozy_borrowed_cpu_buft_get_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return "CPU_Borrowed";
}

static ggml_backend_buffer_t cozy_borrowed_cpu_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size) {
    (void) buft;
    return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
}

static ggml_backend_buffer_t cozy_borrowed_cpu_buft_alloc_buffer_n(
    ggml_backend_buffer_type_t buft,
    struct ggml_tensor **      tensors,
    int                        n_tensors) {
    if (buft == nullptr || buft->context == nullptr) {
        return nullptr;
    }
    auto * ctx = static_cast<cozy_borrowed_cpu_buft_context *>(buft->context);
    if (ctx->place_fn == nullptr) {
        return nullptr;
    }
    return ctx->place_fn(ctx->place_ctx, tensors, n_tensors);
}

static size_t cozy_borrowed_cpu_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static bool cozy_borrowed_cpu_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return true;
}

// Creates a temporary host buffer type passed via `llama_model_params::tensor_buft_overrides`
// whose `alloc_buffer_n` delegates placement to `place_fn(place_ctx, tensors, n_tensors)`.
// All returned buffers must carry the process-static `ggml_backend_cpu_buffer_type()` so this
// temporary `buft` can be safely freed via `cozy_ggml_borrowed_cpu_buft_free` once
// `llama_model_init_from_user` returns.
ggml_backend_buffer_type_t cozy_ggml_borrowed_cpu_buft_new(
    cozy_ggml_cpu_place_fn place_fn,
    void *                 place_ctx) {
    if (place_fn == nullptr) {
        return nullptr;
    }
    auto * ctx = new (std::nothrow) cozy_borrowed_cpu_buft_context{ place_fn, place_ctx };
    if (ctx == nullptr) {
        return nullptr;
    }
    struct ggml_backend_buffer_type_i iface = {
        /* .get_name         = */ cozy_borrowed_cpu_buft_get_name,
        /* .alloc_buffer     = */ cozy_borrowed_cpu_buft_alloc_buffer,
        /* .alloc_buffer_n   = */ cozy_borrowed_cpu_buft_alloc_buffer_n,
        /* .get_alignment    = */ cozy_borrowed_cpu_buft_get_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ cozy_borrowed_cpu_buft_is_host,
    };
    auto * buft = new (std::nothrow) ggml_backend_buffer_type{ iface, nullptr, ctx };
    if (buft == nullptr) {
        delete ctx;
        return nullptr;
    }
    return buft;
}

void cozy_ggml_borrowed_cpu_buft_free(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return;
    }
    auto * ctx = static_cast<cozy_borrowed_cpu_buft_context *>(buft->context);
    delete ctx;
    delete buft;
}

ggml_backend_buffer_t cozy_ggml_multi_buffer_alloc(
    ggml_backend_buffer_t * buffers,
    size_t                  n_buffers) {
    if (buffers == nullptr || n_buffers == 0) {
        return nullptr;
    }
    return ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);
}

} // extern "C"
