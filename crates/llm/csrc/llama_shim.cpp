// C-ABI bridge and compile-time struct layout verification for `cozy-llm` (`crates/llm/src/ffi.rs`)
// against upstream `llama.cpp` (`b13235`).
//
// Compiled by `crates/llm/build.rs` when `--features llama` is enabled and `LLAMA_SRC_DIR` points
// to a `llama.cpp` checkout (providing `include/llama.h`, `src/llama-ext.h`, and `ggml/include/`).

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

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

} // extern "C"
