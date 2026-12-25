// SPDX-License-Identifier: Apache-2.0
//
// Hidden-visibility C++17 runtime shim supplying the ~25 `extern "C"` `ggml_*` and
// `ggml_backend_buffer_*` symbols referenced by the vendored unmodified MIT `ggml-cuda`
// kernel subset (`sk_ggml_cuda`, pinned by `UPSTREAM-PINS.toml [pins.llama_cpp]`).
//
// Design invariants:
// 1. Compiled with `-fvisibility=hidden` and linked with `-Wl,-Bsymbolic -Wl,-z,defs`
//    and `cmake/sidecar.map` so these symbols are strictly private to the sidecar and can
//    NEVER bind to or collide with `libllama` / `libggml` in the same process.
// 2. Pure host C++17 (`GGML_COMMON_DECL_CPP`, zero CUDA headers or `<<<>>>` syntax) so
//    it compiles cleanly with host `g++` / MSVC `cl.exe` as well as in CI.
// 3. `ggml_abort` throws `strassen_ggml::GgmlAbortError` (caught at every `extern "C"`
//    entrypoint in `ggml_cuda_bridge.cu`) instead of calling `std::abort()`.

#define GGML_COMMON_DECL_CPP

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-common.h"
#include "ggml/exceptions.hpp"

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

// ============================================================================
// Compile-time ABI lockstep checks against pinned upstream `llama.cpp` `b13235`
// ============================================================================

static_assert(GGML_TYPE_F32     ==  0, "ggml_type drift: F32");
static_assert(GGML_TYPE_F16     ==  1, "ggml_type drift: F16");
static_assert(GGML_TYPE_Q4_0    ==  2, "ggml_type drift: Q4_0");
static_assert(GGML_TYPE_Q4_1    ==  3, "ggml_type drift: Q4_1");
static_assert(GGML_TYPE_Q5_0    ==  6, "ggml_type drift: Q5_0");
static_assert(GGML_TYPE_Q5_1    ==  7, "ggml_type drift: Q5_1");
static_assert(GGML_TYPE_Q8_0    ==  8, "ggml_type drift: Q8_0");
static_assert(GGML_TYPE_Q8_1    ==  9, "ggml_type drift: Q8_1");
static_assert(GGML_TYPE_Q2_K    == 10, "ggml_type drift: Q2_K");
static_assert(GGML_TYPE_Q3_K    == 11, "ggml_type drift: Q3_K");
static_assert(GGML_TYPE_Q4_K    == 12, "ggml_type drift: Q4_K");
static_assert(GGML_TYPE_Q5_K    == 13, "ggml_type drift: Q5_K");
static_assert(GGML_TYPE_Q6_K    == 14, "ggml_type drift: Q6_K");
static_assert(GGML_TYPE_Q8_K    == 15, "ggml_type drift: Q8_K");
static_assert(GGML_TYPE_IQ2_XXS == 16, "ggml_type drift: IQ2_XXS");
static_assert(GGML_TYPE_IQ2_XS  == 17, "ggml_type drift: IQ2_XS");
static_assert(GGML_TYPE_IQ3_XXS == 18, "ggml_type drift: IQ3_XXS");
static_assert(GGML_TYPE_IQ1_S   == 19, "ggml_type drift: IQ1_S");
static_assert(GGML_TYPE_IQ4_NL  == 20, "ggml_type drift: IQ4_NL");
static_assert(GGML_TYPE_IQ3_S   == 21, "ggml_type drift: IQ3_S");
static_assert(GGML_TYPE_IQ2_S   == 22, "ggml_type drift: IQ2_S");
static_assert(GGML_TYPE_IQ4_XS  == 23, "ggml_type drift: IQ4_XS");
static_assert(GGML_TYPE_I8      == 24, "ggml_type drift: I8");
static_assert(GGML_TYPE_I16     == 25, "ggml_type drift: I16");
static_assert(GGML_TYPE_I32     == 26, "ggml_type drift: I32");
static_assert(GGML_TYPE_I64     == 27, "ggml_type drift: I64");
static_assert(GGML_TYPE_F64     == 28, "ggml_type drift: F64");
static_assert(GGML_TYPE_IQ1_M   == 29, "ggml_type drift: IQ1_M");
static_assert(GGML_TYPE_BF16    == 30, "ggml_type drift: BF16");
static_assert(GGML_TYPE_TQ1_0   == 34, "ggml_type drift: TQ1_0");
static_assert(GGML_TYPE_TQ2_0   == 35, "ggml_type drift: TQ2_0");
static_assert(GGML_TYPE_MXFP4   == 39, "ggml_type drift: MXFP4");
static_assert(GGML_TYPE_NVFP4   == 40, "ggml_type drift: NVFP4");
static_assert(GGML_TYPE_Q1_0    == 41, "ggml_type drift: Q1_0");
static_assert(GGML_TYPE_Q2_0    == 42, "ggml_type drift: Q2_0");
static_assert(GGML_TYPE_F8_E4M3 == 43, "ggml_type drift: F8_E4M3");
static_assert(GGML_TYPE_COUNT   == 44, "ggml_type drift: COUNT");

static_assert(sizeof(block_q4_0) ==  18, "block_q4_0 size mismatch");
static_assert(sizeof(block_q4_1) ==  20, "block_q4_1 size mismatch");
static_assert(sizeof(block_q5_0) ==  22, "block_q5_0 size mismatch");
static_assert(sizeof(block_q5_1) ==  24, "block_q5_1 size mismatch");
static_assert(sizeof(block_q8_0) ==  34, "block_q8_0 size mismatch");
static_assert(sizeof(block_q8_1) ==  36, "block_q8_1 size mismatch");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");
static_assert(GGML_MAX_DIMS      ==   4, "GGML_MAX_DIMS mismatch");

namespace {

struct ShimTypeTrait {
    const char * name;
    int64_t      blck_size;
    size_t       type_size;
    bool         is_quantized;
};

static const ShimTypeTrait & lookup_type_trait(enum ggml_type type) {
    static const ShimTypeTrait kTraits[GGML_TYPE_COUNT] = {
        /*  0 F32     */ { "f32",     1,         sizeof(float),           false },
        /*  1 F16     */ { "f16",     1,         sizeof(ggml_fp16_t),     false },
        /*  2 Q4_0    */ { "q4_0",    QK4_0,     sizeof(block_q4_0),      true  },
        /*  3 Q4_1    */ { "q4_1",    QK4_1,     sizeof(block_q4_1),      true  },
        /*  4 REMOVED */ { "REMOVED", 0,         0,                       false },
        /*  5 REMOVED */ { "REMOVED", 0,         0,                       false },
        /*  6 Q5_0    */ { "q5_0",    QK5_0,     sizeof(block_q5_0),      true  },
        /*  7 Q5_1    */ { "q5_1",    QK5_1,     sizeof(block_q5_1),      true  },
        /*  8 Q8_0    */ { "q8_0",    QK8_0,     sizeof(block_q8_0),      true  },
        /*  9 Q8_1    */ { "q8_1",    QK8_1,     sizeof(block_q8_1),      true  },
        /* 10 Q2_K    */ { "q2_K",    QK_K,      sizeof(block_q2_K),      true  },
        /* 11 Q3_K    */ { "q3_K",    QK_K,      sizeof(block_q3_K),      true  },
        /* 12 Q4_K    */ { "q4_K",    QK_K,      sizeof(block_q4_K),      true  },
        /* 13 Q5_K    */ { "q5_K",    QK_K,      sizeof(block_q5_K),      true  },
        /* 14 Q6_K    */ { "q6_K",    QK_K,      sizeof(block_q6_K),      true  },
        /* 15 Q8_K    */ { "q8_K",    QK_K,      sizeof(block_q8_K),      true  },
        /* 16 IQ2_XXS */ { "iq2_xxs", QK_K,      sizeof(block_iq2_xxs),   true  },
        /* 17 IQ2_XS  */ { "iq2_xs",  QK_K,      sizeof(block_iq2_xs),    true  },
        /* 18 IQ3_XXS */ { "iq3_xxs", QK_K,      sizeof(block_iq3_xxs),   true  },
        /* 19 IQ1_S   */ { "iq1_s",   QK_K,      sizeof(block_iq1_s),     true  },
        /* 20 IQ4_NL  */ { "iq4_nl",  QK4_NL,    sizeof(block_iq4_nl),    true  },
        /* 21 IQ3_S   */ { "iq3_s",   QK_K,      sizeof(block_iq3_s),     true  },
        /* 22 IQ2_S   */ { "iq2_s",   QK_K,      sizeof(block_iq2_s),     true  },
        /* 23 IQ4_XS  */ { "iq4_xs",  QK_K,      sizeof(block_iq4_xs),    true  },
        /* 24 I8      */ { "i8",      1,         sizeof(int8_t),          false },
        /* 25 I16     */ { "i16",     1,         sizeof(int16_t),         false },
        /* 26 I32     */ { "i32",     1,         sizeof(int32_t),         false },
        /* 27 I64     */ { "i64",     1,         sizeof(int64_t),         false },
        /* 28 F64     */ { "f64",     1,         sizeof(double),          false },
        /* 29 IQ1_M   */ { "iq1_m",   QK_K,      sizeof(block_iq1_m),     true  },
        /* 30 BF16    */ { "bf16",    1,         sizeof(ggml_bf16_t),     false },
        /* 31 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 32 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 33 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 34 TQ1_0   */ { "tq1_0",   QK_K,      sizeof(block_tq1_0),     true  },
        /* 35 TQ2_0   */ { "tq2_0",   QK_K,      sizeof(block_tq2_0),     true  },
        /* 36 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 37 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 38 REMOVED */ { "REMOVED", 0,         0,                       false },
        /* 39 MXFP4   */ { "mxfp4",   QK_MXFP4,  sizeof(block_mxfp4),     true  },
        /* 40 NVFP4   */ { "nvfp4",   QK_NVFP4,  sizeof(block_nvfp4),     true  },
        /* 41 Q1_0    */ { "q1_0",    QK1_0,     sizeof(block_q1_0),      true  },
        /* 42 Q2_0    */ { "q2_0",    QK2_0,     sizeof(block_q2_0),      true  },
        /* 43 F8_E4M3 */ { "f8_e4m3", 1,         sizeof(ggml_fp8_e4m3_t), false },
    };
    static const ShimTypeTrait kUnknown = { "UNKNOWN", 0, 0, false };
    const int idx = static_cast<int>(type);
    if (idx < 0 || idx >= static_cast<int>(GGML_TYPE_COUNT)) {
        return kUnknown;
    }
    return kTraits[idx];
}

static inline float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    constexpr float kPi = 3.14159265358979323846f;
    return static_cast<float>(n_dims) *
           std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * kPi)) /
           (2.0f * std::log(base));
}

} // namespace

extern "C" {

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", args);
    va_end(args);

    std::fprintf(stderr, "[strassen-ggml] GGML_ABORT at %s:%d: %s\n",
                 file ? file : "<unknown>", line, buf);
    throw strassen_ggml::GgmlAbortError(
        std::string(file ? file : "<unknown>") + ":" + std::to_string(line) + ": " + buf);
}

void ggml_print_backtrace(void) {
    // Intentional no-op inside the isolated CUDA kernel sidecar.
}

void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    if (level != GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_WARN) {
        return;
    }
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format ? format : "", args);
    va_end(args);
}

int64_t ggml_blck_size(enum ggml_type type) {
    return lookup_type_trait(type).blck_size;
}

size_t ggml_type_size(enum ggml_type type) {
    return lookup_type_trait(type).type_size;
}

const char * ggml_type_name(enum ggml_type type) {
    return lookup_type_trait(type).name;
}

size_t ggml_element_size(const struct ggml_tensor * tensor) {
    return tensor ? ggml_type_size(tensor->type) : 0;
}

bool ggml_is_quantized(enum ggml_type type) {
    return lookup_type_trait(type).is_quantized;
}

int64_t ggml_nelements(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return 0;
    }
    return tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3];
}

int64_t ggml_nrows(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return 0;
    }
    return tensor->ne[1] * tensor->ne[2] * tensor->ne[3];
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return 0;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }
    const int64_t blck = ggml_blck_size(tensor->type);
    if (blck <= 0) {
        return 0;
    }
    size_t nbytes = (static_cast<size_t>(tensor->ne[0]) / static_cast<size_t>(blck)) * tensor->nb[0];
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        nbytes += static_cast<size_t>(tensor->ne[i] - 1) * tensor->nb[i];
    }
    return nbytes;
}

bool ggml_is_empty(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] == 0) {
            return true;
        }
    }
    return false;
}

bool ggml_is_matrix(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    return tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_contiguous_0(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    const int64_t blck = ggml_blck_size(tensor->type);
    if (blck <= 0) {
        return false;
    }
    if (tensor->nb[0] != ggml_type_size(tensor->type)) {
        return false;
    }
    size_t expected_nb1 = (static_cast<size_t>(tensor->ne[0]) / static_cast<size_t>(blck)) * tensor->nb[0];
    if (tensor->ne[1] > 1 && tensor->nb[1] != expected_nb1) {
        return false;
    }
    size_t expected_nb2 = static_cast<size_t>(tensor->ne[1]) * tensor->nb[1];
    if (tensor->ne[2] > 1 && tensor->nb[2] != expected_nb2) {
        return false;
    }
    size_t expected_nb3 = static_cast<size_t>(tensor->ne[2]) * tensor->nb[2];
    if (tensor->ne[3] > 1 && tensor->nb[3] != expected_nb3) {
        return false;
    }
    return true;
}

bool ggml_is_contiguous(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_0(tensor);
}

bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    return tensor->ne[0] == ggml_blck_size(tensor->type) ||
           tensor->nb[0] == ggml_type_size(tensor->type);
}

bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    const int64_t blck = ggml_blck_size(tensor->type);
    if (blck <= 0) {
        return false;
    }
    return ggml_nbytes(tensor) ==
           static_cast<size_t>(ggml_nelements(tensor)) * ggml_type_size(tensor->type) / static_cast<size_t>(blck);
}

bool ggml_are_same_shape(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    if (!t0 || !t1) {
        return false;
    }
    return t0->ne[0] == t1->ne[0] &&
           t0->ne[1] == t1->ne[1] &&
           t0->ne[2] == t1->ne[2] &&
           t0->ne[3] == t1->ne[3];
}

bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    if (!t0 || !t1) {
        return false;
    }
    return t0->nb[0] == t1->nb[0] &&
           t0->nb[1] == t1->nb[1] &&
           t0->nb[2] == t1->nb[2] &&
           t0->nb[3] == t1->nb[3];
}

enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor) {
    if (!tensor || tensor->op != GGML_OP_UNARY) {
        ggml_abort(__FILE__, __LINE__, "ggml_get_unary_op: tensor is not GGML_OP_UNARY");
    }
    return static_cast<enum ggml_unary_op>(ggml_get_op_params_i32(tensor, 0));
}

enum ggml_prec ggml_prec_get_acc(const struct ggml_tensor * a) {
    if (!a || (a->op != GGML_OP_MUL_MAT && a->op != GGML_OP_MUL_MAT_ID)) {
        return GGML_PREC_UNDEFINED;
    }
    return static_cast<enum ggml_prec>(ggml_get_op_params_i32(a, 0));
}

void ggml_rope_yarn_corr_dims(
        int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, bool truncate, float dims[2]) {
    float start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = std::floor(start);
        end   = std::ceil(end);
    }
    dims[0] = start > 0.0f ? start : 0.0f;
    const float max_dim = static_cast<float>(n_dims - 1);
    dims[1] = end < max_dim ? end : max_dim;
}

bool ggml_rope_get_truncate(const struct ggml_tensor * a) {
    if (!a || (a->op != GGML_OP_ROPE && a->op != GGML_OP_ROPE_BACK)) {
        ggml_abort(__FILE__, __LINE__, "ggml_rope_get_truncate: tensor is not ROPE");
    }
    return ggml_get_op_params_i32(a, 3) == 0;
}

int64_t ggml_time_us(void) {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    (void) buffer;
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    (void) buffer;
    return ggml_nbytes(tensor);
}

} // extern "C"
