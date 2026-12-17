// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA synchronization, parity, and CUDA-Graph test for
// `sol_approx_merge_pooled_tc_kernel` (`crates/strassen/csrc/attn/sol_approx_merge_tc.cu`).
//
// Build & run from `crates/strassen`:
//   nvcc -std=c++20 -arch=sm_120 -O3 -I csrc/attn tests/sol_merge_sync_test.cu csrc/attn/sol_approx_merge_tc.cu -o sol_merge_sync_test
//   ./sol_merge_sync_test
//   compute-sanitizer --tool synccheck --error-exitcode 1 ./sol_merge_sync_test
//   compute-sanitizer --tool racecheck --error-exitcode 1 ./sol_merge_sync_test
//
// Also check PTX register & spill counts across target SMs:
//   nvcc -std=c++20 -arch=sm_100 -O3 --ptxas-options=-v -I csrc/attn -c csrc/attn/sol_approx_merge_tc.cu -o /dev/null

#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strassen_attn;

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) {
            check_cuda(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

float det_val(uint64_t idx, float scale) {
    // Deterministic xorshift-like hash in [-scale, scale].
    uint64_t x = idx * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 30);
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 27);
    x *= 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    const double u = static_cast<double>(x & 0x00ffffffULL) / static_cast<double>(0x01000000ULL);
    return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
}

struct CaseSpec {
    const char* name;
    int batch;
    int heads;
    int seq_q;
    int seq_k;
    int q_start_row;
    int tile_q_blocks;
    int tile_k_blocks;
    int k_tiles_override;  // <= 0 => ceil_div(num_k_blk, tile_k_blocks)
    // Mask generator: returns 1 (exact) or 0 (approx/unselected) for (bh, qt, kt).
    int8_t (*mask_fn)(int bh, int qt, int kt, int k_tiles);
};

int8_t mask_all_exact(int, int, int, int) {
    return 1;
}

// Exact audit reproducer: 128 pooled tiles (256 k-blocks), first 127 exact, last 1 approx (2 blocks).
int8_t mask_partial_2_tail(int, int, int kt, int k_tiles) {
    return (kt == k_tiles - 1) ? 0 : 1;
}

// Full 64-entry final batch (32 pooled tiles of 2 blocks = 64 blocks unselected at the end).
int8_t mask_full_64_tail(int, int, int kt, int k_tiles) {
    return (kt >= k_tiles - 32) ? 0 : 1;
}

// 128 unselected blocks = 2 full 64-entry batches.
int8_t mask_full_128_tail(int, int, int kt, int k_tiles) {
    return (kt >= k_tiles - 64) ? 0 : 1;
}

// 66 unselected blocks = 1 full 64-entry batch + 2-entry partial tail.
int8_t mask_66_multi_tail(int, int, int kt, int k_tiles) {
    return (kt >= k_tiles - 33) ? 0 : 1;
}

// Asymmetric split-Q-tile pattern: even qt has approx blocks, odd qt is all exact (or vice versa).
int8_t mask_split_q_asymmetric(int bh, int qt, int kt, int k_tiles) {
    if (((qt + bh) & 1) == 0) {
        return (kt == k_tiles - 1 || (kt % 3 == 0)) ? 0 : 1;
    }
    return 1;
}

int8_t mask_all_approx(int, int, int, int) {
    return 0;
}

void run_case(const CaseSpec& spec, bool test_cuda_graph) {
    const int num_k_blk = ceil_div(spec.seq_k, kSolBlockK);
    const int q_tile_rows = spec.tile_q_blocks * kSolBlockQ;
    const int q_tiles = std::max(1, ceil_div(spec.seq_q, q_tile_rows));
    const int k_tiles = (spec.k_tiles_override > 0)
                            ? spec.k_tiles_override
                            : std::max(1, ceil_div(num_k_blk, spec.tile_k_blocks));
    const int64_t q_seq_stride = static_cast<int64_t>(spec.heads) * kHeadDim;
    const int64_t o_seq_stride = static_cast<int64_t>(spec.heads) * kHeadDim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const float scale_log2 = scale * kLog2E;

    const size_t q_elems = static_cast<size_t>(spec.batch) * spec.seq_q * spec.heads * kHeadDim;
    const size_t kc_elems = static_cast<size_t>(spec.batch) * spec.heads * num_k_blk * kHeadDim;
    const size_t mask_elems = static_cast<size_t>(spec.batch) * spec.heads * q_tiles * k_tiles;
    const size_t lse_elems = static_cast<size_t>(spec.batch) * spec.heads * spec.seq_q;

    std::vector<__nv_bfloat16> h_q(q_elems);
    std::vector<__nv_bfloat16> h_kc(kc_elems);
    std::vector<__nv_bfloat16> h_vm(kc_elems);
    std::vector<__nv_bfloat16> h_out_init(q_elems);
    std::vector<int8_t> h_mask(mask_elems);
    std::vector<float> h_lse_bh(lse_elems);

    for (size_t i = 0; i < q_elems; ++i) {
        h_q[i] = __float2bfloat16(det_val(i + 11, 0.75f));
        h_out_init[i] = __float2bfloat16(det_val(i + 100003, 0.5f));
    }
    for (size_t i = 0; i < kc_elems; ++i) {
        h_kc[i] = __float2bfloat16(det_val(i + 200009, 0.75f));
        h_vm[i] = __float2bfloat16(det_val(i + 300017, 0.5f));
    }
    for (int bh = 0; bh < spec.batch * spec.heads; ++bh) {
        for (int qt = 0; qt < q_tiles; ++qt) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                h_mask[(static_cast<size_t>(bh) * q_tiles + qt) * k_tiles + kt] =
                    spec.mask_fn(bh, qt, kt, k_tiles);
            }
        }
        for (int r = 0; r < spec.seq_q; ++r) {
            // Mix finite exact LSEs and one -INFINITY case when all blocks are approx.
            const bool all_zero = (spec.mask_fn == mask_all_approx);
            h_lse_bh[static_cast<size_t>(bh) * spec.seq_q + r] =
                all_zero ? -std::numeric_limits<float>::infinity()
                         : (1.5f + det_val(static_cast<uint64_t>(bh) * 997 + r, 0.8f));
        }
    }

    // Exact CPU FP32 reference matching `sol_approx_merge_pooled_tc_kernel`.
    std::vector<float> ref_out(q_elems, 0.0f);
    std::vector<float> ref_lse(lse_elems, 0.0f);
    for (size_t i = 0; i < q_elems; ++i) {
        ref_out[i] = __bfloat162float(h_out_init[i]);
    }

    const int eff_q_start = std::clamp(spec.q_start_row, 0, spec.seq_q);
    for (int b = 0; b < spec.batch; ++b) {
        for (int h = 0; h < spec.heads; ++h) {
            const int bh = b * spec.heads + h;
            for (int r = eff_q_start; r < spec.seq_q; ++r) {
                const int q_tile = std::min(q_tiles - 1, r / q_tile_rows);
                const int8_t* mrow = &h_mask[(static_cast<size_t>(bh) * q_tiles + q_tile) * k_tiles];
                const size_t q_off = (static_cast<size_t>(b) * spec.seq_q + r) * q_seq_stride +
                                     static_cast<size_t>(h) * kHeadDim;

                std::vector<int> kept_j;
                std::vector<double> scores_log2;
                double m_ap = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < num_k_blk; ++j) {
                    const int kt = j / spec.tile_k_blocks;
                    const bool keep = (kt >= k_tiles) || (mrow[kt] == 0);
                    if (!keep) {
                        continue;
                    }
                    const size_t kc_off =
                        (static_cast<size_t>(bh) * num_k_blk + j) * kHeadDim;
                    double dot = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        dot += static_cast<double>(__bfloat162float(h_q[q_off + d])) *
                               static_cast<double>(__bfloat162float(h_kc[kc_off + d]));
                    }
                    const int len_j = std::min(kSolBlockK, spec.seq_k - j * kSolBlockK);
                    const double s = dot * static_cast<double>(scale_log2) +
                                     std::log2(static_cast<double>(len_j));
                    kept_j.push_back(j);
                    scores_log2.push_back(s);
                    if (s > m_ap) {
                        m_ap = s;
                    }
                }

                double l_ap = 0.0;
                double acc[kHeadDim] = {};
                for (size_t idx = 0; idx < kept_j.size(); ++idx) {
                    const double p = std::exp2(scores_log2[idx] - m_ap);
                    l_ap += p;
                    const size_t vm_off =
                        (static_cast<size_t>(bh) * num_k_blk + kept_j[idx]) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) {
                        acc[d] += p * static_cast<double>(__bfloat162float(h_vm[vm_off + d]));
                    }
                }

                const double lse_ex_log2 =
                    static_cast<double>(h_lse_bh[static_cast<size_t>(bh) * spec.seq_q + r]) *
                    static_cast<double>(kLog2E);
                const double lse_ap_log2 =
                    (l_ap > 0.0) ? (m_ap + std::log2(std::max(l_ap, 1e-30)))
                                 : -std::numeric_limits<double>::infinity();
                const double top = std::max(lse_ex_log2, lse_ap_log2);
                const double w_ex = (lse_ex_log2 > -std::numeric_limits<double>::infinity() &&
                                     top > -std::numeric_limits<double>::infinity())
                                        ? std::exp2(lse_ex_log2 - top)
                                        : 0.0;
                const double w_ap = (lse_ap_log2 > -std::numeric_limits<double>::infinity() &&
                                     top > -std::numeric_limits<double>::infinity())
                                        ? std::exp2(lse_ap_log2 - top)
                                        : 0.0;
                const double denom = w_ex + w_ap;

                const size_t lse_out_idx =
                    (static_cast<size_t>(b) * spec.seq_q + r) * spec.heads + h;
                ref_lse[lse_out_idx] =
                    (denom > 0.0)
                        ? static_cast<float>((top + std::log2(std::max(denom, 1e-30))) *
                                             static_cast<double>(kLn2))
                        : -std::numeric_limits<float>::infinity();

                if (l_ap > 0.0 && denom > 0.0) {
                    const double inv_l = 1.0 / l_ap;
                    const double inv_d = 1.0 / denom;
                    for (int d = 0; d < kHeadDim; ++d) {
                        const double ex_v =
                            static_cast<double>(__bfloat162float(h_out_init[q_off + d]));
                        ref_out[q_off + d] =
                            static_cast<float>((ex_v * w_ex + (acc[d] * inv_l) * w_ap) * inv_d);
                    }
                }
            }
        }
    }

    DevBuf<__nv_bfloat16> d_q(q_elems), d_kc(kc_elems), d_vm(kc_elems), d_out(q_elems);
    DevBuf<int8_t> d_mask(mask_elems);
    DevBuf<float> d_lse_bh(lse_elems), d_lse_out(lse_elems);

    check_cuda(cudaMemcpy(d_q.ptr, h_q.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(d_kc.ptr, h_kc.data(), kc_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(d_vm.ptr, h_vm.data(), kc_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D vm");
    check_cuda(cudaMemcpy(d_out.ptr, h_out_init.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D out");
    check_cuda(cudaMemcpy(d_mask.ptr, h_mask.data(), mask_elems * sizeof(int8_t), cudaMemcpyHostToDevice), "H2D mask");
    check_cuda(cudaMemcpy(d_lse_bh.ptr, h_lse_bh.data(), lse_elems * sizeof(float), cudaMemcpyHostToDevice), "H2D lse_bh");
    check_cuda(cudaMemset(d_lse_out.ptr, 0, lse_elems * sizeof(float)), "memset lse_out");

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    if (test_cuda_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture");
        check_cuda(
            launch_sol_approx_merge_pooled_tc(
                d_q.ptr, d_kc.ptr, d_vm.ptr, d_mask.ptr, d_out.ptr, d_lse_bh.ptr, d_lse_out.ptr,
                spec.batch, spec.heads, spec.seq_q, spec.seq_k, spec.q_start_row, num_k_blk,
                q_tiles, k_tiles, spec.tile_q_blocks, spec.tile_k_blocks,
                q_seq_stride, o_seq_stride, scale_log2, stream),
            "launch in graph");
        check_cuda(cudaStreamEndCapture(stream, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "graphInstantiate");
        check_cuda(cudaGraphLaunch(graph_exec, stream), "graphLaunch");
        check_cuda(cudaStreamSynchronize(stream), "streamSync graph");
        check_cuda(cudaGraphExecDestroy(graph_exec), "graphExecDestroy");
        check_cuda(cudaGraphDestroy(graph), "graphDestroy");
    } else {
        check_cuda(
            launch_sol_approx_merge_pooled_tc(
                d_q.ptr, d_kc.ptr, d_vm.ptr, d_mask.ptr, d_out.ptr, d_lse_bh.ptr, d_lse_out.ptr,
                spec.batch, spec.heads, spec.seq_q, spec.seq_k, spec.q_start_row, num_k_blk,
                q_tiles, k_tiles, spec.tile_q_blocks, spec.tile_k_blocks,
                q_seq_stride, o_seq_stride, scale_log2, stream),
            "launch eager");
        check_cuda(cudaStreamSynchronize(stream), "streamSync eager");
    }
    check_cuda(cudaStreamDestroy(stream), "streamDestroy");

    std::vector<__nv_bfloat16> h_out_gpu(q_elems);
    std::vector<float> h_lse_gpu(lse_elems);
    check_cuda(cudaMemcpy(h_out_gpu.data(), d_out.ptr, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "D2H out");
    check_cuda(cudaMemcpy(h_lse_gpu.data(), d_lse_out.ptr, lse_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H lse");

    float max_out_err = 0.0f;
    float max_lse_err = 0.0f;
    for (int b = 0; b < spec.batch; ++b) {
        for (int h = 0; h < spec.heads; ++h) {
            for (int r = 0; r < spec.seq_q; ++r) {
                const size_t q_off = (static_cast<size_t>(b) * spec.seq_q + r) * q_seq_stride +
                                     static_cast<size_t>(h) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    const float got = __bfloat162float(h_out_gpu[q_off + d]);
                    const float want = ref_out[q_off + d];
                    const float err = std::fabs(got - want);
                    if (!std::isfinite(got) || err > max_out_err) {
                        max_out_err = err;
                    }
                    if (!std::isfinite(got) || err > 2.5e-2f) {
                        std::fprintf(
                            stderr,
                            "FAIL [%s] out mismatch b=%d h=%d r=%d d=%d got=%g want=%g err=%g\n",
                            spec.name, b, h, r, d, got, want, err);
                        std::exit(1);
                    }
                }
                if (r >= eff_q_start) {
                    const size_t lse_idx =
                        (static_cast<size_t>(b) * spec.seq_q + r) * spec.heads + h;
                    const float got_lse = h_lse_gpu[lse_idx];
                    const float want_lse = ref_lse[lse_idx];
                    const float lerr = (std::isinf(got_lse) && std::isinf(want_lse) &&
                                        (got_lse < 0) == (want_lse < 0))
                                           ? 0.0f
                                           : std::fabs(got_lse - want_lse);
                    if (lerr > max_lse_err) {
                        max_lse_err = lerr;
                    }
                    if (std::isnan(got_lse) || lerr > 5e-3f) {
                        std::fprintf(
                            stderr,
                            "FAIL [%s] lse mismatch b=%d h=%d r=%d got=%g want=%g err=%g\n",
                            spec.name, b, h, r, got_lse, want_lse, lerr);
                        std::exit(1);
                    }
                }
            }
        }
    }

    std::printf(
        "PASS %-30s (graph=%d, seq_q=%d, seq_k=%d, num_k_blk=%d): max_out_err=%.5f max_lse_err=%.6f\n",
        spec.name, test_cuda_graph ? 1 : 0, spec.seq_q, spec.seq_k, num_k_blk,
        max_out_err, max_lse_err);
}

}  // namespace

int main() {
    const CaseSpec cases[] = {
        // 1. Empty approx set (all pooled entries exact -> 0 unselected blocks).
        {"empty_all_exact", 1, 2, 128, 16384, 0, 4, 2, 0, mask_all_exact},
        // 2. Exact audit reproducer: 16384 keys, 256 k-blocks, 128 pooled tiles, last tile=0 (2 blocks).
        {"partial_2_entry_tail", 1, 2, 256, 16384, 0, 4, 2, 0, mask_partial_2_tail},
        // 3. Full 64-entry final batch (32 pooled tiles = 64 unselected blocks).
        {"full_64_entry_tail", 1, 2, 256, 16384, 0, 4, 2, 0, mask_full_64_tail},
        // 4. Two full 64-entry batches (128 unselected blocks).
        {"full_128_two_batches", 1, 2, 128, 16384, 0, 4, 2, 0, mask_full_128_tail},
        // 5. Multi-batch + partial tail (64 + 2 = 66 unselected blocks).
        {"multi_batch_64_plus_2", 1, 2, 128, 16384, 0, 4, 2, 0, mask_66_multi_tail},
        // 6. Non-multiple seq_k & kt >= k_tiles tail (seq_k=130 -> 3 k-blocks, k_tiles=1, tile_k_blocks=2).
        {"non_multiple_k_tail", 1, 2, 128, 130, 0, 4, 2, 1, mask_all_exact},
        // 7. Non-multiple seq_q + split_q_tiles (tile_q_blocks=1) + q_start_row > 0 + asymmetric masks.
        {"split_q_ragged_qstart", 2, 2, 197, 419, 37, 1, 2, 0, mask_split_q_asymmetric},
        // 8. All approx (exact LSE = -INFINITY, all blocks merged via approx).
        {"all_approx_neg_inf_lse", 1, 2, 131, 4160, 0, 4, 2, 0, mask_all_approx},
    };

    for (const auto& c : cases) {
        run_case(c, false);
    }
    // Verify CUDA Graph capture & replay on partial-tail and full-64-tail cases.
    run_case(cases[1], true);
    run_case(cases[2], true);

    std::printf("ALL sol_approx_merge_pooled_tc_kernel sync/parity/graph tests PASSED!\n");
    return 0;
}
