// Standalone test of the actual Class A kernels. From crates/strassen:
// nvcc -std=c++17 -arch=sm_89 -O3 -I csrc/attn tests/sol_attention.cu csrc/attn/{quant_prep,sol_route,attn_int8_sm80}.cu -o sol_attention
// compute-sanitizer --tool racecheck --error-exitcode 1 ./sol_attention
#include "common.cuh"
#include "strassen_attn.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strassen_attn;

static void check(int result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(static_cast<cudaError_t>(result)));
        std::exit(1);
    }
}

template<typename T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

static void route(int n, int repeats) {
    const int words = (n + 31) / 32;
    Buffer<__nv_bfloat16> q(2 * kHeadDim), k(n * kHeadDim);
    Buffer<float> thresholds(2);
    Buffer<int32_t> count(1), ids(n);
    Buffer<uint32_t> mask(words);
    std::vector<int> expected;
    std::vector<uint32_t> bits(words, 0);
    // The two query blocks see opposite integer scores. The routing mask is
    // their union, including the first three blocks due to the local window.
    const auto score = [](int i) { return (i * 37 % 101) - 50; };
    double sum = 0, sq = 0;
    for (int i = 0; i < 2*kHeadDim; ++i)
        q.ptr[i] = __float2bfloat16(i == 0 ? 1.f : i == kHeadDim ? -1.f : 0.f);
    for (int j = 0; j < n; ++j) {
        sum += score(j);
        sq += score(j) * score(j);
        for (int d = 0; d < kHeadDim; ++d)
            k.ptr[j*kHeadDim + d] = __float2bfloat16(d == 0 ? float(score(j)) : 0.f);
    }
    const double mean = sum / n;
    const double sd = std::sqrt(sq / n - mean * mean);
    for (int j = 0; j < n; ++j) {
        if (j < 3 || std::abs(score(j) - mean) > sd) {
            expected.push_back(j);
            bits[j/32] |= uint32_t{1} << (j%32);
        }
    }
    for (int iter = 0; iter < repeats; ++iter) {
        check(launch_sol_route(q.ptr,k.ptr,thresholds.ptr,count.ptr,ids.ptr,mask.ptr,
                               1,1,0,0,1,2,n,words,0,0,1.f,1.f,nullptr));
        check(cudaDeviceSynchronize());
        if (!(std::abs(thresholds.ptr[0] - (sd + mean)) < 0.001 &&
              std::abs(thresholds.ptr[1] - (sd - mean)) < 0.001) ||
            count.ptr[0] != static_cast<int>(expected.size()) ||
            !std::equal(expected.begin(), expected.end(), ids.ptr) ||
            !std::equal(bits.begin(), bits.end(), mask.ptr)) {
            std::fprintf(stderr,"route mismatch n=%d iteration=%d thresholds=%g,%g count=%d expected=%zu\n",
                         n,iter,thresholds.ptr[0],thresholds.ptr[1],count.ptr[0],expected.size());
            std::exit(1);
        }
    }
    std::printf("route n=%d repeats=%d thresholds, masks and %zu indices match CPU\n",n,repeats,expected.size());
}

static void check_pv(bool sparse) {
    constexpr int d = kHeadDim, n = 64;
    Buffer<__nv_bfloat16> q(n*d), k(n*d), v(n*d), out(n*d);
    for (int i = 0; i < n*d; ++i) {
        q.ptr[i] = k.ptr[i] = __float2bfloat16(0.f);
        v.ptr[i] = __float2bfloat16(i < d ? 128.f : 0.25f);
    }
    // Uniform attention over one exact tile. With INT8 PV all 63 small
    // values round to zero. BF16 PV would instead produce 2.24609375.
    const float scale = (128.f / 127.f) * 1.1f;
    const float expected = __bfloat162float(__float2bfloat16(std::round(128.f / scale)*scale/n));
    size_t bytes = 0;
    check(strassen_attn_sol_workspace_bytes(1,1,n,n,d,sparse,1,0,&bytes));
    Buffer<unsigned char> work(bytes);
    if (sparse) {
        check(strassen_attn_sol_bf16(q.ptr,k.ptr,v.ptr,out.ptr,nullptr,work.ptr,bytes,
                                    1,1,n,n,d,d,d,d,d,1.f,1.f,0,0,1,nullptr,nullptr,nullptr));
    } else {
        check(strassen_attn_int8_dense_bf16(q.ptr,k.ptr,v.ptr,out.ptr,nullptr,work.ptr,bytes,
                                           1,1,n,n,d,d,d,d,d,1.f,1,nullptr,nullptr,nullptr));
    }
    check(cudaDeviceSynchronize());
    for (int i = 0; i < n*d; ++i) {
        const float got = __bfloat162float(out.ptr[i]);
        if (got != expected) {
            std::fprintf(stderr, "PV sparse=%d i=%d actual=%g expected=%g\n",sparse,i,got,expected);
            std::exit(1);
        }
    }
    std::printf("%s INT8 PV matches reference %g\n",sparse ? "Sol" : "dense",expected);
}

int main(int argc, char**) {
    const int repeats = argc > 1 ? 1 : 64;
    for (int n : {7, 257, 1547, 4097}) route(n, repeats);
    check_pv(false);
    check_pv(true);
}
