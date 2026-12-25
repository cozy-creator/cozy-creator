// Kernels for the tests in src/early_start.rs: three that may start early, and seven that must be caught.
// for sm in 90 120: nvcc -std=c++20 -O3 -arch=sm_$sm -c early_start.cu -o e.o && cuobjdump -sass e.o |
//   grep -E 'Function :|^ +/\*[0-9a-f]{4}\*/' | sed -E 's#[[:space:]]+/\* 0x.*##' > early_start.sm$sm.sass
#include <cstdio>

#include <cuda_runtime.h>

__global__ void waits_first(const float* x, float* y, int n) {
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
    if (threadIdx.x < n) y[threadIdx.x] = 2.0f * x[threadIdx.x];
}

__global__ void waits_after_a_branch(const float* x, float* y, int n) {
    float scale = 1.0f;
    for (int i = 0; i < n; ++i) scale = scale * 0.75f + static_cast<float>(threadIdx.x);
    if (threadIdx.x >= n) return;
    cudaGridDependencySynchronize();
    y[threadIdx.x] = scale * x[threadIdx.x];
}

__global__ void never_waits(const float* x, float* y) { y[threadIdx.x] = x[threadIdx.x]; }

__global__ void reads_first(const float* x, float* y) {
    const float v = x[threadIdx.x];
    cudaGridDependencySynchronize();
    y[threadIdx.x] = v;
}

__global__ void writes_first(float* y) {
    y[threadIdx.x] = 1.0f;
    cudaGridDependencySynchronize();
    y[threadIdx.x + 256] = 1.0f;
}

__global__ void waits_on_one_path(const float* x, float* y, int n) {
    if (n > 3) cudaGridDependencySynchronize();
    y[threadIdx.x] = x[threadIdx.x];
}

__global__ void does_nothing() {}

__global__ void only_complains() {
    printf("no code for this card\n");
    __trap();
}

__global__ void complains_and_writes(float* y) {
    printf("no code for this card\n");
    y[threadIdx.x] = 1.0f;
    __trap();
}

__global__ void counts_first(int* count, float* y) {
    atomicAdd(count, 1);
    cudaGridDependencySynchronize();
    y[threadIdx.x] = 1.0f;
}
