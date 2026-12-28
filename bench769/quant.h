#pragma once
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
enum Part { kAll, kNoScales, kNoCodes, kRead, kEmpty };
void q_line(const void* x, const float* one, void* q, uint8_t* sc, int m, int k, bool wide, int part, int loop, int threads, cudaStream_t s);
void q_strip(const void* x, const float* one, void* q, uint8_t* sc, int m, int k, int warps, int rows, bool words, bool swiglu, cudaStream_t s);
