// SPDX-License-Identifier: Apache-2.0
// C++20 concepts (`Float16Or32`, `QuantStorage`) and non-owning strided `TensorView<T, Rank>`
// for Strassen CUDA kernels (`crates/strassen-kernels/csrc/`).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define STRASSEN_HD __host__ __device__ __forceinline__
#else
#define STRASSEN_HD inline
#endif

namespace strassen {

template <typename T>
concept Float16Or32 =
    std::same_as<std::remove_cv_t<T>, __half> ||
    std::same_as<std::remove_cv_t<T>, __nv_bfloat16> ||
    std::same_as<std::remove_cv_t<T>, float>;

template <typename T>
concept QuantStorage =
    std::same_as<std::remove_cv_t<T>, int8_t> ||
    std::same_as<std::remove_cv_t<T>, uint8_t> ||
    std::same_as<std::remove_cv_t<T>, int32_t> ||
    std::same_as<std::remove_cv_t<T>, uint32_t>
#if defined(__CUDA_FP8_TYPES_EXIST__)
    || std::same_as<std::remove_cv_t<T>, __nv_fp8_e4m3>
    || std::same_as<std::remove_cv_t<T>, __nv_fp8_e5m2>
#endif
    ;

template <typename T>
concept TensorElement = Float16Or32<T> || QuantStorage<T>;

template <typename T, int Rank>
    requires (Rank >= 1)
struct TensorView {
    static constexpr int kRank = Rank;
    using value_type = T;

    T* ptr = nullptr;
    int64_t shape[Rank] = {};
    int64_t stride[Rank] = {};

    STRASSEN_HD constexpr TensorView() = default;

    STRASSEN_HD constexpr TensorView(
        T* p,
        const int64_t (&dims)[Rank],
        const int64_t (&strides)[Rank])
        : ptr(p) {
        for (int i = 0; i < Rank; ++i) {
            shape[i] = dims[i];
            stride[i] = strides[i];
        }
    }

    template <std::integral... Dims>
        requires (sizeof...(Dims) == Rank)
    STRASSEN_HD static constexpr TensorView contiguous(T* p, Dims... dims) {
        TensorView v;
        v.ptr = p;
        const int64_t d[Rank] = {static_cast<int64_t>(dims)...};
        int64_t s = 1;
        for (int i = Rank - 1; i >= 0; --i) {
            v.shape[i] = d[i];
            v.stride[i] = s;
            s *= d[i];
        }
        return v;
    }

    template <std::integral... Idx>
        requires (sizeof...(Idx) == Rank)
    STRASSEN_HD constexpr int64_t offset(Idx... idx) const {
        const int64_t coords[Rank] = {static_cast<int64_t>(idx)...};
        int64_t off = 0;
        for (int i = 0; i < Rank; ++i) {
            off += coords[i] * stride[i];
        }
        return off;
    }

    template <std::integral... Idx>
        requires (sizeof...(Idx) == Rank)
    STRASSEN_HD constexpr bool in_bounds(Idx... idx) const {
        const int64_t coords[Rank] = {static_cast<int64_t>(idx)...};
        for (int i = 0; i < Rank; ++i) {
            if (coords[i] < 0 || coords[i] >= shape[i]) {
                return false;
            }
        }
        return true;
    }

    template <std::integral... Idx>
        requires (sizeof...(Idx) == Rank)
    STRASSEN_HD constexpr T& operator()(Idx... idx) const {
        return ptr[offset(idx...)];
    }

    STRASSEN_HD constexpr T* data() const { return ptr; }
    STRASSEN_HD constexpr int64_t dim(int axis) const { return shape[axis]; }
    STRASSEN_HD constexpr int64_t step(int axis) const { return stride[axis]; }

    STRASSEN_HD constexpr int64_t numel() const {
        int64_t total = 1;
        for (int i = 0; i < Rank; ++i) {
            total *= shape[i];
        }
        return total;
    }

    STRASSEN_HD constexpr TensorView<const std::remove_const_t<T>, Rank> as_const() const {
        return TensorView<const std::remove_const_t<T>, Rank>(ptr, shape, stride);
    }
};

}  // namespace strassen
