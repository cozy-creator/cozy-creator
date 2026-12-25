// SPDX-License-Identifier: Apache-2.0
// The launch of a CUTLASS product, which may start before the previous kernel has ended whatever kernel that was (`cr-522`).
//
// That needs every warp to wait: for the previous kernel, or for data loaded by a warp that waited. Read in CUTLASS 4.9.0:
//   - sm_90 (wgmma) and sm_120 (mma.sync): so it is. The loading warps wait first, the others read scales and bias only
//     after the product of the data loaded.
//   - sm_100 and sm_103 (tcgen05, products in tensor memory): not so. The epilogue warps of `sm100_gemm_tma_warpspecialized.hpp`
//     wait only until tensor memory is allocated, then `begin()` reads row scales, column scales and bias (`cr-548`).
//     Products start there when the previous kernel has ended.
// On Windows they always do: the kernel right before them writes their parameters.
// The build reads the machine code: an `EarlyProduct` that never waits or uses tensor memory fails it.
#pragma once

#include <cutlass/device_kernel.h>

#ifndef STRASSEN_SM
#error "STRASSEN_SM (the card generation this library is built for) is not defined"
#endif

namespace strassen {

// The same kernel, under a name that tells the build it's launched early.
template <typename Kernel>
struct EarlyProduct : Kernel {};

#if (STRASSEN_SM == 90 || STRASSEN_SM >= 120) && !defined(_MSC_VER)
template <typename Kernel>
using Product = EarlyProduct<Kernel>;
#else
template <typename Kernel>
using Product = Kernel;
#endif

template <typename Product>
constexpr bool starts_early = false;
template <typename Kernel>
constexpr bool starts_early<EarlyProduct<Kernel>> = true;

template <typename Product>
cudaError_t launch_product(const typename Product::Params& params, cudaStream_t stream) {
    using Cluster = typename Product::ClusterShape;
    cudaLaunchAttribute attributes[2];
    attributes[0].id = cudaLaunchAttributeClusterDimension;
    attributes[0].val.clusterDim = {
        unsigned(cute::size<0>(Cluster{})), unsigned(cute::size<1>(Cluster{})), 1};
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{Product::get_grid_shape(params),
                              Product::get_block_shape(),
                              size_t(Product::SharedStorageSize),
                              stream,
                              attributes,
                              starts_early<Product> ? 2 : 1};
    return cudaLaunchKernelEx(&config, cutlass::device_kernel<Product>, params);
}

}  // namespace strassen
