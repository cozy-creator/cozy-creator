cmake_minimum_required(VERSION 3.27)

# Per-SM C-ABI CUDA sidecar build (`libstrassen_kernels_sm<SM>.so` / `strassen_kernels_sm<SM>.dll`).
# Zero Python/PyTorch/Triton dependencies; 4 precision/standard-isolated OBJECT libraries:
#   - sk_exact:    IEEE-754 exact custom kernels (C++20, NEVER compiled with --use_fast_math)
#   - sk_cudnn:    NVIDIA cudnn-frontend + lazy dlopen/LoadLibrary trampoline (C++20, zero DT_NEEDED libcudnn)
#   - sk_adapted:  Cozy-owned CUTLASS adapted kernels + comfy-kitchen shim (C++20)
#   - sk_upstream: Third-party upstream comfy-kitchen units only (C++17; ops/adaln.cu NEVER --use_fast_math)

set(STRASSEN_SM "89" CACHE STRING "Target NVIDIA SM architecture (80|86|89|90|100|103|120|121)")
string(REGEX REPLACE "^sm_?" "" STRASSEN_SM "${STRASSEN_SM}")
set(_supported_sms 80 86 89 90 100 103 120 121)
if(NOT STRASSEN_SM IN_LIST _supported_sms)
    message(FATAL_ERROR "Unsupported STRASSEN_SM='${STRASSEN_SM}' (expected: ${_supported_sms})")
endif()
if(STRASSEN_SM MATCHES "^(90|100|103|120|121)$")
    set(CMAKE_CUDA_ARCHITECTURES "${STRASSEN_SM}a-real" CACHE STRING "" FORCE)
else()
    set(CMAKE_CUDA_ARCHITECTURES "${STRASSEN_SM}-real" CACHE STRING "" FORCE)
endif()

set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
find_program(_ccache_exe ccache)
if(_ccache_exe AND NOT CMAKE_CUDA_COMPILER_LAUNCHER)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${_ccache_exe}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_ccache_exe}")
endif()

project(strassen_kernels LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CUTLASS_DIR "$ENV{CUTLASS_DIR}" CACHE PATH "Path to pinned NVIDIA/cutlass checkout")
if(NOT CUTLASS_DIR AND DEFINED ENV{CUTLASS})
    set(CUTLASS_DIR "$ENV{CUTLASS}")
endif()
set(COMFY_KITCHEN_DIR "$ENV{COMFY_KITCHEN_DIR}" CACHE PATH "Path to pinned Comfy-Org/comfy-kitchen checkout")
set(CUDNN_FRONTEND_DIR "$ENV{CUDNN_FRONTEND_DIR}" CACHE PATH "Path to pinned NVIDIA/cudnn-frontend checkout")
set(CUDNN_INCLUDE_DIR "$ENV{CUDNN_INCLUDE_DIR}" CACHE PATH "Optional path to cuDNN 9 headers (cudnn.h)")
option(STRASSEN_CHECK_SPILLS "Pass --ptxas-options=-v for register/spill diagnostics" ON)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CSRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
set(GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GEN_DIR}")
if(WIN32)
    set(STRASSEN_OS "windows")
else()
    set(STRASSEN_OS "linux")
endif()

# Resolve pinned upstream checkouts; FAIL HARD if any required repo or header is missing.
macro(sk_require_dep var sentinel)
    if(NOT ${var})
        foreach(_cand ${ARGN})
            if(EXISTS "${_cand}/${sentinel}")
                set(${var} "${_cand}")
                break()
            endif()
        endforeach()
    endif()
    if(NOT ${var} OR NOT EXISTS "${${var}}/${sentinel}")
        message(FATAL_ERROR "${var}='${${var}}' missing ${sentinel} (pass -D${var}=<path> from UPSTREAM-PINS.toml)")
    endif()
endmacro()

sk_require_dep(CUTLASS_DIR "include/cutlass/cutlass.h" "${REPO_ROOT}/third_party/cutlass" "/opt/cutlass" "/usr/local/include")
sk_require_dep(COMFY_KITCHEN_DIR "comfy_kitchen/backends/cuda/ops/na3d.cu" "${REPO_ROOT}/third_party/comfy-kitchen" "/tmp/comfy-kitchen-0244" "/opt/comfy-kitchen")
sk_require_dep(CUDNN_FRONTEND_DIR "include/cudnn_frontend.h" "${REPO_ROOT}/third_party/cudnn-frontend" "/opt/cudnn-frontend")
if(NOT CUDNN_INCLUDE_DIR)
    foreach(_cand "${REPO_ROOT}/third_party/cudnn-include" "/usr/local/cuda/include" "/usr/include/x86_64-linux-gnu" "/usr/include")
        if(EXISTS "${_cand}/cudnn.h")
            set(CUDNN_INCLUDE_DIR "${_cand}")
            break()
        endif()
    endforeach()
endif()

set(KITCHEN_CUDA "${COMFY_KITCHEN_DIR}/comfy_kitchen/backends/cuda")
set(_ck_sage_units sol_attn sol_attn_preprocess sol_attn_producer sol_attn_vtranspose
    sol_attn_route sol_attn_exact sol_attn_token quant_qk_int8 quant_v_int8 sage_attn_launcher)
set(_ck_required "${KITCHEN_CUDA}/ops/na3d.cu" "${KITCHEN_CUDA}/ops/adaln.cu"
    "${KITCHEN_CUDA}/ops/group_norm_pad3d.cu" "${KITCHEN_CUDA}/group_norm_config.h")
if(NOT STRASSEN_SM STREQUAL "103")
    foreach(_u ${_ck_sage_units})
        list(APPEND _ck_required "${KITCHEN_CUDA}/sage_attention/${_u}.cu")
    endforeach()
endif()
foreach(_req ${_ck_required})
    if(NOT EXISTS "${_req}")
        message(FATAL_ERROR "COMFY_KITCHEN_DIR='${COMFY_KITCHEN_DIR}' missing required upstream file: ${_req}")
    endif()
endforeach()

# Codegen: emit kernel_table.{hpp,cu} + required_symbols.cmake from kernels.toml.
find_program(CARGO_EXECUTABLE cargo REQUIRED)
file(GLOB_RECURSE _codegen_srcs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/codegen/src/*.rs")
add_custom_command(
    OUTPUT "${GEN_DIR}/kernel_table.hpp" "${GEN_DIR}/kernel_table.cu" "${GEN_DIR}/required_symbols.cmake"
    COMMAND "${CARGO_EXECUTABLE}" run --quiet
        --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/codegen/Cargo.toml"
        --target-dir "${CMAKE_CURRENT_BINARY_DIR}/codegen-target" --
        --spec "${CMAKE_CURRENT_SOURCE_DIR}/kernels.toml" --sm "${STRASSEN_SM}" --os "${STRASSEN_OS}" --out-dir "${GEN_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels.toml" "${CMAKE_CURRENT_SOURCE_DIR}/codegen/Cargo.toml" ${_codegen_srcs}
    COMMENT "[strassen-kernels] generating kernel_table.{hpp,cu} + required_symbols.cmake (sm${STRASSEN_SM}, ${STRASSEN_OS})"
    VERBATIM
)
add_custom_target(sk_codegen DEPENDS "${GEN_DIR}/kernel_table.hpp" "${GEN_DIR}/kernel_table.cu" "${GEN_DIR}/required_symbols.cmake")

function(sk_apply_common target std enforce_spills)
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
        CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
        CXX_STANDARD ${std} CXX_STANDARD_REQUIRED ON CUDA_STANDARD ${std} CUDA_STANDARD_REQUIRED ON)
    target_include_directories(${target} PRIVATE
        "${GEN_DIR}" "${CSRC_DIR}" "${CSRC_DIR}/include" "${CSRC_DIR}/ptx"
        "${CSRC_DIR}/custom" "${CSRC_DIR}/adapted" "${CUDAToolkit_INCLUDE_DIRS}")
    if(MSVC)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
            "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
            "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>")
    endif()
    if(STRASSEN_CHECK_SPILLS)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>")
        if(enforce_spills)
            set_property(TARGET ${target} PROPERTY RULE_LAUNCH_COMPILE
                "\"${CMAKE_COMMAND}\" \"-DSPILL_ALLOWANCES_CMAKE=${GEN_DIR}/required_symbols.cmake\" \"-DSPILL_ALLOWLIST_TXT=${REPO_ROOT}/scripts/ci/kernel-spill-allowlist.txt\" -P \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_ptxas_spills.cmake\" --")
        endif()
    endif()
    add_dependencies(${target} sk_codegen)
endfunction()

set(TABLE_DEFINES "")

# 1. sk_exact: IEEE-754 exact custom kernels (NEVER pass --use_fast_math)
set(EXACT_SOURCES "")
foreach(_u norm adaln rope residual activation sampling flash_attention window_attention
    conv1d conv2d conv3d resample elementwise layout flux2_vae dat2
    gemm_nvfp4 moe lora_bake qkv_norm_rope_quantize residual_rms_norm_adaln_quantize
    flash_attention_fp16acc attention_quantize block_sparse_select block_sparse_merge
    attention_int8_mma attention_int8_fp8_wgmma attention_fp8_tcgen05 quantize_activations)
    list(APPEND EXACT_SOURCES "${CSRC_DIR}/custom/${_u}.cu")
endforeach()
if(NOT STRASSEN_SM MATCHES "^(100|103)$")
    list(APPEND EXACT_SOURCES "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu")
    set_property(SOURCE "${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" APPEND PROPERTY COMPILE_DEFINITIONS STRASSEN_NVFP4_SM100_STUB)
endif()
if(STRASSEN_SM MATCHES "^(120|121)$")
    list(APPEND EXACT_SOURCES "${CSRC_DIR}/custom/svdquant.cu")
    list(APPEND TABLE_DEFINES HAVE_SVDQUANT)
endif()
if(NOT STRASSEN_SM STREQUAL "103")
    list(APPEND EXACT_SOURCES "${CSRC_DIR}/custom/gemm_w4a8_mma.cu")
    list(APPEND TABLE_DEFINES HAVE_GEMM_W4A8_MMA)
    set_property(SOURCE "${CSRC_DIR}/custom/attention_int8_mma.cu" APPEND PROPERTY COMPILE_DEFINITIONS STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL)
endif()
add_library(sk_exact OBJECT ${EXACT_SOURCES})
sk_apply_common(sk_exact 20 TRUE)
target_compile_options(sk_exact PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")

# 2. sk_cudnn: NVIDIA cudnn-frontend + lazy dlopen/LoadLibrary trampoline (C++20, zero DT_NEEDED libcudnn)
add_library(sk_cudnn OBJECT "${CSRC_DIR}/shims/cudnn_fe.cu" "${CSRC_DIR}/shims/cudnn_dlopen_trampoline.cpp")
sk_apply_common(sk_cudnn 20 TRUE)
target_compile_definitions(sk_cudnn PRIVATE CUDNN_FRONTEND_SKIP_JSON_LIB)
target_include_directories(sk_cudnn PRIVATE "${CSRC_DIR}/shims" "${CUDNN_FRONTEND_DIR}/include")
if(CUDNN_INCLUDE_DIR)
    target_include_directories(sk_cudnn PRIVATE "${CUDNN_INCLUDE_DIR}")
endif()

# 3. sk_adapted: Cozy-owned CUTLASS adapted kernels + conv3d_int8_mma + comfy_kitchen shim (C++20)
set(ADAPTED_SOURCES "")
set(_cutlass_incs "${CUTLASS_DIR}/include" "${CUTLASS_DIR}/tools/util/include")
set(_cutlass_opts --expt-relaxed-constexpr)
if(MSVC)
    list(APPEND _cutlass_opts "-Xcompiler=/Zc:preprocessor")
endif()
macro(sk_add_cutlass_unit src)
    list(APPEND ADAPTED_SOURCES "${src}")
    set_property(SOURCE "${src}" APPEND PROPERTY COMPILE_OPTIONS ${_cutlass_opts})
    set_property(SOURCE "${src}" APPEND PROPERTY COMPILE_DEFINITIONS ${ARGN})
    set_property(SOURCE "${src}" APPEND PROPERTY INCLUDE_DIRECTORIES ${_cutlass_incs})
endmacro()

if(NOT STRASSEN_SM STREQUAL "103")
    list(APPEND ADAPTED_SOURCES "${CSRC_DIR}/custom/conv3d_int8_mma.cu")
    set_property(SOURCE "${CSRC_DIR}/custom/conv3d_int8_mma.cu" APPEND PROPERTY COMPILE_OPTIONS --use_fast_math --expt-relaxed-constexpr)
    list(APPEND TABLE_DEFINES HAVE_CONV3D_INT8_MMA)
endif()
if(STRASSEN_SM MATCHES "^(100|103)$")
    sk_add_cutlass_unit("${CSRC_DIR}/custom/gemm_nvfp4_tcgen05.cu" STRASSEN_NVFP4_SM100_ENABLE CUTLASS_ENABLE_GDC_FOR_SM100)
endif()
if(STRASSEN_SM MATCHES "^(120|121)$")
    sk_add_cutlass_unit("${CSRC_DIR}/custom/gemm_fp8_gated_residual_tma.cu" CUTLASS_ENABLE_GDC_FOR_SM90 CUTLASS_ENABLE_GDC_FOR_SM100)
    list(APPEND TABLE_DEFINES HAVE_GEMM_FP8_GATED_RESIDUAL_TMA)
endif()
# Retain `csrc/adapted/gemm_int8_mma.cu` (full bias/ldo/out_half support) rather than swapping for comfy-kitchen's restricted INT8 GEMM.
if(NOT STRASSEN_SM STREQUAL "103")
    sk_add_cutlass_unit("${CSRC_DIR}/adapted/gemm_int8_mma.cu" COZY_MMA_SYNC CUTLASS_ENABLE_GDC_FOR_SM90 CUTLASS_ENABLE_GDC_FOR_SM100)
    list(APPEND TABLE_DEFINES HAVE_GEMM_INT8_MMA)
endif()
set(_cozy_family "")
if(STRASSEN_SM STREQUAL "90")
    set(_cozy_family "COZY_WGMMA")
elseif(STRASSEN_SM MATCHES "^(100|103)$")
    set(_cozy_family "COZY_TCGEN05")
elseif(STRASSEN_SM MATCHES "^(120|121)$")
    set(_cozy_family "COZY_MMA_SYNC")
endif()
if(NOT WIN32 AND STRASSEN_SM MATCHES "^(90|100)$")
    sk_add_cutlass_unit("${CSRC_DIR}/adapted/gemm_int8_tma.cu" ${_cozy_family} CUTLASS_ENABLE_GDC_FOR_SM90 CUTLASS_ENABLE_GDC_FOR_SM100)
    list(APPEND TABLE_DEFINES HAVE_GEMM_INT8_TMA)
endif()
if(_cozy_family)
    if(WIN32)
        set(_gemm_fp8 "${CSRC_DIR}/adapted/gemm_fp8_tma_windows.cu")
    else()
        set(_gemm_fp8 "${CSRC_DIR}/adapted/gemm_fp8_tma.cu")
    endif()
    sk_add_cutlass_unit("${_gemm_fp8}" ${_cozy_family} CUTLASS_ENABLE_GDC_FOR_SM90 CUTLASS_ENABLE_GDC_FOR_SM100)
    list(APPEND TABLE_DEFINES HAVE_GEMM_FP8_TMA)
endif()

# 4. sk_upstream: Third-party upstream comfy-kitchen units ONLY (C++17).
# AdaLN (`ops/adaln.cu`) is NEVER compiled with `--use_fast_math` (exact IEEE-754 precision, `cr-414`).
set(_ck_exact_opts -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda
    -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__
    -U__CUDA_NO_BFLOAT16_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__
    -U__CUDA_NO_BFLOAT162_OPERATORS__ -U__CUDA_NO_BFLOAT162_CONVERSIONS__)
if(MSVC)
    list(APPEND _ck_exact_opts "-Xcompiler=/Zc:preprocessor" "--diag-suppress=177")
endif()
set(_ck_fast_opts ${_ck_exact_opts} --use_fast_math)

# Omit 0-caller `cutlass_conv3d_fp16.cu` and `cutlass_gemm_int8.cu` (~30% compile time savings; `adapted/gemm_int8_mma.cu` is canonical).
set(_ck_exact_units "${KITCHEN_CUDA}/ops/adaln.cu")
set(_ck_fast_units "${KITCHEN_CUDA}/ops/na3d.cu" "${KITCHEN_CUDA}/ops/group_norm_pad3d.cu")
set(_ck_shim_defs STRASSEN_HAVE_COMFY_KITCHEN_NA3D STRASSEN_HAVE_COMFY_KITCHEN_ADALN
    STRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D)
list(APPEND TABLE_DEFINES HAVE_COMFY_KITCHEN_NA3D HAVE_COMFY_KITCHEN_ADALN
    HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D)
if(NOT STRASSEN_SM STREQUAL "103")
    foreach(_u ${_ck_sage_units})
        list(APPEND _ck_fast_units "${KITCHEN_CUDA}/sage_attention/${_u}.cu")
    endforeach()
    list(APPEND _ck_shim_defs STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL)
    list(APPEND TABLE_DEFINES HAVE_COMFY_KITCHEN_SAGE_SOL)
endif()
set(_ck_units ${_ck_exact_units} ${_ck_fast_units})
set_property(SOURCE ${_ck_exact_units} APPEND PROPERTY COMPILE_OPTIONS ${_ck_exact_opts})
set_property(SOURCE ${_ck_fast_units} APPEND PROPERTY COMPILE_OPTIONS ${_ck_fast_opts})
set_property(SOURCE ${_ck_units} APPEND PROPERTY INCLUDE_DIRECTORIES "${KITCHEN_CUDA}" "${KITCHEN_CUDA}/ops" "${KITCHEN_CUDA}/sage_attention")

list(APPEND ADAPTED_SOURCES "${CSRC_DIR}/shims/comfy_kitchen.cu")
set_property(SOURCE "${CSRC_DIR}/shims/comfy_kitchen.cu" APPEND PROPERTY COMPILE_DEFINITIONS ${_ck_shim_defs})
set_property(SOURCE "${CSRC_DIR}/shims/comfy_kitchen.cu" APPEND PROPERTY INCLUDE_DIRECTORIES "${KITCHEN_CUDA}")

add_library(sk_adapted OBJECT ${ADAPTED_SOURCES})
sk_apply_common(sk_adapted 20 TRUE)

add_library(sk_upstream OBJECT ${_ck_units})
sk_apply_common(sk_upstream 17 FALSE)

# 5. Final per-SM SHARED sidecar library + POST_BUILD verification
set(SIDECAR_TARGET "strassen_kernels_sm${STRASSEN_SM}")
add_library("${SIDECAR_TARGET}" SHARED "${GEN_DIR}/kernel_table.cu"
    $<TARGET_OBJECTS:sk_exact> $<TARGET_OBJECTS:sk_cudnn>
    $<TARGET_OBJECTS:sk_adapted> $<TARGET_OBJECTS:sk_upstream>)
sk_apply_common("${SIDECAR_TARGET}" 20 FALSE)
target_compile_definitions("${SIDECAR_TARGET}" PRIVATE ${TABLE_DEFINES})
if(UNIX AND NOT APPLE)
    target_link_options("${SIDECAR_TARGET}" PRIVATE -Wl,-Bsymbolic)
    target_link_libraries("${SIDECAR_TARGET}" PRIVATE ${CMAKE_DL_LIBS})
endif()

add_custom_command(TARGET "${SIDECAR_TARGET}" POST_BUILD
    COMMAND "${CMAKE_COMMAND}"
        "-DSIDECAR_PATH=$<TARGET_FILE:${SIDECAR_TARGET}>"
        "-DREQUIRED_SYMBOLS_CMAKE=${GEN_DIR}/required_symbols.cmake"
        "-DCSRC_DIR=${CSRC_DIR}" "-DSTRASSEN_SM=${STRASSEN_SM}" "-DSTRASSEN_OS=${STRASSEN_OS}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_sidecar.cmake"
    COMMENT "[strassen-kernels] verifying ${SIDECAR_TARGET} ABI, DT_NEEDED, PTX isolation, and required symbols"
    VERBATIM
)
