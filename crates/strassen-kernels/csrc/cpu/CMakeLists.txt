# The kernels a processor runs: upstream's own ggml-cpu for AVX2, unmodified, and a small bridge, in one library.
#
#   cmake -S csrc/cpu -B build/cpu -G Ninja -DSTRASSEN_LLAMA_CPP_DIR=<checkout at UPSTREAM-PINS.toml's commit>
#   cmake --build build/cpu && ctest --test-dir build/cpu
#
# On Windows with upstream's cmake/x64-windows-llvm.cmake as the toolchain file.
cmake_minimum_required(VERSION 3.27)
project(strassen_kernels_cpu LANGUAGES C CXX)

set(STRASSEN_LLAMA_CPP_DIR "" CACHE PATH "Path to the pinned ggml-org/llama.cpp checkout")
if(NOT EXISTS "${STRASSEN_LLAMA_CPP_DIR}/ggml/src/ggml-cpu/ggml-cpu.c")
    message(FATAL_ERROR "STRASSEN_LLAMA_CPP_DIR='${STRASSEN_LLAMA_CPP_DIR}' is not a llama.cpp checkout")
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

set(BUILD_SHARED_LIBS OFF)
set(GGML_NATIVE OFF)
set(GGML_OPENMP OFF)
set(GGML_CCACHE OFF)
foreach(_set SSE42 AVX AVX2 BMI2 FMA F16C)
    set(GGML_${_set} ON)
endforeach()
foreach(_part COMMON TESTS TOOLS EXAMPLES SERVER)
    set(LLAMA_BUILD_${_part} OFF)
endforeach()
add_subdirectory("${STRASSEN_LLAMA_CPP_DIR}" llama.cpp EXCLUDE_FROM_ALL)

add_library(strassen_kernels_cpu SHARED ggml_cpu_bridge.cpp)
target_link_libraries(strassen_kernels_cpu PRIVATE ggml-cpu ggml-base)
target_include_directories(strassen_kernels_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
if(NOT WIN32)
    target_link_options(strassen_kernels_cpu PRIVATE -static-libstdc++ -static-libgcc
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map" -Wl,--gc-sections -Wl,-z,defs -s)
endif()

enable_testing()
add_executable(exactness exactness.cpp)
target_link_libraries(exactness PRIVATE strassen_kernels_cpu ggml-base)
add_test(NAME exactness COMMAND exactness)
