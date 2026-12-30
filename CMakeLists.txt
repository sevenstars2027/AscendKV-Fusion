cmake_minimum_required(VERSION 3.20)
project(AscendKVFusion
  VERSION 0.1.0
  DESCRIPTION "Ascend C Fused Long-Context KV Operators & C++20 Tiered Async KV Runtime"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options
option(ASCENDKV_USE_MOCK_ACL "Build runtime against local Mock ACL backend (no NPU required)" ON)
option(ASCENDKV_BUILD_TESTS "Build C++ unit tests (GoogleTest)" ON)
option(ASCENDKV_BUILD_BENCHMARKS "Build C++ microbenchmarks (Google Benchmark)" ON)
option(ASCENDKV_BUILD_KERNELS "Build Ascend C kernels (requires CANN Toolkit on Ascend host)" OFF)
option(ASCENDKV_BUILD_PYTHON "Build PyBind11 Python extension module" OFF)

# Compiler warnings
add_library(ascendkv_warnings INTERFACE)
if(MSVC)
  target_compile_options(ascendkv_warnings INTERFACE /W4 /permissive-)
else()
  target_compile_options(ascendkv_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

# Header-only shared physical metadata contract
add_library(ascendkv_contract INTERFACE)
target_include_directories(ascendkv_contract INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# Module B: C++20 Tiered Async KV-Cache Runtime
add_subdirectory(runtime)

# Module A: Host Tiling Library (always built) + Ascend C Kernels (when ASCENDKV_BUILD_KERNELS=ON)
add_subdirectory(kernels)

# Module C: PyBind11 / PyTorch-NPU Bridge (opt-in)
if(ASCENDKV_BUILD_PYTHON)
  add_subdirectory(python/csrc)
endif()

# Unit Tests
if(ASCENDKV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()

# Google Benchmarks
if(ASCENDKV_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks/cpp)
endif()
