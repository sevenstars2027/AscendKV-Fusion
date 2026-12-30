include(FetchContent)

FetchContent_Declare(
  googlebenchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.8.4
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark)

add_executable(bench_allocator bench_allocator.cpp)
target_link_libraries(bench_allocator PRIVATE ascendkv_runtime benchmark::benchmark ascendkv_warnings)

add_executable(bench_async_overlap bench_async_overlap.cpp)
target_link_libraries(bench_async_overlap PRIVATE ascendkv_runtime ascendkv_warnings)
