include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

add_executable(test_allocator test_allocator.cpp)
target_link_libraries(test_allocator PRIVATE ascendkv_runtime GTest::gtest_main ascendkv_warnings)
gtest_discover_tests(test_allocator)

add_executable(test_residency_and_overlap test_residency_and_overlap.cpp)
target_link_libraries(test_residency_and_overlap PRIVATE ascendkv_runtime GTest::gtest_main ascendkv_warnings)
gtest_discover_tests(test_residency_and_overlap)

add_executable(test_tiling test_tiling.cpp)
target_link_libraries(test_tiling PRIVATE ascendkv_tiling GTest::gtest_main ascendkv_warnings)
gtest_discover_tests(test_tiling)
