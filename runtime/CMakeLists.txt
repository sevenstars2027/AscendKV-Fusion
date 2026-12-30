set(RUNTIME_SOURCES
  src/tiered_allocator.cpp
  src/residency_manager.cpp
  src/async_scheduler.cpp
)

if(ASCENDKV_USE_MOCK_ACL)
  list(APPEND RUNTIME_SOURCES src/acl_backend_mock.cpp)
else()
  list(APPEND RUNTIME_SOURCES src/acl_backend_npu.cpp)
endif()

add_library(ascendkv_runtime STATIC ${RUNTIME_SOURCES})

target_link_libraries(ascendkv_runtime
  PUBLIC
    ascendkv_contract
  PRIVATE
    ascendkv_warnings
)

find_package(Threads REQUIRED)
target_link_libraries(ascendkv_runtime PUBLIC Threads::Threads)

if(ASCENDKV_USE_MOCK_ACL)
  target_compile_definitions(ascendkv_runtime PUBLIC ASCENDKV_USE_MOCK_ACL=1)
else()
  if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
  else()
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
  target_include_directories(ascendkv_runtime PRIVATE "${ASCEND_HOME}/include")
  target_link_directories(ascendkv_runtime PUBLIC "${ASCEND_HOME}/lib64")
  target_link_libraries(ascendkv_runtime PUBLIC ascendcl)
endif()
