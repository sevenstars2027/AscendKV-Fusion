# Host-side Tiling Library (compiles everywhere, including local Mock CI without CANN)
add_library(ascendkv_tiling STATIC
  fused_qk_norm_rope_kv_write/tiling.cpp
)
target_include_directories(ascendkv_tiling PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/fused_qk_norm_rope_kv_write
)
target_link_libraries(ascendkv_tiling
  PUBLIC ascendkv_contract
  PRIVATE ascendkv_warnings
)

# Device-side Ascend C compilation hook (enabled when CANN Toolkit is present on 910B host)
if(ASCENDKV_BUILD_KERNELS)
  if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
  else()
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
  message(STATUS "AscendKV-Fusion: CANN Toolkit home = ${ASCEND_HOME}")
  message(STATUS "AscendKV-Fusion: Ascend C kernel sources ready for ccec / bisheng build")
endif()
