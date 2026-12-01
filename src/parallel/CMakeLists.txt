add_library(tiegcm_parallel STATIC domain.cc halo.cc diag_halo.cc
  global_lons.cc global_gather.cc mage_handshake.cc hidra.cc)
add_library(tiegcm::parallel ALIAS tiegcm_parallel)
target_include_directories(tiegcm_parallel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_parallel PUBLIC tiegcm::core MPI::MPI_CXX)
target_compile_options(tiegcm_parallel PRIVATE -Wall -Wextra -Wpedantic)
