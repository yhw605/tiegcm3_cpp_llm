add_library(tiegcm_numerics STATIC tridiagonal.cc block_tridiagonal.cc interp.cc
  vmath.cc)
add_library(tiegcm::numerics ALIAS tiegcm_numerics)
target_include_directories(tiegcm_numerics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_numerics PUBLIC Eigen3::Eigen MKL::MKL mvec)
target_compile_options(tiegcm_numerics PRIVATE -Wall -Wextra -Wpedantic)
