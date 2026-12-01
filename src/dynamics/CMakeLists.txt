add_library(tiegcm_dynamics STATIC
  constants.cc
  workspace.cc
  addiag.cc
  cpktkm.cc
  advec.cc
  smooth.cc
  hdif.cc
  ringfilter.cc
  filter.cc
  swdot.cc
  temperature.cc
  wind.cc
)
add_library(tiegcm::dynamics ALIAS tiegcm_dynamics)
target_include_directories(tiegcm_dynamics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_dynamics PUBLIC tiegcm::core tiegcm::numerics)
target_compile_options(tiegcm_dynamics PRIVATE -Wall -Wextra -Wpedantic)
