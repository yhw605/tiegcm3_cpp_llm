add_library(tiegcm_electrodynamics STATIC
  heelis.cc
  igrf.cc
  apex.cc
  apex_math.cc
  mag_grid.cc
  mag_geometry.cc
  magfield.cc
  conductivity.cc
  ion_drag.cc
  ionvel.cc
  dyndiag.cc
  amie_fac.cc
  weimer.cc
  high_lat_potential.cc
  potential_solver.cc
  dynamo_coefficients.cc
  dynamo_integrals.cc
  dynamo_efield.cc
  dynamo_pthreed.cc
  dynamo.cc
  current_density.cc
  magpres.cc
  dynamo_inputs.cc
  dynamo_coupling.cc
)
add_library(tiegcm::electrodynamics ALIAS tiegcm_electrodynamics)
target_include_directories(tiegcm_electrodynamics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_electrodynamics PUBLIC tiegcm::core tiegcm::coupling tiegcm::numerics Eigen3::Eigen MKL::MKL ${TIEGCM_NETCDF})
# pthreed 的磁纬分发、prep 的七场分工、potential 的三场分工都要 MPI（与 Fortran 的
# 分布式 pdynamo 同口径）；LocalComm 住在 parallel，所以连它而不是只连 MPI。
target_link_libraries(tiegcm_electrodynamics PUBLIC tiegcm::parallel MPI::MPI_CXX)
# 默认 IGRF 系数文件（顶层 CMakeLists 的 TIEGCM_IGRF_COEFFS_FILE）。
# magnetic.igrf_coeffs 可覆盖它。
target_compile_definitions(tiegcm_electrodynamics PRIVATE
  TIEGCM_IGRF_COEFFS_DEFAULT="${TIEGCM_IGRF_COEFFS_FILE}")
target_compile_options(tiegcm_electrodynamics PRIVATE -Wall -Wextra -Wpedantic)
