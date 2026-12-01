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
# Magnetic-latitude distribution in pthreed, 7-field partitioning in prep, and
# 3-field partitioning in potential all require MPI (matching Fortran's
# distributed pdynamo); LocalComm lives in parallel, so link it rather than MPI alone.
target_link_libraries(tiegcm_electrodynamics PUBLIC tiegcm::parallel MPI::MPI_CXX)
# Default IGRF coefficient file (TIEGCM_IGRF_COEFFS_FILE from top-level CMakeLists);
# overridable via magnetic.igrf_coeffs.
target_compile_definitions(tiegcm_electrodynamics PRIVATE
  TIEGCM_IGRF_COEFFS_DEFAULT="${TIEGCM_IGRF_COEFFS_FILE}")
target_compile_options(tiegcm_electrodynamics PRIVATE -Wall -Wextra -Wpedantic)
