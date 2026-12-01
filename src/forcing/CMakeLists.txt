add_library(tiegcm_forcing STATIC
  amie.cc climatology.cc eclipse.cc geopack.cc gpi.cc gswm.cc helium.cc
  hough.cc bgrddata.cc imf.cc
  mage_import.cc mage_oneway.cc
  lower_boundary.cc nudge.cc see.cc)
add_library(tiegcm::forcing ALIAS tiegcm_forcing)
target_include_directories(tiegcm_forcing PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_forcing PUBLIC tiegcm::core tiegcm::fortran_geopack ${TIEGCM_NETCDF})
target_compile_options(tiegcm_forcing PRIVATE -Wall -Wextra -Wpedantic)
# oneway 4x4 interpolation must be bit-identical to Fortran matmul. The default
# -ffp-contract=fast fuses multiply-adds, differing by a few ULPs from gfortran matmul.
set_source_files_properties(mage_oneway.cc PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off")
