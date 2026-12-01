add_library(tiegcm_forcing STATIC
  amie.cc climatology.cc eclipse.cc geopack.cc gpi.cc gswm.cc helium.cc
  hough.cc bgrddata.cc imf.cc
  mage_import.cc mage_oneway.cc
  lower_boundary.cc nudge.cc see.cc)
add_library(tiegcm::forcing ALIAS tiegcm_forcing)
target_include_directories(tiegcm_forcing PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_forcing PUBLIC tiegcm::core tiegcm::fortran_geopack ${TIEGCM_NETCDF})
target_compile_options(tiegcm_forcing PRIVATE -Wall -Wextra -Wpedantic)
# oneway 的 4×4 插值要和 Fortran matmul 逐位相同。默认 -ffp-contract=fast
# 会把乘加融掉，末位和 gfortran 的 matmul 差几个 ULP。
set_source_files_properties(mage_oneway.cc PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off")
