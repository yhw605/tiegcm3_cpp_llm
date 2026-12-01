add_library(tiegcm_composition STATIC
  solar_spectrum.cc
  chapman.cc
  qrj.cc
  qjoule.cc
  chemrates.cc
  qinite.cc
  aurora.cc
  saps.cc
  elden.cc
  qjion.cc
  settei.cc
  oplus.cc
  minor_species.cc
  comp_n2d.cc
  comp_n4s.cc
  comp_no.cc
  comp_ar.cc
  comp_o2o.cc
  major_species.cc
  qjnno.cc
  newton.cc
  global_filter.cc
  laplacian.cc
  neutral_step.cc
)
add_library(tiegcm::composition ALIAS tiegcm_composition)
target_include_directories(tiegcm_composition PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_composition PUBLIC
  tiegcm::dynamics tiegcm::parallel tiegcm::forcing ${TIEGCM_FFTW})
target_compile_options(tiegcm_composition PRIVATE -Wall -Wextra -Wpedantic)
