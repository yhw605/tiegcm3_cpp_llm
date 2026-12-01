add_library(tiegcm_io STATIC source.cc primary.cc secondary.cc history_meta.cc dispose.cc)
add_library(tiegcm::io ALIAS tiegcm_io)
target_include_directories(tiegcm_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_io PUBLIC tiegcm::parallel tiegcm::electrodynamics
                      ${TIEGCM_NETCDF})
target_compile_options(tiegcm_io PRIVATE -Wall -Wextra -Wpedantic)
