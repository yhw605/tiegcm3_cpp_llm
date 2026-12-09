add_library(tiegcm_coupling STATIC regrid.cc)
add_library(tiegcm::coupling ALIAS tiegcm_coupling)
target_include_directories(tiegcm_coupling PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(tiegcm_coupling PRIVATE -Wall -Wextra -Wpedantic)
