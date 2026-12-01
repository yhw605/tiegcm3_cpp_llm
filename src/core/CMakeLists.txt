add_library(tiegcm_core STATIC
  calendar.cc
  grid.cc
  input.cc
  state.cc
  surface.cc
)
add_library(tiegcm::core ALIAS tiegcm_core)
target_include_directories(tiegcm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_core PUBLIC ${TIEGCM_JSONCPP})
target_compile_options(tiegcm_core PRIVATE -Wall -Wextra -Wpedantic)
