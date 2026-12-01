add_library(tiegcm_driver STATIC
  history.cc
  loop.cc
  dynamics_step.cc
  temperature_step.cc
  run_model.cc
  dynamo_driver.cc
)
add_library(tiegcm::driver ALIAS tiegcm_driver)
target_include_directories(tiegcm_driver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tiegcm_driver PUBLIC
  tiegcm::core
  tiegcm::io
  tiegcm::forcing
  tiegcm::composition
  tiegcm::electrodynamics
  tiegcm::parallel
)
target_compile_options(tiegcm_driver PRIVATE -Wall -Wextra -Wpedantic)
