include(GoogleTest)

# All tests use Google Test and are registered via this helper.
#
# Usage:
#   tiegcm_add_gtest(<target> <source>... LIBS <link-lib>...
#                    [MAIN <custom-main-source>] [MPI_NP <n>] [LABELS <label>...])
# - Links GTest::gtest_main by default (for non-MPI tests).
# - Pass MAIN mpi_main.cc for MPI tests: calls MPI_Init after InitGoogleTest so
#   every rank runs the full test list (collective operations cannot occur on only
#   a subset of ranks).
# - MPI_NP registers an additional ctest entry that launches n processes via
#   mpirun. gtest_discover_tests only launches the binary directly with np=1, so
#   any test relying on real multi-process communication must use this entry
#   (e.g., diagnostic halo exchange ExchangeHalo3d: at np=1 all four guards are
#   false, making the whole call a no-op).
# - Constants, reference data lookup, and NetCDF utilities live in test_data.{h,cc};
#   targets using them compile test_data.cc alongside. Tests skip with GTEST_SKIP
#   when data files are missing.
#
# Example:
#   tiegcm_add_gtest(tiegcm_test_potential test_potential.cc
#                    LIBS tiegcm::electrodynamics)
function(tiegcm_add_gtest name)
  cmake_parse_arguments(ARG "" "" "LIBS;MAIN;MPI_NP;LABELS" ${ARGN})
  add_executable(${name} ${ARG_UNPARSED_ARGUMENTS})
  if(ARG_MAIN)
    target_sources(${name} PRIVATE ${ARG_MAIN})
  else()
    target_link_libraries(${name} PRIVATE GTest::gtest_main)
  endif()
  target_link_libraries(${name} PRIVATE GTest::gtest ${ARG_LIBS})
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(${name} PRIVATE
    TIEGCM_DEFAULT_TEST_CONFIG="${CMAKE_SOURCE_DIR}/../runs/oneday/tiegcm_1day.json"
    TIEGCM_DEFAULT_WEIMER_COEFFS="$ENV{HOME}/data/TIEGCM-Data/wei05sc.nc"
    TIEGCM_DEFAULT_IGRF_COEFFS="${TIEGCM_IGRF_COEFFS_FILE}"
    TIEGCM_TESTS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    TIEGCM_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/scratch")
  if(EXISTS "${CMAKE_SOURCE_DIR}/../runs/oneday")
    set(_tiegcm_test_workdir "${CMAKE_SOURCE_DIR}/..")
  else()
    set(_tiegcm_test_workdir "${CMAKE_SOURCE_DIR}")
  endif()
  # History/source file paths in config.json are relative to the repo root
  # (matching the working directory of legacy check_* runs).
  # FIXTURES_SETUP/REQUIRED ensures the np=1 batch finishes first: some tests
  # write global reduction values under np=1 into scratch as reference and read
  # them back under np>1; without this ordering under ctest -j, stale references
  # from a previous run would be read. A side effect is that when np=1 fails,
  # np>1 is skipped—parallel comparison is meaningless if the serial baseline is
  # already wrong.
  # Note: WORKING_DIRECTORY is a single-value option of gtest_discover_tests and
  # must not be placed inside PROPERTIES, or cmake_parse_arguments will strip it
  # from PROPERTIES.
  #
  # LABELS splits a test out of the default round: use `ctest -LE slow` for
  # daily runs, or `ctest -L slow` for full/nightly runs on the same binaries.
  # Currently tagged with this is the single-step comparison against Fortran
  # (reads several hundred MB of reference history; under -O2 the two entries
  # take 7.3 s and 12.1 s vs. 34.2 s wall clock for the full suite). WP6's
  # 2880-step full-day comparison follows the same pattern with `integration`—see
  # doc 20 §7 "Full-day tests must be isolated from the default suite".
  set(tiegcm_test_properties FIXTURES_SETUP ${name}_serial)
  if(ARG_LABELS)
    list(APPEND tiegcm_test_properties LABELS "${ARG_LABELS}")
  endif()
  # CMake's Ninja generator escapes spaces but not parentheses in POST_BUILD
  # gtest_discover_tests commands, breaking `/bin/sh` when the build directory
  # contains `(...)` (e.g. VS Code CMake Tools' `Conda (cpp23)-Debug`).
  if(CMAKE_BINARY_DIR MATCHES "[()]")
    set(_tiegcm_discovery_mode DISCOVERY_MODE PRE_TEST)
  else()
    set(_tiegcm_discovery_mode)
  endif()
  gtest_discover_tests(${name}
    ${_tiegcm_discovery_mode}
    WORKING_DIRECTORY "${_tiegcm_test_workdir}"
    PROPERTIES ${tiegcm_test_properties})
  if(ARG_MPI_NP)
    add_test(NAME ${name}_np${ARG_MPI_NP}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
                     ${ARG_MPI_NP} $<TARGET_FILE:${name}>)
    set_tests_properties(${name}_np${ARG_MPI_NP} PROPERTIES
      WORKING_DIRECTORY "${_tiegcm_test_workdir}"
      FIXTURES_REQUIRED ${name}_serial)
    if(ARG_LABELS)
      # The np>1 entry is paired with its own serial test: leaving the serial
      # test in the default round while splitting out only mpirun would break
      # selection. Both must stay together.
      set_property(TEST ${name}_np${ARG_MPI_NP} APPEND PROPERTY LABELS
        "${ARG_LABELS}")
    endif()
  endif()
endfunction()

tiegcm_add_gtest(tiegcm_test_smoke test_smoke.cc LIBS tiegcm::electrodynamics)

tiegcm_add_gtest(tiegcm_test_deps
  test_deps.cc
  LIBS MPI::MPI_CXX Eigen3::Eigen ${TIEGCM_JSONCPP} ${TIEGCM_NETCDF} MKL::MKL)

tiegcm_add_gtest(tiegcm_test_numerics test_numerics.cc LIBS tiegcm::numerics)
tiegcm_add_gtest(tiegcm_test_wind test_wind.cc LIBS tiegcm::dynamics)
tiegcm_add_gtest(tiegcm_test_ringfilter test_ringfilter.cc
  LIBS tiegcm::dynamics tiegcm::fortran_ringfilter)
# divrg + swdot + filter_w. The full-ring filter is injected, which in single-rank
# mode is RingFilterAllLatitudes itself, so this test does not require MPI;
# parallel consistency is covered by test_global_lons and end-to-end np=1 vs
# np=16 comparisons.
tiegcm_add_gtest(tiegcm_test_swdot test_swdot.cc
  LIBS tiegcm::dynamics tiegcm::fortran_divrg)

# Electrodynamics/numerical checks with no external data dependencies.
tiegcm_add_gtest(tiegcm_test_heelis test_heelis.cc LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_potential test_potential.cc
  LIBS tiegcm::electrodynamics)

# IGRF coefficient table: compares gb/gv rebuilt by C++ from official files
# coefficient-by-coefficient against the output of the hardcoded table in
# apex.F90::cofrm. Gate for IGRF generation updates (reference in cpp/fortran/cofrm_ref.F90).
tiegcm_add_gtest(tiegcm_test_igrf test_igrf.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_cofrm tiegcm::test_apexbackend)

# Electrodynamics tests using the shared test layer (one-day case grid / constants / NetCDF utilities).
# test_apex only uses its coefficient file lookup (repo-pinned IGRF coefficients).
# ApexFortranBackend (bind(C) transitional backend) lives here only: the
# production library tiegcm_electrodynamics excludes it and does not link Fortran
# apex. Test targets that use it link this library explicitly, keeping production
# binaries Fortran-free.
add_library(tiegcm_test_apexbackend STATIC apex_fortran_backend.cc)
add_library(tiegcm::test_apexbackend ALIAS tiegcm_test_apexbackend)
target_link_libraries(tiegcm_test_apexbackend PUBLIC tiegcm::electrodynamics
  tiegcm::fortran_apex)
target_compile_options(tiegcm_test_apexbackend PRIVATE -Wall -Wextra -Wpedantic)

# Same pattern for WeimerFortranBackend: production library no longer links
# Fortran weimer; this test backend lives only in test_weimer (§7 wei05sc unlink).
# Mock HIDRA peer (live MPI coupling test only, never linked into production).
add_executable(mock_hidra mock_hidra.cc)
target_link_libraries(mock_hidra PRIVATE MPI::MPI_CXX)
target_compile_options(mock_hidra PRIVATE -Wall -Wextra -Wpedantic)

add_library(tiegcm_test_weimerbackend STATIC weimer_fortran_backend.cc)
add_library(tiegcm::test_weimerbackend ALIAS tiegcm_test_weimerbackend)
target_link_libraries(tiegcm_test_weimerbackend PUBLIC tiegcm::electrodynamics
  tiegcm::fortran_weimer)
target_compile_options(tiegcm_test_weimerbackend PRIVATE -Wall -Wextra -Wpedantic)

tiegcm_add_gtest(tiegcm_test_apex test_apex.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_apex_unit
  tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_maggrid test_maggrid.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_maggeom test_maggeom.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_conductivity test_conductivity.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
# Per-latitude wiring of lamdas (ComputeIonDrag). Uses only the one-day magnetic
# field and a narrow-band State without MPI: lamdas only loops lon0:lon1, lat0:lat1
# and does not touch halos.
tiegcm_add_gtest(tiegcm_test_ion_drag test_ion_drag.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend ${TIEGCM_NETCDF})
# qinite, elden, and comp_n2d (WP3-3 / WP4-1). Synthetic column + analytical
# closed form, no source history or MPI needed: these subroutines only loop
# lon0:lon1, lat0:lat1, and comp_n2d only writes sources/sinks into MinorSpeciesData;
# communication and solving happen on the minor side.
tiegcm_add_gtest(tiegcm_test_chemistry test_chemistry.cc test_data.cc
  LIBS tiegcm::composition ${TIEGCM_NETCDF})
# Non-AMIE branch of aurora. Pins aurora_cons and aion with literals; on the 5°
# grid no ionization is added for |glat|<30°, while qteaur is written at every
# latitude. Needs heelis theta0/phid checks, so also links electrodynamics.
tiegcm_add_gtest(tiegcm_test_aurora test_aurora.cc
  LIBS tiegcm::composition tiegcm::electrodynamics)
# oplus (WP3-4a). Coarse-grid analytical configuration + closed-form expectations:
# index bounds of each of the six subroutines, folding relations of the two BCs,
# Shapiro and Δt rescaling with substep count, and tridiagonal solve/coefficient
# consistency. The eight magnetic-field numbers are filled with analytical
# constants, so apxparm/magdyn are unnecessary. Internally exchanges halos and
# periodic columns (mp_periodic_f2d in dvb, polar row in bdotu), so it uses MPI
# main; np=1 vs np=16 consistency is checked by GlobalSumsMatchTheSerialRun,
# while end-to-end remains in test_temperature.
tiegcm_add_gtest(tiegcm_test_oplus test_oplus.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::composition ${TIEGCM_NETCDF})
# minor (WP4-1). Same coarse-grid analytical configuration, checking the target
# slots of the four forcings (prod, loss, lbc C, ubc), exact clamping to 1e-12
# under zero forcing, linearity of solution wrt production, time-smoothing weights,
# and the two time-level/write-range invariants ("species reads itp, omega reads
# itc, writes only interior columns of itc"). Exchanges periodic columns and halos
# and runs full-ring longitude filtering, so it uses MPI main and registers both
# np=1 and np=16.
tiegcm_add_gtest(tiegcm_test_minor test_minor.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::composition ${TIEGCM_NETCDF})
# comp (WP5-2) 3x3 block-tridiagonal major-species solver. Checks the sweep itself
# (assembling the block coefficients into a dense matrix and re-solving with Eigen,
# testing both even and odd slot-swap counts), He ("solved but clamped back to
# pshelb at end of step"), two nominal inputs that are actually unread (top level
# of tn, xnmbar in parameter list), write bounds and time levels (He's whole-array
# clamping is the sole exception), non-negativity floor of 1e-9 instead of minor's
# 1e-12, both time-smoothing weights, and three calls to filter_o2o with order 1.
# Exchanges periodic columns and halos and runs full-ring longitude filtering, so
# it uses MPI main and registers both np=1 and np=16.
tiegcm_add_gtest(tiegcm_test_major test_major.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX Eigen3::Eigen tiegcm::composition
  ${TIEGCM_NETCDF})

# WP3-3/WP3-4a cost breakdown: measures "full neutral temperature step / qinite /
# elden / full oplus step" on the same source fields. Intentionally not registered
# as a ctest case—timings drift with machine load and assertions would be flaky.
# Manual run (from repo root):
#   ./cpp/build/tests/tiegcm_bench_step runs/oneday/tiegcm_1day.json
# The oplus section requires SampleOplusMagnetic from driver and magdyn assembly
# from mag_setup.h, so it links driver rather than composition alone.
add_executable(tiegcm_bench_step bench_step.cc)
target_link_libraries(tiegcm_bench_step PRIVATE MPI::MPI_CXX
                        tiegcm::driver tiegcm::composition tiegcm::io
                        tiegcm::test_apexbackend ${TIEGCM_NETCDF})
target_compile_options(tiegcm_bench_step PRIVATE -Wall -Wextra -Wpedantic)
# Arbitrary-rank-count benchmark for the dynamo chain (not in ctest):
#   mpirun -np 16 ./cpp/build-o2/tests/tiegcm_bench_dynamo runs/oneday/tiegcm_1day_dynamo24h.json
add_executable(tiegcm_bench_dynamo bench_dynamo.cc)
target_link_libraries(tiegcm_bench_dynamo PRIVATE MPI::MPI_CXX
                        tiegcm::driver tiegcm::io tiegcm::test_apexbackend
                        ${TIEGCM_NETCDF})
target_compile_options(tiegcm_bench_dynamo PRIVATE -Wall -Wextra -Wpedantic)
tiegcm_add_gtest(tiegcm_test_weimer test_weimer.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_weimerbackend)
tiegcm_add_gtest(tiegcm_test_stencils test_stencils.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_stencils)
tiegcm_add_gtest(tiegcm_test_integrals test_integrals.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_integrals)
tiegcm_add_gtest(tiegcm_test_efield test_efield.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_efield)
tiegcm_add_gtest(tiegcm_test_pthreed test_pthreed.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_efield)
tiegcm_add_gtest(tiegcm_test_pdynamo test_pdynamo.cc test_data.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_current test_current.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_magpres test_magpres.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_regrid test_regrid.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_dynamo_coupling test_dynamo_coupling.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_forcing test_forcing.cc test_data.cc
  LIBS tiegcm::forcing tiegcm::core)
tiegcm_add_gtest(tiegcm_test_amie test_amie.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_import test_mage_import.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_oneway test_mage_oneway.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_handshake test_mage_handshake.cc
  MAIN mpi_main.cc MPI_NP 3
  LIBS MPI::MPI_CXX tiegcm::parallel tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_laplacian test_laplacian.cc
  LIBS tiegcm::composition tiegcm::fortran_fft)
tiegcm_add_gtest(tiegcm_test_driver test_driver.cc test_data.cc
  MAIN mpi_main.cc
  LIBS MPI::MPI_CXX tiegcm::driver)

# Comparison tests requiring config.json and runs/oneday reference files.
tiegcm_add_gtest(tiegcm_test_grid test_grid.cc test_data.cc
  LIBS tiegcm::core ${TIEGCM_NETCDF})
# Physics section of Input. Uses only temporary JSON in ScratchDir; independent of reference data availability.
tiegcm_add_gtest(tiegcm_test_input test_input.cc test_data.cc
  LIBS tiegcm::core ${TIEGCM_NETCDF})
# Reading source fields. DisabledSwitchesSuppressTheirSourceVariables zeroes out
# the "entire block"—including halos and the other time level—and halo ownership
# is only non-trivial at np=16.
tiegcm_add_gtest(tiegcm_test_read test_read.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::io tiegcm::composition
  ${TIEGCM_NETCDF})
# Writing primary history. The np=16 run is required: the writer's gather
# (rank 0 collects the full ring while other ranks send their strips) is a no-op
# self-send at np=1, leaving the multi-rank path unexercised.
tiegcm_add_gtest(tiegcm_test_write test_write.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::io tiegcm::driver ${TIEGCM_NETCDF})
# Writing secondary history: registry, column-wise restatement of WN/TEC diagnostics,
# float32 and sentinel pass-through, and "do not define if known but unproduced".
# The np16 entry is likewise required: 2D (TEC) and layered packet gathering take
# distinct branches, neither of which executes at np=1.
tiegcm_add_gtest(tiegcm_test_secondary test_secondary.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::core tiegcm::io ${TIEGCM_NETCDF})
# Full-day 2880-step comparison: a complete run tagged integration, actually run
# only in -O2 builds (takes hours under -O0, and self-SKIPs without __OPTIMIZE__).
# The np=1 discovery entry also SKIPs—fixed at 16 ranks to match the Fortran
# baseline. Run: ctest --test-dir cpp/build-o2 -L integration
tiegcm_add_gtest(tiegcm_test_day test_day.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16 LABELS integration
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io ${TIEGCM_NETCDF}
       ${TIEGCM_JSONCPP})
tiegcm_add_gtest(tiegcm_test_temperature test_temperature.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io tiegcm::test_apexbackend
  ${TIEGCM_NETCDF})

# Diagnostic halo exchange. np=1 only verifies the guard is a no-op; actual data transfer only runs at np=16.
tiegcm_add_gtest(tiegcm_test_diag_halo test_diag_halo.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::parallel ${TIEGCM_NETCDF})

# Gathering and scattering full longitude rings (communication prerequisite for ringfilter).
# Both functions are no-ops at np=1; actual transfers are only exercised at np=16.
tiegcm_add_gtest(tiegcm_test_global_lons test_global_lons.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::parallel ${TIEGCM_NETCDF})

# Single-step comparison against Fortran (degraded E=0 configuration). Requires
# runs/oneday/ref1_sech_noE.nc; self-SKIPs if missing. Produced by runs/oneday/run_1step_noE.sh.
# Reads several hundred MB of reference history and is the most expensive test in
# the suite, hence tagged slow: use `ctest -LE slow` for inner-loop kernel work,
# and run unfiltered `ctest` before delivery.
tiegcm_add_gtest(tiegcm_test_fortran_reference test_fortran_reference.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16 LABELS slow
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io tiegcm::forcing
  tiegcm::test_apexbackend ${TIEGCM_NETCDF})
