# Transition backend for apex. apex.F90 is a local copy maintained in this
# directory (taken verbatim from tiegcm/src/apex.F90 with only a magnetic
# coefficient injection hook added; see file header); original Fortran files
# under tiegcm/src are untouched. -fdefault-real-8 makes Fortran real 8 bytes,
# matching C++ double / real(c_double) for direct interop (like ifx -r8).
add_library(tiegcm_fortran_apex STATIC
  apex.F90
  apex_bind.F90
)
add_library(tiegcm::fortran_apex ALIAS tiegcm_fortran_apex)
set_target_properties(tiegcm_fortran_apex PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_apex PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# ESMF single-PET init wrapper: ESMF's C interface requires the whole grid on
# this PET, whereas the default VM splits the grid when np>1. When MPI is
# already initialized, the wrapper initializes ESMF with MPI_COMM_SELF (an
# independent single-PET environment per rank); see esmf_single.F90 for details.
find_package(MPI REQUIRED COMPONENTS Fortran)
find_path(TIEGCM_ESMF_MOD esmf.mod PATHS "$ENV{CONDA_PREFIX}/mod" REQUIRED)
find_library(TIEGCM_ESMF_F90LIB esmf_fullylinked REQUIRED)
add_library(tiegcm_fortran_esmf STATIC
  esmf_single.F90
)
add_library(tiegcm::fortran_esmf ALIAS tiegcm_fortran_esmf)
set_target_properties(tiegcm_fortran_esmf PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_esmf PRIVATE
  "${TIEGCM_ESMF_MOD}" "$ENV{CONDA_PREFIX}/include"
)
target_link_libraries(tiegcm_fortran_esmf PRIVATE
  MPI::MPI_Fortran "${TIEGCM_ESMF_F90LIB}"
)
# esmf.mod is compiled with default real(4)/default integer; the wrapper uses
# only integer and logical arguments and avoids -fdefault-real-8 to prevent
# interface kind mismatches.
target_compile_options(tiegcm_fortran_esmf PRIVATE
  -O2 -ffree-line-length-none
)

# cofrm reference implementation: exposes gb/gv interpolated from apex::cofrm's
# hardcoded IGRF table to C++. Shares the mod dir with fortran_apex
# (cofrm_ref.F90 uses apex). Linked only by test_igrf.
add_library(tiegcm_fortran_cofrm STATIC
  cofrm_ref.F90
)
add_library(tiegcm::fortran_cofrm ALIAS tiegcm_fortran_cofrm)
set_target_properties(tiegcm_fortran_cofrm PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_cofrm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_link_libraries(tiegcm_fortran_cofrm PRIVATE tiegcm_fortran_apex)
target_compile_options(tiegcm_fortran_cofrm PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# Weimer 2005 reference implementation: self-contained copy of the wei05sc.F
# compute core (TIEGCM module dependencies stripped); coefficients are injected
# via bind(C) from C++ (raw bytes read from NetCDF). Used to validate C++ port.
add_library(tiegcm_fortran_weimer STATIC
  wei05sc_ref.F90
)
add_library(tiegcm::fortran_weimer ALIAS tiegcm_fortran_weimer)
set_target_properties(tiegcm_fortran_weimer PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_weimer PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo stencil-assembly reference: self-contained copy of
# stencils/htrpex/cnmmod/edges/divide/stenmd + colath (module/MPI dependencies
# stripped), inputs injected via bind(C) from C++. Assembles only the finest
# grid cofum/c0rhs. Used to validate C++ 8i port.
add_library(tiegcm_fortran_stencils STATIC
  stencils_ref.F90
)
add_library(tiegcm::fortran_stencils ALIAS tiegcm_fortran_stencils)
set_target_properties(tiegcm_fortran_stencils PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_stencils PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo fieldline-integral reference: self-contained copy of
# fieldline_integrals + complete_integrals (module/MPI/ESMF dependencies
# stripped; MPI gathers/folding serialized as direct indexing), inputs injected
# via bind(C) from C++. Used to validate C++ 8i-3 port.
add_library(tiegcm_fortran_integrals STATIC
  integrals_ref.F90
)
add_library(tiegcm::fortran_integrals ALIAS tiegcm_fortran_integrals)
set_target_properties(tiegcm_fortran_integrals PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_integrals PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo electric-field reference: self-contained copy of pthreed 2D efield +
# pefield 3D efield (8i-5) and pthreed fieldline vertical interpolation (8i-6,
# reusing efield2d_core from efield_ref), with module/MPI/ESMF dependencies
# stripped (MPI halo/gather serialized as direct indexing) and inputs injected
# via bind(C) from C++. Used to validate C++ 8i-5/8i-6 ports.
add_library(tiegcm_fortran_efield STATIC
  efield_ref.F90
  pthreed_ref.F90
)
add_library(tiegcm::fortran_efield ALIAS tiegcm_fortran_efield)
set_target_properties(tiegcm_fortran_efield PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_efield PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# ringfilter reference implementation: self-contained copy of ringfilter.F
# (params_module/cons_module dependencies stripped; nlon/nlat/dlamda/
# nlat_filter/chunk_array injected via bind(C); array layout changed to
# level-fastest to match Field<3> fixed-latitude slices). Used to validate C++
# WP2a port.
add_library(tiegcm_fortran_ringfilter STATIC
  ringfilter_ref.F90
)
add_library(tiegcm::fortran_ringfilter ALIAS tiegcm_fortran_ringfilter)
set_target_properties(tiegcm_fortran_ringfilter PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_ringfilter PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# divrg reference implementation: self-contained copy of divrg.F
# (cons_module/params_module dependencies stripped; nlonp4, four difference
# coefficients, and racs(lat) injected via bind(C); un/vc/w changed to
# level-fastest assumed-size arrays to match Field fixed-time-level slices).
# Used to validate C++ WP2c port.
add_library(tiegcm_fortran_divrg STATIC
  divrg_ref.F90
)
add_library(tiegcm::fortran_divrg ALIAS tiegcm_fortran_divrg)
set_target_properties(tiegcm_fortran_divrg PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_divrg PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# ECMWF fft99 used by helium horizontal Laplacian (entry points fft999/set999).
# fft9.F is a copy of tiegcm/src/fft9.F with shutdown replaced by stop in SET999.
add_library(tiegcm_fortran_fft STATIC
  fft9.F
  fft_bind.F90
  laplacian_ref.F90
)
add_library(tiegcm::fortran_fft ALIAS tiegcm_fortran_fft)
set_target_properties(tiegcm_fortran_fft PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_fft PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)

# geopack and dates are original files in tiegcm/src compiled only under GAMERA;
# left untouched here with -DGAMERA added. oneway's geo-to-SM rotation and MJD
# conversion use these two rather than duplicating the IGRF tables in C++.
add_library(tiegcm_fortran_geopack STATIC
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/geopack.F"
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/dates.F"
  geopack_bind.F90
)
add_library(tiegcm::fortran_geopack ALIAS tiegcm_fortran_geopack)
set_target_properties(tiegcm_fortran_geopack PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_geopack PUBLIC
  "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_compile_options(tiegcm_fortran_geopack PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -DGAMERA
  -ffixed-line-length-none -ffree-line-length-none
)

# Bindings for apex unit differential tests: explicit-state entry points for
# feldg/dipapx/convrt/gd2cart/itrace/fndapx/intrp/adpl/gradxyzv/grapxyzv/
# gradlpv/basevec/gm2gc/q2g. Linked only into tests, never in production
# (production uses apex_math.{h,cc}).
add_library(tiegcm_fortran_apex_unit STATIC
  apex_unit_bind.F90
)
add_library(tiegcm::fortran_apex_unit ALIAS tiegcm_fortran_apex_unit)
set_target_properties(tiegcm_fortran_apex_unit PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_apex_unit PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_link_libraries(tiegcm_fortran_apex_unit PRIVATE tiegcm_fortran_apex)
target_compile_options(tiegcm_fortran_apex_unit PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)

# Bindings for tide/Hough unit differential tests: alfk/lfpt link the original
# tiegcm/src/sphpac.F (no module dependencies, compiles directly). bndry runs a
# full-chain single-step reference check. Linked into tests only.
add_library(tiegcm_fortran_tide_unit STATIC
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/sphpac.F"
  tide_unit_bind.F90
)
add_library(tiegcm::fortran_tide_unit ALIAS tiegcm_fortran_tide_unit)
set_target_properties(tiegcm_fortran_tide_unit PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_tide_unit PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)
