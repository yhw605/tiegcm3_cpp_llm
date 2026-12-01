# Notice of Derivative Work and Modification

This software is part of the NCAR TIE-GCM. Use is governed by the Open Source
Academic Research License Agreement contained in the file `LICENSE`
(equivalent to `tiegcmlicense.txt` in the upstream NCAR distribution).

## Upstream Origin

- Original software: NCAR Thermosphere-Ionosphere-Electrodynamics General
  Circulation Model (TIE-GCM) Version 3.0
- Copyright holder / Licensor: University Corporation for Atmospheric Research
  (UCAR) / National Center for Atmospheric Research (NCAR) / High Altitude
  Observatory (HAO)
- Original authors: Raymond G. Roble and colleagues (see upstream file headers
  and `CITATION.cff` in NCAR TIE-GCM)

## Summary of Modifications (2026-10 to 2026-12)

1. **Port to C++23 (`src/`, `tests/`, `CMakeLists.txt`)**:
   Translated the core TIE-GCM 3.0 dynamics, chemistry/composition, forcing,
   electrodynamics, parallel MPI halo/domain decomposition, and NetCDF history
   I/O modules from Fortran into C++23 (`tiegcm_cpp`).
2. **Algorithmic & Performance Refactoring**:
   Replaced the MUDPACK iterative potential solver with a distributed
   Schur-complement / block-tridiagonal / right-preconditioned GMRES solver,
   added shared-memory MPI halo windows (`MPI_Win_allocate_shared`), and added
   AVX2-vectorized math kernels.
3. **Retained Fortran Glue & Test References (`fortran/`)**:
   - Production binary still links two thin Fortran wrappers:
     `fortran/geopack_bind.F90` (`tiegcm_forcing`) and
     `fortran/esmf_single.F90` (`tiegcm_coupling`).
   - Remaining files in `fortran/` (`apex.F90`, `wei05sc_ref.F90`,
     `stencils_ref.F90`, `integrals_ref.F90`, `fft9.F`, etc.) are retained
     solely as reference backends for GoogleTest differential verification.
4. **External Data & Validation Scope**:
   Pins official IAGA IGRF-14 coefficients in `data/igrf/igrf14coeffs.txt`.
   Large forcing/boundary NetCDF files (`TIEGCM-Data`) and Weimer/AMIE input
   files are not redistributed in this repository.

## Development Disclosure

This derivative C++23 codebase was refactored through **multiple Large Language
Models (LLMs) working in relay** across design, translation, debugging,
differential testing against the original Fortran TIE-GCM 3.0 binary, and
performance optimization, with human supervision.
