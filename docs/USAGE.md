# TIEGCM-CPP User & Configuration Guide

*中文版：[USAGE_zh.md](USAGE_zh.md)*

This guide covers building, running, testing, and configuring `tiegcm_cpp` from a standalone checkout of this repository.

---

## 1. Dependencies & Building

### Required Toolchain & Libraries

- C++23 compiler (tested with GCC in conda environment `cpp23`)
- Fortran compiler (`gfortran`, used by `fortran/geopack_bind.F90`, `fortran/esmf_single.F90`, and test-only reference targets)
- CMake >= 3.30, Ninja
- OpenMPI (or MPI with MPI-IO support), NetCDF-C (parallel MPI-IO)
- ESMF (`esmf.mod` and `libesmf_fullylinked`)
- Eigen3, Intel MKL (LP64 sequential + OpenMPI), FFTW3, JsonCpp, GoogleTest

> Note: `CMakeLists.txt` adds `-mavx2 -mno-fma -fno-math-errno` and `-flto=auto` when `CMAKE_BUILD_TYPE=RelWithDebInfo`. Remove `-mavx2` on hosts without AVX2.

### Build Commands

```bash
conda activate cpp23

# High-performance build (-O3, recommended for simulations & benchmarks)
cmake -G Ninja -S . -B build-o3 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG"
cmake --build build-o3 -j8

# Debug build (-g -O0, enables debug bounds checks)
cmake -G Ninja -S . -B build
cmake --build build -j8
```

---

## 2. Running `tiegcm_cpp`

```bash
export TIEGCM_DATA=/path/to/TIEGCM-Data   # defaults to ~/data/TIEGCM-Data
OMPI_MCA_osc=^ucx mpirun -np 16 --bind-to core ./build-o3/src/tiegcm_cpp <config.json>
```

- **MPI decomposition**: Configured via `mpi.ntask_lon * mpi.ntask_lat == np`. Omit `mpi` for single-process (`-np 1`) execution.
- **Data resolution**: Relative paths starting with `data/...` resolve under `$TIEGCM_DATA` (fallback `~/data/TIEGCM-Data`).
- **Phase timing**: Set `TIEGCM_PHASE_TIMING=1` to print per-rank average timings on exit.

---

## 3. JSON Configuration Schema (`tiegcm::Input::Load`)

`Input::Load` (`src/core/input.cc`) enforces strict schema validation: unknown keys, missing required keys, type mismatches, and mutually exclusive options fail fast at startup.

### Top-Level Sections

| Key | Type | Required | Fortran Equivalent | Summary |
| --- | --- | --- | --- | --- |
| `label` | `string` | Yes | `LABEL` | Non-empty run identifier written to NetCDF metadata |
| `calendar` | `object` | Yes | `START_YEAR`, `START_DAY`, `CALENDAR_ADVANCE` | Start year, DOY, and calendar advance flag (`1` / `0`) |
| `grid` | `object` | Yes | `DLAT`, `DLON`, `DLEV`, `ZIBOT`, `ZITOP` | Resolution & log-pressure bounds (`dlat_deg == dlon_deg`, `glon1_deg = -180.0`) |
| `time` | `object` | Yes | `STEP`, `NSTEP_SUB` | Primary step in seconds and $O^+$ transport sub-steps |
| `source` | `object` | Yes | `SOURCE`, `SOURCE_START` | Startup NetCDF primary history file and `[day, h, m, s]` timestamp |
| `primary` | `object` | Yes | `OUTPUT`, `PRISTART`, `PRISTOP`, `PRIHIST`, `MXHIST_PRIM` | Primary history output schedule (single window or array of windows) |
| `secondary` | `object` | Yes | `SECOUT`, `SECSTART`, `SECSTOP`, `SECHIST`, `SECFLDS`, `SECH_NBYTE` | Secondary diagnostic schedule, `sech_nbyte` (`4` or `8`), and field list |
| `boundary` | `object` | Yes | `GSWM_*`, `SABER_NCFILE`, `TIDI_NCFILE`, `CTMT_NCFILE`, `BGRDDATA_NCFILE` | Lower-boundary tides/background files (`{}` allowed when disabled) |
| `forcing` | `object` | Yes | `POTENTIAL_MODEL`, `F107*`, `POWER*`, `CTPOTEN*`, `KP*`, `B*IMF*`, `SW*`, `GPI_NCFILE`, `IMF_NCFILE`, `SEE_NCFILE`, `AMIENH/S`, `JOULEFAC` | High-latitude potential, solar EUV, geomagnetic, IMF, and AMIE forcing |
| `physics` | `object` | No | `DYNAMO`, `AURORA`, `CALC_HELIUM`, `CURRENT_PG`, `CURRENT_KQ`, `SAPS`, `ECLIPSE`, `ENFORCE_N2`, etc. | Physical process toggles (defaults match standard TIE-GCM if omitted) |
| `ionosphere` | `object` | No | `COLFAC`, `OPDIFF*`, `OPFLOOR`/`OPRATE`/`OPLEV`/`OPLATWIDTH`, `ET`, `ELECTRON_HEATING`, `TE_CAP`, `TI_CAP` | Ionosphere / $O^+$ transport & thermal solver tuning |
| `magnetic` | `object` | No | — | Optional `igrf_coeffs` file path (defaults to `data/igrf/igrf14coeffs.txt`) |
| `mpi` | `object` | No | `NTASK_LAT`, `NTASK_LON` | 2D geographic MPI domain decomposition |
| `nudge` | `object` | No | `NUDGE_*` | Lower-boundary or 4D volume nudging configuration |
| `tide`, `tide2`, `tide3m3` | `array` | No | `TIDE`, `TIDE2`, `TIDE3M3` | Hough-mode tidal forcing (`tide3m3` rejects positive values like Fortran) |
| `eddy_dif` | `int` | No | `EDDY_DIF` | Seasonal eddy diffusion toggle (`>0` enables DOY-dependent profile) |
| `duff` | `bool` | No | `DUFF` | Temperature-dependent $N(^2D)+O_2$ reaction rate (Duff et al., 2003) |
| `hpss_path` | `string` | No | `HPSS_PATH` | Optional HPSS dispose script generation directory |

### Standard Grid Presets

| Preset | `dlat_deg` / `dlon_deg` | `dlev` | `zibot`..`zitop` | `nres_grid` | Grid (`lev × lat × lon`) | Approx. Top | Recommended `step_seconds` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **5° Standard** | `5.0` | `0.5` | `-7..7` | `4` | `29 × 36 × 72` | ~500–600 km | `60` (`nstep_sub=10`) |
| **2.5° Standard** | `2.5` | `0.25` | `-7..7` | `5` | `57 × 72 × 144` | ~500–600 km | `30` (`nstep_sub=10`) |
| **2.5° High-Top** | `2.5` | `0.25` | `-7..11` | `5` | `73 × 72 × 144` | ~800–1000 km | `30` (`10–15` in extreme storms) |
| **1.25° Fine** | `1.25` | `0.125` | `-7..7` | `6` | `113 × 144 × 288` | ~500–600 km | `10–15` (`nstep_sub=10–20`) |

### High-Latitude Potential Models (`forcing.potential_model`)

- `HEELIS`: Empirical convection model (`power`, `ctpoten`, `by_imf`, or derived via `kp` / `gpi_ncfile`).
- `WEIMER` / `WEIMER05`: Weimer 2005 model (`by_imf`, `bz_imf`, `swvel`, `swden`, `wei05sc`, optional `bx_imf` / `imf_ncfile`; omit `power` to derive from `Bz` and `Swvel`, matching Fortran).
- `WEIMER01`: Weimer 2001 model (`weimer_ncfile`, IMF / AL indices; rejects `ctpoten`).
- `AMIE`: Assimilative Mapping of Ionospheric Electrodynamics (`amienh`, `amiesh`; providing AMIE files automatically selects `AMIE`).
- `NONE`: Zero prescribed high-latitude potential.

---

## 4. Testing

```bash
# List all CTest targets
ctest --test-dir build-o3 -N

# Run core unit + np=16 MPI tests (excludes external Fortran reference gates)
OMPI_MCA_osc=^ucx ctest --test-dir build-o3 -LE "slow|integration" --output-on-failure

# Run a targeted subset
OMPI_MCA_osc=^ucx ctest --test-dir build-o3 -R "Potential|Oplus|Weimer" --output-on-failure
```

Tests that require external `TIEGCM-Data` files or pre-generated Fortran reference NetCDF histories automatically call `GTEST_SKIP()` when those files are absent.
