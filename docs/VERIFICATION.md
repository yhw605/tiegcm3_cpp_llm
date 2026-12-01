# Verification Report: C++23 vs. Original Fortran TIE-GCM 3.0

*中文版：[VERIFICATION_zh.md](VERIFICATION_zh.md)*

This document summarizes differential verification and performance benchmarks between `tiegcm_cpp` (built with `cpp/build-o3`: GCC C++23, `-O3 -g -DNDEBUG -flto=auto -mavx2 -mno-fma -fno-math-errno`) and the reference NCAR TIE-GCM 3.0 Fortran binary (`tiegcm-oneapi:3.0` Docker image, Intel oneAPI) on a dual-socket Intel Xeon Gold 6226R Linux host.

> **Metric definitions**:
> - `rms/peak` = $\mathrm{RMS}(\text{C++} - \text{Fortran}) / \max|\text{Fortran}|$ over valid grid points ($|\cdot| < 10^{30}$, excluding the top-level sentinel `1e36`).
> - `max/peak` = $\max|\text{C++} - \text{Fortran}| / \max|\text{Fortran}|$.

---

## 1. Automated Test Suite (`ctest --test-dir build-o3`)

| Suite / Filter | Scope | Result | Notes |
| --- | --- | --- | --- |
| Core unit & `np=16` MPI tests (`-LE "slow\|integration"`) | Numerics, grids, I/O, halo exchange, electrodynamics, chemistry, dynamics, forcing | **424 / 424 passed** | 8 condition-gated skips: 6 `HistoryFixture.*` (external `tiegcm_1day.json` outputs absent), `RemixHandshake` (no live peer), `FieldBounds.DebugBuildAbortsOnOutOfRangeIndex` (`-DNDEBUG`) |
| Fortran 1-step reference gates (`-L slow`) | `noE`, 129-var diagnostics, `nbyte=8` bitwise, `aurora`, `helium`, `tide`, `eddy_dif`, `bgrddata`, `see`, `dynamo`, `current_pg`, `orig` nonzero potential, `np=16` | **13 / 13 passed** | Compares step-1 secondary histories against Fortran outputs |

---

## 2. Multi-Condition 1-Step Differential Checks (`2.5° × 2.5° × 0.25`, `zitop=7`, `np=16`)

Tested against Fortran secondary history outputs (`verify_sech_*.nc`, float32):

| Condition | Forcing / Scenario | Prognostic Neutrals & Ions (`TN, UN, VN, O1, O2, NE, Z`) `max/peak` | `POTEN` `max/peak` (`maxdiff`) | Notes |
| --- | --- | --- | --- | --- |
| `condB` | High solar activity ($F_{10.7}=200$, DOY 81, Heelis + Dynamo) | `0.00e+00` (`NE 1.07e-10`) | `7.92e-03` (`132.7 V`) | Exact float32 match on prognostics |
| `condC` | Winter solstice / year-end (DOY 356, $F_{10.7}=70$) | `0.00e+00` (`NE 5.36e-11`) | `4.93e-03` (`82.62 V`) | Exact float32 match on prognostics |
| `condD` | Disturbed geomagnetic ($K_p=6$, $B_z=-10\text{ nT}$) | `0.00e+00` (`NE 1.07e-10`) | `2.95e-03` (`221.1 V`) | Exact float32 match on prognostics |
| `condE` | Quiet northward IMF ($K_p=1$, DOY 173, $B_z=+5\text{ nT}$) | `0.00e+00` | `4.46e-03` (`76.70 V`) | Exact float32 match on prognostics |
| `amie04` | Real storm AMIE (`NOV09_2004_{NH,SH}.NC`, DOY 81 2004) | `0.00e+00` (`NE 4.29e-10`) | `3.35e-03` (`242.2 V`) | `TIEPOT/TIEEKV/TIEEFX = 0.00e+00`; `FWIND` interior `5.39e-15` (top level `k=nlevp1` only `3.06e-08`) |
| `amie2` | Synthetic 2-record AMIE | `0.00e+00` (`NE 2.14e-10`) | `2.20e-02` (`117.4 V`) | On 5.3 kV synthetic peak; `TIEPOT = 0.00e+00` |
| `Weimer05` | `WEIMER05` ($B_x=0, B_y=-2, B_z=-5, V_{sw}=450, N_{sw}=8$, `power` derived) | `TN 7.78e-08`, `NE 2.74e-07`, `UN 2.20e-06` | `3.65e-03` (`rms 1.24e-03`) | `ctpoten` matches to 10 digits (`101.49717051 kV`) |

> **Why `POTEN` differs by ~0.3%–0.8% at Step 1**: `tiegcm_cpp` solves the dynamo elliptic PDE with a direct distributed Schur-complement LU / right-preconditioned GMRES solver, whereas original Fortran TIE-GCM uses a fixed-iteration MUDPACK multigrid solver that stagnates around `~1e-3` relative residual.
>
> **Note on AMIE `POTG/EKVG/EFXG`**: In `verify_sech_amie04.nc`, Fortran leaves `POTG/EKVG/EFXG` as NetCDF fill (`9.969e36`) when `AURORA=0`, whereas `tiegcm_cpp` populates them whenever AMIE is active.

---

## 3. Multi-Step & 24-Hour End-to-End Comparisons (`2.5° × 2.5° × 0.25`, `zitop=7`, `np=16`)

### 3.1 24-Step Benchmarks (`bench24` & `Weimer05`)

| Case | C++ Timing | Fortran (`oneapi:3.0`) Timing | `TN` `rms/peak` | `O1` `rms/peak` | `NE` `rms/peak` | `POTEN` `rms/peak` (`max/peak`) |
| --- | --- | --- | --- | --- | --- | --- |
| `bench24` (Heelis + Dynamo + Aurora + Helium + CurrentPG) | Loop `6.4 s` (3× total wall `12.28–12.45 s` incl. ~5.9 s MPI/geom init) | Step `8.10 s` + I/O `1.10 s` (total `10.83 s`, `0.34 s/step`) | `2.89e-05` | `5.09e-06` | `1.05e-04` | `9.45e-04` (`4.39e-03`) |
| `Weimer05` (24 steps, Aurora + Helium + CurrentPG) | Loop `6.9 s` (total wall `12.96 s`) | Docker wall `54.20 s` | `1.42e-04` | `1.04e-05` | `2.54e-04` | `1.14e-03` (`2.63e-03`) |

### 3.2 6-Hour & 24-Hour Full-Physics (`tiegcm_1day_dynamo24h`: 2880 steps, Heelis + Dynamo + Aurora + Helium + CurrentPG)

Compared against Fortran `runs/oneday/prim_6h.nc` and `sech_3h.nc`:

- **Wall clock (24 h / 2880 steps)**: **`736.76 s`** (`loop 730.7 s`, `~0.254 s/step` excl. init; `0.256 s/step` incl. init).
- **6-hour run (720 steps)**: **`189.15 s`** total wall (`~0.263 s/step`).

| Elapsed Time | `TN` `rms/peak` (`max`) | `O1` `rms/peak` | `O2` `rms/peak` | `Z` `rms/peak` | `UN` `rms/peak` | `VN` `rms/peak` | `NE` `rms/peak` | `POTEN` `rms/peak` (`max`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **6 h** | `1.16e-04` (`1.19e-03`) | `5.18e-05` | `2.41e-05` | `5.36e-05` | `9.12e-04` | `7.33e-04` | `7.78e-04` | `1.20e-03` (`5.05e-03`) |
| **12 h** | `1.20e-04` (`7.02e-04`) | `5.93e-05` | `3.50e-05` | `5.45e-05` | `8.78e-04` | `7.40e-04` | `1.27e-03` | `1.22e-03` (`5.05e-03`) |
| **18 h** | `1.39e-04` (`1.02e-03`) | `7.34e-05` | `4.41e-05` | `5.74e-05` | `9.19e-04` | `7.49e-04` | `1.57e-03` | `1.53e-03` (`6.35e-03`) |
| **24 h** | `1.48e-04` (`6.84e-04`) | `6.52e-05` | `4.45e-05` | `6.45e-05` | `9.38e-04` | `6.61e-04` | `1.03e-03` | `3.26e-03` (`8.78e-03`) |

### 3.3 24-Hour AMIE 2004 Storm (`amie04`, 2880 steps, `np=16`)

Compared against Fortran `runs/oneday/prim_10d_amie04.nc` frame 1 (24 h):

- **Wall clock**: **`733.43 s`** (`loop 725.0 s`).
- **24 h accuracy** (after fixing `colath.F` critical colatitude handling in `src/electrodynamics/dynamo_coefficients.cc`):
  - `TN`: `rms/peak = 3.472e-04` (`max 2.223e-03`)
  - `O1`: `2.386e-04`, `O2`: `1.480e-04`, `Z`: `1.352e-04`
  - `UN`: `1.126e-03`, `VN`: `1.043e-03`
  - `NE`: `1.357e-03`, `OP`: `1.363e-03`, `TE`: `2.542e-03`, `TI`: `1.354e-03`
  - `POTEN`: `1.608e-03` (`max 3.543e-03`)

*(Prior to that fix, `amie04` diverged by `7.26e-02` on `POTEN` and `1.51e-02` on `TN` at 24 h.)*

---

## 4. Other Grid Resolutions & Configurations (C++ Stability & Timing)

| Grid | Configuration | Wall Clock (`loop`) | Verification Status |
| --- | --- | --- | --- |
| `5.0° × 5.0° × 0.5` (`29×36×72`, `zitop=7`) | `condB` 1-day (`1440` steps, `np=1`) | `190.14 s` (`186.9 s`) | Self-consistent vs prior baseline (`TN rms/peak = 2.443e-12`); no 5° Fortran binary built on host |
| `2.5° × 2.5° × 0.25` (`73×72×144`, `zitop=11` high-top) | 24 steps from `mareqx_f70.nc` (`np=16`) | `15.22 s` (`8.8 s`) | Stable C++ execution; no `zitop=11` Fortran image built on host |
| `1.25° × 1.25° × 0.125` (`113×144×288`, `zitop=7`) | `condB` 3-step smoke (`np=16`) | `58.37 s` (`16.7 s`) | Stable C++ execution; no `1.25°` Fortran image built on host |
| `0.625°` | — | Not run | Explicitly skipped due to host RAM limits |

---

## 5. Known Gaps & Untested Scope

To avoid overstating coverage, the following areas **have not** been re-verified end-to-end against Fortran in this release:
1. `Weimer01`, `SAPS`, `Eclipse`, `nudge` (4D/LBC nudging), and `MAGE/GAMERA/HIDRA` live coupled runs are covered by unit/single-step tests only, not 24 h Fortran vs. C++ runs.
2. `5°`, `2.5°/zitop=11`, and `1.25°` grids were tested for C++ numerical stability and internal consistency only (only the `2.5°/zitop=7` Fortran Docker binary is present on the test machine).
3. Multi-day (10-day) runs (`condC/D/E`) were previously compared on `2026-10-30` (`TN rms/peak 1.09e-4` to `8.47e-4` at day 10), before later SIMD/zero-copy optimizations; post-fix verification here covers through 24 hours.
4. `Debug` (`-O0`) full test suite was not re-run (all release checks ran on `build-o3`).
