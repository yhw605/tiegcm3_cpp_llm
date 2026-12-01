#ifndef TIEGCM_DYNAMICS_SWDOT_H_
#define TIEGCM_DYNAMICS_SWDOT_H_

#include "constants.h"
#include "filter.h"
#include "grid.h"
#include "state.h"

namespace tiegcm {

// divrg.F: compute horizontal divergence from un and vc = cos(phi)*vn, both at
// time_level (dynamics.F:114-115 passes itp, i.e., previous-step winds). un
// requires +/-2 longitude halos, and vc also requires +/-2 latitude halos—both
// guaranteed by the halo exchange after AddDiagnostics.
//
// w_divrg is column-major in (k, i) at slot (k-lev0) + nlev*(i-lon0), length
// nlev*(lon1-lon0+1). Only k = lev0..lev1-1 are written: the loop at divrg.F:53
// stops at lev1-1, excluding the bottom level. Periodic columns at the global
// west/east ends are zeroed directly at divrg.F:41-49.
void Divergence(const DerivedConstants& constants, const State& state,
                int time_level, int lev0, int lev1, int lon0, int lon1, int lat,
                int lon_max, double* w_divrg);

// swdot.F: compute omega and write into out->omega at output_level. Scans
// latitudes internally; for each latitude circle, runs divrg then recurses
// top-down:
//   w(lev1) = w_divrg(lev1-1)
//   w(k)    = expzmid*(expzmid*w(k+1) + dz*w_divrg(k)),  k = lev1-1..lev0
// Finally calls filter_w over the volume. Longitude halos are not written
// (matching Fortran).
//
// Fortran also calls mkdiag_WN here (swdot.F:62) for WN in history output.
// That belongs to the addfld output mechanism and is deferred to WP6 history
// writing; it is distinct from CalcWn below (see state.h:62).
void VerticalVelocity(const DerivedConstants& constants, const Grid& grid,
                      const State& state, int time_level, int output_level,
                      int lev0, int lev1, int lon0, int lon1, int lat0,
                      int lat1, const GlobalRingFilter& filter, State* out);

// calc_wn (advance.F:969): neutral vertical velocity required by dynamo:
// wn = 0.5*(omega_k + omega_{k+1})*scht_k, with bottom level lev1 set to 0.
// Called only when idynamo>0 (advance.F:637); unused in E=0 degraded configs.
void CalcWn(const State& state, int time_level, int lev0, int lev1, int lon0,
            int lon1, int lat0, int lat1, State* out);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_SWDOT_H_
