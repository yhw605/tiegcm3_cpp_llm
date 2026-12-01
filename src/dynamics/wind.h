#ifndef TIEGCM_DYNAMICS_WIND_H_
#define TIEGCM_DYNAMICS_WIND_H_

#include <functional>

#include "constants.h"
#include "field.h"
#include "filter.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Ion drag. A null pointer means the term is 0. ui/vi and lxx etc. are 3D fields on the geographic grid.
struct IonDrag {
  const Field<3>* ui = nullptr;
  const Field<3>* vi = nullptr;
  const Field<3>* lxx = nullptr;
  const Field<3>* lyy = nullptr;
  const Field<3>* lxy = nullptr;
  const Field<3>* lyx = nullptr;
  const Field<3>* fe = nullptr;
  const Field<3>* fn = nullptr;
};

// Longitude halo exchange of ztmp before dldp in glp (mp_periodic_f3d + mp_bndlons_f3d at
// duv.F:647-649). The dynamics layer does not touch MPI, so orchestration injects this;
// an empty callback means no exchange is needed — when this process already owns the full
// longitude circle, ztmp's periodic points are computed directly from state.z's periodic points,
// matching mp_periodic_f3d.
// The passed field is allocated over (lev0:lev1, lon0-2:lon1+2, lat0-2:lat1+2).
using ZtmpHaloExchanger = std::function<void(Field<3>*)>;

// glp + dldp. zl and zp are column-major in (k, i, j) over lev0:lev1, lon0:lon1, lat0:lat1.
// tn_upd takes updated_level; all other diagnostics take time_level.
void PressureGradient(const DerivedConstants& constants, const State& state,
                      int time_level, int updated_level, int lev0, int lev1,
                      int lon0, int lon1, int lat0, int lat1, int lon_max,
                      double* zl, double* zp,
                      const ZtmpHaloExchanger& halo = {});

// duv.F. Reads u_lbc/v_lbc as the lower boundary of wind for this step, and on completion sets
// ulbc_nm = ulbc, ulbc = u_lbc (same for v).
// Vertical velocity uses OMEGA at output_level (dynamics.F:901 passes w(...,itc) to duv,
// i.e., the result of swdot from this step).
// Ion drag is nullable. When uv_filter is non-null, calls filter_uv on the newly solved un/vn
// after the third latitude sweep (duv.F:488-491, levels only up to lev1-1); empty callback skips filtering.
// Returns the maximum relative residual of the 2x2 block equation.
double AdvanceWind(const DerivedConstants& constants, const State& input,
                   int time_level, int output_level, int lev0, int lev1,
                   int lon0, int lon1, int lat0, int lat1, int lon_max, int day,
                   const IonDrag* drag, ThermalWorkspace* work, State* state,
                   const ZtmpHaloExchanger& halo = {},
                   const GlobalRingFilter& uv_filter = {});

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_WIND_H_
