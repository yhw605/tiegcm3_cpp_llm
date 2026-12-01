#ifndef TIEGCM_DYNAMICS_FILTER_H_
#define TIEGCM_DYNAMICS_FILTER_H_

#include <functional>

#include "constants.h"
#include "field.h"
#include "grid.h"
#include "ringfilter.h"

namespace tiegcm {

// Communication step in filter_w (swdot.F:109-133) and filter_uv (duv.F:908):
// "gather full longitude ring -> filter on rank_lon==0 only -> scatter back".
// The dynamics layer does not touch MPI, so orchestration injects this callback.
// Incoming fields are allocated over (lev0:lev1, 1:nlon+4, lat0:lat1) without
// latitude halos; on entry [lon0,lon1] of the local task is populated, and on
// return only that range is guaranteed valid.
// In single-process runs the full ring is already local, so the callback is
// directly RingFilterAllLatitudes.
using GlobalRingFilter =
    std::function<void(Field<3>*, int order, RingFilterKind kind)>;

// The mytidi==0 section of swdot.F:112-127: calls RingFilter for each latitude
// circle in turn.
void RingFilterAllLatitudes(const DerivedConstants& constants, const Grid& grid,
                            Field<3>* f, int lev0, int lev1, int lat0, int lat1,
                            int order, RingFilterKind kind);

// filter_w (swdot.F:68). `w` must cover at least (lev0:lev1, lon0:lon1,
// lat0:lat1), and only this range is read/written; any halos are left untouched.
// lon_max equals nlonp4. At the end, clamps |w| to wlimit = 0.007 per
// swdot.F:147-156 to prevent extreme storms from blowing up the integration.
void FilterW(int lon_max, Field<3>* w, int lev0, int lev1, int lon0, int lon1,
             int lat0, int lat1, const GlobalRingFilter& filter);

// In Fortran, filter_tn (called at dt.F:389) and filter_uv (called at
// duv.F:488-490) are identical code, equal to FilterW without the trailing
// wlimit clamp, so they are unified into one function: polar ring-filtering of
// "newly solved updated fields". minor.F:546 filter_minor, comp.F:931
// filter_o2o, and oplus.F:117 filter_op share the same pattern, so `order` and
// `kind` are parameters: filter_tn/filter_uv pass (3, kLinear), WP3-4 filter_op
// passes (3, kOplus), minor's filter_minor (minor.F:621-702, ring filter at
// 676) uses order **3** with species name ('N2D' etc., hence kLinear); only
// comp's filter_o2o (comp.F:1132) uses order 1.
void FilterUpdated(int lon_max, Field<3>* f, int lev0, int lev1, int lon0,
                   int lon1, int lat0, int lat1, const GlobalRingFilter& filter,
                   int order, RingFilterKind kind);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_FILTER_H_
