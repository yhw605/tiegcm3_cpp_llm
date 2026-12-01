#ifndef TIEGCM_DYNAMICS_RINGFILTER_H_
#define TIEGCM_DYNAMICS_RINGFILTER_H_

#include "constants.h"
#include "field.h"
#include "grid.h"

namespace tiegcm {

// Reconstruction mode selected by `trim(name)=='OPLUS'` in ringfilter.F:33/93.
// OPLUS uses piecewise-quadratic (oplus.F:1261); all other call sites (filter_w,
// filter_uv, TN in dt, O2O in comp_o2o, minor) use piecewise-linear.
enum class RingFilterKind { kLinear, kOplus };

// Polar block ring filter along a single latitude circle. f has bounds
// (lev0:lev1, 1:nlon+4, lat0:lat1), and only row lat is read/written; longitudes
// 1, 2 and nlon+3, nlon+4 are periodic points written back at the end per
// ringfilter.F:154-156, so callers need not populate them beforehand.
//
// Follows the three steps of ringfilter.F: truncate the Fourier series at `order`
// as the zonal mean wm, partition the deviation fx = f - wm into nchnk blocks per
// chunk_array and take block means, reconstruct a piecewise function using weighted
// means of adjacent blocks, and finally set f = fx + wm. Thus the **zonal mean is
// preserved**, while sub-block grid-scale noise is damped.
//
// When lat is outside the nlat_filter circles, DerivedConstants::FilterChunks returns 0
// and this function returns untouched -- matching `if (nchnk == 0) return` in
// ringfilter.F:38.
//
// `order` only takes values 1 or 3, both far smaller than nlon, so the `order >= nlon`
// stop branch in ringfilter.F:40 cannot trigger and is omitted here.
void RingFilter(const DerivedConstants& constants, const Grid& grid,
                Field<3>* f, int lev0, int lev1, int lat, int order,
                RingFilterKind kind);

// In-place polar block ring filter on a single contiguous latitude slice
// (nlev x (nlon+4), level-fastest), used by the shared-memory path to filter `sh`
// directly without copying the whole row in and out.
void RingFilterSlice(const DerivedConstants& constants, const Grid& grid,
                     double* slice, int lev0, int lev1, int lat, int order,
                     RingFilterKind kind);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_RINGFILTER_H_
