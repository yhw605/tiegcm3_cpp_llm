#ifndef TIEGCM_DYNAMICS_SMOOTH_H_
#define TIEGCM_DYNAMICS_SMOOTH_H_

#include "constants.h"
#include "state.h"

namespace tiegcm {

// smooth.F. fout is in (k, i, j) column-major order over lev0:lev1, lon0:lon1, lat0:lat1.
void ShapiroSmooth(const DerivedConstants& constants, const Field<4>& field,
                   int time_level, int lev0, int lev1, int lon0, int lon1,
                   int lat0, int lat1, int lon_max, double* smoothed);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_SMOOTH_H_
