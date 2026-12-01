#ifndef TIEGCM_DYNAMICS_ADVEC_H_
#define TIEGCM_DYNAMICS_ADVEC_H_

#include "constants.h"
#include "state.h"

namespace tiegcm {

// Advection along a latitude circle; arrays are column-major in (k, i) with i from lon0 to lon1.
// Advecting velocity is always state's UN/VN; the advected scalar is `advected`.
void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         const Field<4>& advected, int time_level, int lev0,
                         int lev1, int lon0, int lon1, int lon_max, int lat,
                         double* hadvec);

// Advected quantity is TN.
void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lon_max, int lat, double* hadvec);

// advecv.F:134 reads fields_module's w(...,itc), whereas the advected TN is itp
// (dt.F:111 passes tn(:,:,lat)) — the two time levels differ and cannot share a parameter.
void VerticalAdvection(const DerivedConstants& constants, const State& state,
                       int advected_level, int omega_level, int lev0, int lev1,
                       int lon0, int lon1, int lon_max, int lat,
                       const double* lower_boundary, double* vertical);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_ADVEC_H_
