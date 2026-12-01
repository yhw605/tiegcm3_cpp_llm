#ifndef TIEGCM_NUMERICS_INTERP_H_
#define TIEGCM_NUMERICS_INTERP_H_

#include <vector>

namespace tiegcm {

// interp1d from interp.F90:58-92. xp must be strictly increasing; x and xp need
// not share the same range.
//
// "linear extrapolation" is not literal extrapolation: points outside xp's range
// are **clamped to the first/last segment** and evaluated linearly along that
// segment (i0<=0 -> (1,2), i1>=nxp+1 -> (nxp-1,nxp)). Both xfac in newton.F and
// ar_glbm in comp_ar.F rely on this—this is what the comment at aurora.F:217
// ("extrapolation is allowed, see xfac/ar_glbm for details") refers to.
// Returned vector has the same length as x, with index 0 corresponding to Fortran 1.
[[nodiscard]] std::vector<double> Interp1d(const std::vector<double>& x,
                                           const std::vector<double>& xp,
                                           const std::vector<double>& fp);

// interp2d from interp.F90:40-56. Interpolates along y first, then x, with the
// same out-of-bounds rule as Interp1d. Both fp and the return value are
// longitude-fastest: index i + nlon*j. xp and yp are monotonically increasing.
[[nodiscard]] std::vector<double> Interp2d(const std::vector<double>& x,
                                           const std::vector<double>& y,
                                           const std::vector<double>& xp,
                                           const std::vector<double>& yp,
                                           const std::vector<double>& fp);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_INTERP_H_
