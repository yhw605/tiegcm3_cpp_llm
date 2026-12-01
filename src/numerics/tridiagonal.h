#ifndef TIEGCM_NUMERICS_TRIDIAGONAL_H_
#define TIEGCM_NUMERICS_TRIDIAGONAL_H_

#include <span>

namespace tiegcm {

// Thomas elimination identical to trsolv.F. Arrays are column-major in (k, i), with k as level and i as longitude.
// Updates x only at interior longitudes and levels k1..k2. Starts at 3 when lon0==1, and stops at lon_max-2
// when the eastern end reaches lon_max.
void SolveTridiagonal(std::span<const double> a, std::span<const double> b,
                      std::span<const double> c, std::span<const double> f,
                      std::span<double> x, int lev0, int lev1, int k1, int k2,
                      int lon0, int lon1, int lon_max);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_TRIDIAGONAL_H_
