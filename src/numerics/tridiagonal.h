#ifndef TIEGCM_NUMERICS_TRIDIAGONAL_H_
#define TIEGCM_NUMERICS_TRIDIAGONAL_H_

#include <span>

namespace tiegcm {

// 与 trsolv.F 相同的 Thomas 消元。数组按 (k, i) 列主序，k 为层、i 为经度。
// 只改经度内部点、层 k1..k2 上的 x。lon0==1 时从 3 起，东端到达 lon_max 时停在
// lon_max-2。
void SolveTridiagonal(std::span<const double> a, std::span<const double> b,
                      std::span<const double> c, std::span<const double> f,
                      std::span<double> x, int lev0, int lev1, int k1, int k2,
                      int lon0, int lon1, int lon_max);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_TRIDIAGONAL_H_
