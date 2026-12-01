#ifndef TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_
#define TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_

#include <span>

namespace tiegcm {

// 2x2 block: a[row][col], 0-based row and column indices.
struct Block2 {
  double a[2][2] = {};
};

struct Rhs2 {
  double v[2] = {};
};

// duv.F blktri: one 2x2 block-tridiagonal system per longitude.
// Arrays are column-major in (k, i) with length (lev1-lev0+1)*(lon1-lon0+1).
// Updates x only at interior longitudes for k = lev0 .. lev1-1: starts at 3
// when lon0==1, and stops at lon_max-2 when reaching the eastern end lon_max.
void SolveBlockTridiagonal(std::span<const Block2> a, std::span<const Block2> b,
                           std::span<const Block2> c, std::span<const Rhs2> f,
                           std::span<Rhs2> x, int lev0, int lev1, int lon0,
                           int lon1, int lon_max);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_
