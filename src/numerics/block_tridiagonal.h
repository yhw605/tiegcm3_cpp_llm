#ifndef TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_
#define TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_

#include <span>

namespace tiegcm {

// 2×2 块。a[row][col]，行、列都从 0 起。
struct Block2 {
  double a[2][2] = {};
};

struct Rhs2 {
  double v[2] = {};
};

// duv.F 的 blktri。每个经度一条块三对角，块是 2×2。
// 数组按 (k, i) 列主序，长度 (lev1-lev0+1)*(lon1-lon0+1)。
// 只改经度内部点上 k = lev0 .. lev1-1 的 x。lon0==1 时从 3 起，
// 东端到达 lon_max 时停在 lon_max-2。
void SolveBlockTridiagonal(std::span<const Block2> a, std::span<const Block2> b,
                           std::span<const Block2> c, std::span<const Rhs2> f,
                           std::span<Rhs2> x, int lev0, int lev1, int lon0,
                           int lon1, int lon_max);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_BLOCK_TRIDIAGONAL_H_
