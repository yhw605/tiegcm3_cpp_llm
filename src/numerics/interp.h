#ifndef TIEGCM_NUMERICS_INTERP_H_
#define TIEGCM_NUMERICS_INTERP_H_

#include <vector>

namespace tiegcm {

// interp.F90:58-92 的 interp1d。xp 要求单调递增，x 与 xp 不必同范围。
//
// 「linear extrapolation」不是字面上的外插：落在 xp 范围之外的点被**夹到第一/最后
// 一段**再按那段线性取值（i0<=0 → (1,2)，i1>=nxp+1 → (nxp-1,nxp)）。这一点在
// newton.F 的 xfac 与 comp_ar.F 的 ar_glbm 上都用到了——aurora.F:217 的那句注释
// 「extrapolation is allowed, see xfac/ar_glbm for details」指的就是它。
// 返回的向量与 x 同长，下标 0 对应 Fortran 的 1。
[[nodiscard]] std::vector<double> Interp1d(const std::vector<double>& x,
                                           const std::vector<double>& xp,
                                           const std::vector<double>& fp);

// interp.F90:40-56 的 interp2d。先沿 y 再沿 x，越界规则与 Interp1d 相同。
// fp 与返回值都是经度最快：下标 i + nlon*j。xp/yp 单调递增。
[[nodiscard]] std::vector<double> Interp2d(const std::vector<double>& x,
                                           const std::vector<double>& y,
                                           const std::vector<double>& xp,
                                           const std::vector<double>& yp,
                                           const std::vector<double>& fp);

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_INTERP_H_
