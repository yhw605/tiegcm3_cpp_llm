#ifndef TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_
#define TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_

#include <cstddef>
#include <vector>

#include "mag_geometry.h"

namespace tiegcm {

// magdyn（magfield.F）从 apxparm 的磁场分量派生的量，落在地理内点网格
// i=1..nlon, j=1..nlat 上。单位：角度弧度，bx/by/bz 为单位向量分量，
// bmod2 为磁场强度（高斯）。这些是 lamdas/ionvel 的直接输入。
struct MagFieldDerived {
  int nlon = 0, nlat = 0;
  std::vector<double> rlatm, rlonm;                       // 磁纬/磁经（弧度）
  std::vector<double> dipmag, decmag;                     // 磁倾角/磁偏角（弧度）
  std::vector<double> sndec, csdec, sn2dec, sncsdc;       // 偏角三角量
  std::vector<double> bx, by, bz, bmod2;                  // 单位磁场分量与强度

  [[nodiscard]] std::size_t Idx(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nlon + (i - 1);
  }
};

// 最小磁倾角阈值 dipmin = sin(2*dlat*dtr)，dlat=180/nlat 度。
// 这是 cons.F 的字面公式（把正弦值当弧度阈值用，与 Fortran 一致）。
[[nodiscard]] double DipminFromNlat(int nlat);

// 模型经度 1..nlonp4 → MagFieldDerived 的内点列 1..nlon。magdyn 把内点列 i
// 存在模型经度 i+2 处（magfield.F:122-131），两端各两个周期点再按
// magfield.F:160-178 写成内点末/首两列的副本。lamdas/oplus 这批电动力学子程序
// 都按模型经度取磁量，所以它们读的是这个映射之后的列。
[[nodiscard]] int InteriorLon(int model_lon, int nlon);

// 由 MagneticGeometry 派生 magdyn 量（内点网格；模型经度与周期点用下面的
// InteriorLon 换算）。
[[nodiscard]] MagFieldDerived DeriveMagField(const MagneticGeometry& geom);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_
