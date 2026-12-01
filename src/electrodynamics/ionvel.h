#ifndef TIEGCM_ELECTRODYNAMICS_IONVEL_H_
#define TIEGCM_ELECTRODYNAMICS_IONVEL_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// ionvel.F 的纯内核输入（单一纬度带）。ex/ey/ez 为磁网格上的电场，
// z 为位势高度（cm），二维量按 (k,i) 扁平存储（k*nlon+i）。
// rjac*/xb/yb/zb/bmod 为每列的磁几何量（来自 MagneticGeometry）。
struct IonVelInput {
  int nlev = 0;  // = lev1-lev0+1
  int nlon = 0;
  std::vector<double> z;
  std::vector<double> ex, ey, ez;
  std::vector<double> rjac11, rjac21, rjac12, rjac22;  // 每列
  std::vector<double> xb, yb, zb, bmod;                // 每列（高斯）
  double re = 6.37122e8;                               // 地球半径 (cm)
  // GAMERA 耦合时把 ui/vi 钳到 ±2000 m/s（ionvel.F:104-110 的 MAGE 修改，
  // 非 GAMERA 构建从不钳）。存 m/s 档的开关，*100 转 cm/s 之前钳。
  bool gamera_clamp = false;
};

struct IonVelResult {
  int nlev = 0, nlon = 0;
  std::vector<double> ui, vi, wi;  // 东/北/上离子漂移 (cm/s)
  std::vector<double> Etot;        // 总电场

  std::size_t Idx(int k, int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// 由电场算 ExB 离子漂移（ionvel.F 忠实移植）。
[[nodiscard]] IonVelResult IonvelColumn(const IonVelInput& in);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_IONVEL_H_
