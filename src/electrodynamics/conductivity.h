#ifndef TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_
#define TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_

#include <vector>

namespace tiegcm {

// lamdas.F 的纯内核输入（单一纬度带）。二维量按 (k,i) 扁平存储，
// k=0..nlev-1（full levels），i=0..nlon-1，索引 k*nlon+i；其中电导率、
// 碰撞频率、加热只在半层 k=0..nlev-2 有意义。磁量按列 i 存储。
struct ConductivityInput {
  int nlev = 0;  // full levels = lev1-lev0+1
  int nlon = 0;
  // 中性与温度、成分（质量混合比）、数密度（1/cm3）
  std::vector<double> tn, xnmbar, o2, o1, he, n2, ti, te;
  std::vector<double> o2p, op, nplus, n2p, nop;
  std::vector<double> Etot;  // 总电场（与 ionvel 输出一致）
  // 磁量（每列），来自 MagFieldDerived
  std::vector<double> bmod2, dipmag, csdec, sndec, sn2dec, rlatm;
  double colfac = 1.5;  // O+~O 共振碰撞因子（input 默认 1.5）
  double dipmin = 0.0;  // 最小磁倾角阈值 = sin(2*dlat*dtr)
};

struct ConductivityResult {
  int nlev = 0, nlon = 0;
  std::vector<double> lxx, lyy, lxy, lyx;  // 地理方向离子拖曳 [1/s]（full levels）
  std::vector<double> lamda1;              // 磁东向离子拖曳 [1/s]（full levels）
  std::vector<double> lamda2;              // 磁 Hall 拖曳 [1/s]（full levels）
  std::vector<double> ped, hall;           // Pedersen/Hall 电导率 [S/m]（半层 k<nlev-1）
  std::vector<double> Q1, Q2;              // 电子欧姆/电集流湍流加热（半层）

  std::size_t Idx(int k, int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// 计算离子拖曳系数、Pedersen/Hall 电导率与电集流加热（lamdas.F 忠实移植）。
[[nodiscard]] ConductivityResult LamdasColumn(const ConductivityInput& in);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_
