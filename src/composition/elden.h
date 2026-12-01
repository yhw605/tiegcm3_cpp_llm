#ifndef TIEGCM_COMPOSITION_ELDEN_H_
#define TIEGCM_COMPOSITION_ELDEN_H_

#include <cstddef>
#include <vector>

#include "constants.h"
#include "grid.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// elden.F:1-244 的纯内核输入：一个纬度带、nlon 列。二维量按 (k,i) 扁平存储，
// k=0..nlev-1 是 full levels、i=0..nlon-1，索引 k*nlon+i。
// 数密度都是 cm^-3，混合比是质量混合比。
struct ElectronDensityInput {
  int nlev = 0, nlon = 0;
  std::vector<double> xnmbar, o2, o1, n2, n2d, no, n4s;
  std::vector<double> op;      // O+ 在当前时间层（elden.F:27 的 op）
  std::vector<double> op_upd;  // O+ 的更新值，Fortran 传的是 op(...,itc)
  std::vector<double> xiop2p, xiop2d;  // oplus 的稳态 O+(2P)/O+(2D)
  // chemrates_tdep 的温度相关率与解离分支系数
  std::vector<double> rk1, rk2, rk3, beta9, ra1, ra2, ra3;
  // qrj 加 qinite 之后的光电离率
  std::vector<double> qnp, qnop, qo2p, qn2p;

  [[nodiscard]] std::size_t Idx(const int k, const int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

struct ElectronDensityResult {
  int nlev = 0, nlon = 0;
  std::vector<double> nplus, n2p, nop, o2p, electrons;
  // 每层四次方程的根（已按下限 1 夹过）。顶层没有根：Fortran 只循环
  // k=lev0:lev1-1，electrons(lev1) 是靠根的外推得到的。
  std::vector<double> root;

  [[nodiscard]] std::size_t Idx(const int k, const int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// 解一纬度带的电子密度与四种分子离子（elden.F 忠实移植）。constants 只提供
// cons.F 的那几个 rmassinv。
[[nodiscard]] ElectronDensityResult EldenColumn(
    const DerivedConstants& constants, const ElectronDensityInput& in);

// 逐纬装配 EldenColumn 并写回 State：ne(...,itc)、o2p(...,itc)，以及三维的
// nplus/n2p/nop。只读 itp 与 oplus 写在 itc 的 op，只循环 lon0:lon1——和 lamdas
// 一样没有晕区、没有 MPI。位置在 dynamics.F:371，即 oplus 之后、lamdas 之前。
void SolveElectronDensity(const DerivedConstants& constants, const Grid& grid,
                          const ThermalWorkspace& work, int lon0, int lon1,
                          int lat0, int lat1, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_ELDEN_H_
