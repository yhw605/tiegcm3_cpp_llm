#ifndef TIEGCM_COMPOSITION_COMP_N2D_H_
#define TIEGCM_COMPOSITION_COMP_N2D_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// N2D 的物种常数（comp_n2d.F:26-27 与 dynamics.F:489-502 的 minor_n2d）：
// 分子量 rmass_n2d=14、扩散向量 phi_n2d、热扩散系数 alfa_n2d=0。
inline constexpr MinorSpecies kMinorN2D{
    "N2D", 14.0, 0.0, {{0.651, 0.731, 0.627, 0.741}}};

// comp_n2d（comp_n2d.F:65-143）：N(2D) 的产生、损失与两条边界条件，写进
// data——对应 Fortran 的 n2d_prod/n2d_loss/n2d_lbc/n2d_ubc 四份模块数组。
// 排在 elden（dynamics.F:371）之后、minor_n2d（489）之前，逐纬度调用。
//
// 时间层：o2/o1/no/ne/op/xnmbar/xnmbari 都取 time_level（dynamics.F 传 itp）；
// n2p/nop 是无时间维的三维场，由 elden 每步写。qtef/rk3/ra1/ra3/beta2/beta5 取自
// ThermalWorkspace（qrj+qinite 与 chemrates_tdep 的产物），所以调用点必须排在它们
// 之后——qtef 是 N2 光离解产生的电子对，少一层就少一块 N2D 的产生。
//
// 只写 prod/loss 的 k=lev0..lev1-1（Fortran 的 `do k=lev0,lev1-1`），顶层留
// 原值：minor 的系数装配也只用得到 lev1-1。
void CompN2D(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_N2D_H_
