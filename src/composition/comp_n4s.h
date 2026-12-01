#ifndef TIEGCM_COMPOSITION_COMP_N4S_H_
#define TIEGCM_COMPOSITION_COMP_N4S_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// N4S 的物种常数（comp_n4s.F:35-36 与 dynamics.F:538-551 的 minor_n4s）：
// rmass_n4s=14、phi_n4s 与 phi_n2d 四个数完全相同（Fortran 每个物种各写一份，
// 0.627 那一格按注释是照二元扩散表猜的）、alfa_n4s=0。
inline constexpr MinorSpecies kMinorN4S{
    "N4S", 14.0, 0.0, {{0.651, 0.731, 0.627, 0.741}}};

// comp_n4s（comp_n4s.F:72-168）：N(4S) 的产生、损失与两条边界条件。排在
// minor_n2d（dynamics.F:489）之后、minor_n4s（538）之前，逐纬度调用。
//
// 时间层是本内核最要紧的一条：`n2d` 传进来的是 **itc**（dynamics.F:524 那句
// `n2d(levd0,lond0,lat,itc)`，注释写着 "from sub comp_n2d"）——本步刚由
// minor_n2d 写好的那一份，所以它必须在 minor_n2d 之后调用；其余带时间维的输入
// （o2/o1/no/ne/o2p/op/xnmbar/xnmbari）取 time_level（dynamics.F 传 itp）。
// n2/nplus/n2p/nop 是无时间维的三维场。
//
// 与 comp_n2d 的三个数值差别，逐个都在式子里而不是数表里：N2 电离那一支乘的是
// `(1-brn2d)`（`brn2d=0.6` 那份给了 N2D，剩下的给 N4S）、解离复合的分支比是 0.15
// 与 1.1（N2D 是 0.85 与 0.9）、beta5 那一项用 `0.5*(ne(k)+ne(k+1))` 的算术平均
// 而 `ra1/ra3` 那一项用 `sqrt(ne(k)ne(k+1))`——同一个函数里两种界面平均并存。
//
// 只写 prod/loss 的 k=lev0..lev1-1，顶层留原值；loss 带负号（Fortran 的记账）。
void CompN4S(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_N4S_H_
