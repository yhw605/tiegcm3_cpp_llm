#ifndef TIEGCM_COMPOSITION_COMP_NO_H_
#define TIEGCM_COMPOSITION_COMP_NO_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// NO 的物种常数（comp_no.F:25-26 与 dynamics.F:580-593 的 minor_no）：
// rmass_no=30、phi_no=(0.814,0.866,0.662,0.926)（第三格 NO~He 按
// comp_no.F:21-24 注的是 Langenberg 2020，与前两个物种的 0.627 那一格不同源）、
// alfa_no=0。
inline constexpr MinorSpecies kMinorNO{
    "NO", 30.0, 0.0, {{0.814, 0.866, 0.662, 0.926}}};

// comp_no（comp_no.F:62-129）：NO 的产生、损失与两条边界条件。排在 minor_n4s
// （dynamics.F:538）之后、minor_no（580）之前，逐纬度调用。
//
// 实参表里两种时间层并存，逐参数看才行（dynamics.F:566-575）：`n2d` 取 **itc**
// （573 行，本步 minor_n2d 写的），而 `n4s` 取 **itp**（572 行，上一步的值）。
// 其余带时间维的（o2/o1/xnmbar/xnmbari/o2p）取 time_level（dynamics.F 传 itp），
// n2 与 no 一样是无时间维的三维量——注意 `no` 自己不在实参表里，它的损失项用的
// 是 xnmbar 乘速率的那种写法。
//
// 两个结构上的特别处：（一）下边界的 C 是 `-nob*rmass_no/xnmbari(lev0,i)`，分子
// 那个 nob=4.0e6（cons.F:39）是 NO 的下边界**数密度**，与前面两个物种那条光化学
// 平衡的比值完全不同；（二）损失里 `beta3/beta6` 两条乘 xnmbar，而 `beta8/beta9/
// beta9n` 三条是 $0.5(f^k+f^{k+1})$ 的界面平均**不带**任何密度因子，`rk5*o2p`
// 也单独在括号外——三种缩放写在同一个式子里。
void CompNO(const DerivedConstants& constants, const State& state,
            int time_level, const ThermalWorkspace& work, int lev0, int lev1,
            int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_NO_H_
