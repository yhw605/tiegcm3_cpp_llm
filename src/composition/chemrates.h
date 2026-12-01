#ifndef TIEGCM_COMPOSITION_CHEMRATES_H_
#define TIEGCM_COMPOSITION_CHEMRATES_H_

#include "state.h"
#include "workspace.h"

namespace tiegcm {

// chemrates.F:26-43 的温度无关反应率，elden 与后面的 oplus/comp 共用。
// Fortran 里它们是 chemrates_module 的 parameter，所以在这里同样给成命名常量，
// 而不是在每个调用点重抄一遍字面量。
// 单位：成对反应是 cm3/s，单分子（辐射）那几条是 s^-1，标在下面。
inline constexpr double kRk4 = 1.0e-10;   // O2+ + N4S -> NO+ + O
inline constexpr double kRk5 = 4.4e-10;   // O2+ + NO  -> NO+ + O2
inline constexpr double kRk6 = 4.0e-10;   // N+  + O2  -> O2+ + N4S
inline constexpr double kRk7 = 2.0e-10;   // N+  + O2  -> NO+ + O
inline constexpr double kRk8 = 1.0e-12;   // N+  + O   -> O+  + N
inline constexpr double kRk9 = 6.0e-11;   // N2+ + O2  -> O2+ + N2
inline constexpr double kRk10 = 1.3e-10;  // O+  + N2D -> N+  + O
inline constexpr double kRk16 = 4.8e-10;  // O+(2P) + N2 -> N2+ + O
// 下面六条（17/18/21/22/24/27）只有 oplus 的 xiop2p/xiop2d 与 op_prod 用
//（oplus.F:497-521），elden 不碰，所以 WP3-3 时没引进来。
inline constexpr double kRk17 = 1.0e-10;  // O+(2P) + N2 -> N+ + NO
inline constexpr double kRk18 = 4.0e-10;  // O+(2P) + O  -> O+ + O
inline constexpr double kRk21 = 0.047;    // O+(2P) -> O+ + hv (2470A), s^-1
inline constexpr double kRk22 = 0.171;    // O+(2P) -> O+ + hv (7320A), s^-1
inline constexpr double kRk23 = 8.0e-10;  // O+(2D)   -> N2 + O
inline constexpr double kRk24 = 5.0e-12;  // O+(2D) + O -> O+(4S) + e
inline constexpr double kRk26 = 7.0e-10;  // O+(2D) + O2 -> O2 + O
inline constexpr double kRk27 = 7.7e-5;   // O+(2D) 的单分子损失, s^-1
                                          //（Fortran 在这条上没有注释）
// N2D 那三条与 β7 的光解/辐射损失（chemrates.F:48-50）。只有 WP4 的 comp_n2d
// 用，elden/oplus 都不碰；β4/β6 是成对反应（cm3/s），β7 是单分子（s^-1）。
inline constexpr double kBeta4 = 7.0e-13;  // N2D + O  -> N4S + O + 2.38 eV
inline constexpr double kBeta6 = 7.0e-11;  // N2D + NO -> N2 + O + 5.63 eV
inline constexpr double kBeta7 = 1.06e-5;  // N2D      -> N4S + hv

// chemrates_tdep。fno2、fnvo2 用 Chapman 的 O2 斜柱和垂直柱。
void ChemRatesTdep(const State& state, int time_level, int lev0, int lev1,
                   int lon0, int lon1, int lat, double f107, double sfeps,
                   bool duff, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_CHEMRATES_H_
