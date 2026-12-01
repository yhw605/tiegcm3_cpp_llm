#ifndef TIEGCM_COMPOSITION_QJNNO_H_
#define TIEGCM_COMPOSITION_QJNNO_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qjnno.F：N 与 NO 化学对中性气体加热的贡献，**累加**到 qrj/qinite/qjion 用过的
// 同一份 work->qtotal 上（qjnno.F:15 的 `use qrj_module,only: qtotal`）。文件头的
// 注释还写着「and O2 dissociation」，但过程体里没有任何解离项——它只改 qtotal。
//
// 对应 dynamics.F:648-658 的逐纬度调用，排在 minor_ar（616）之后、qjion（666）
// 之前；两块都是累加，Fortran 的先后只影响浮点求和的次序。
//
// 时间层逐条看才不会被名字骗（dynamics.F:650-656）：`n2d` 取 **itc**（655 行的注释
// 「from comp_n2d」，也就是本步 minor_n2d 刚写好的那一份），而 `no`（653）与 `n4s`
//（654）取 **itp**——minor_no 与 minor_n4s 本步写的 itc 层这个文件用不上，它要的是
// 上一步的值。o2/o1/ne/xnmbar 同为 itp。
//
// beta1/beta2/beta3/beta5 来自 chemrates_tdep（work），beta4/beta6 是
// chemrates.h 里的标量常量（qjnno.F:12-14 的 use 表里没有它们，因为 Fortran 直接
// 用 chemrates_module 的同名 parameter）。下边界的 β5 那一项写成
// `beta5*0.5*(ne(k)+ne(k+1))*2.38/xnmbar(k)`：整个式子外面还乘着一个 xnmbar，
// 只有这一项把它除回去。
void NoChemistryHeating(const DerivedConstants& constants, const State& state,
                        int time_level, int lev0, int lev1, int lon0, int lon1,
                        int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJNNO_H_
