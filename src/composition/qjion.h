#ifndef TIEGCM_COMPOSITION_QJION_H_
#define TIEGCM_COMPOSITION_QJION_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qjion.F：离子化学对中性气体加热（与 O2 解离）的贡献，**累加**到 qrj/qinite
// 已经写好的 work->qtotal 上（qjion.F:11 的注释：modifies Q，其余全是输入）。
// 对应 dynamics.F:665-684 的逐纬度调用，排在 elden（371）之后、settei（715）
// 之前——因为它读 elden 刚写好的三维 n2p/nplus/nop 与 oplus 的 xiop2p/xiop2d。
//
// 时间层与 Fortran 逐条一致：o2/o1/o2p/op/n4s/n2d/no/ne/xnmbar/xnmbari 取
// time_level（Fortran 传 itp，也就是上一步的值，**不是** elden/oplus 刚写的
// itc）；n2 与 n2p/nplus/nop/xiop2p/xiop2d 是无时间维的三维场。
//
// 温度相关的 rk1/rk2/rk3/ra1/ra2/ra3/rk19/rk20/rk25 取自 work（chemrates_tdep
// 的产物），其余 rk* 是 chemrates.h 里的命名常量。只循环 lon0:lon1，没有 MPI。
void IonChemistryHeating(const DerivedConstants& constants, const State& input,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJION_H_
