#ifndef TIEGCM_COMPOSITION_SETTEI_H_
#define TIEGCM_COMPOSITION_SETTEI_H_

#include "constants.h"
#include "oplus.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// settei 用到的 namelist 标量（input.F 的默认值）。et 为真时读 State 的 q1/q2
//（lamdas 刚写下的半层加热），对应 settei.F:445 与 539-541。
struct ElectronTemperatureConfig {
  double f107 = 0;
  // 4=Swartz & Nisbet(1972) 四阶，6=Smithtro & Solomon(2008) 六阶。input.F:684
  // 默认 6，且只允许 4 或 6。
  int electron_heating = 6;
  double te_cap = 10000.0;
  double ti_cap = 10000.0;
  bool et = false;
};

// settei.F：解电子温度（隐式三对角）与离子温度（代数式）。对应 dynamics.F:715
// 的逐纬度调用，排在 qjoule_ti（692）之后、newton（750）之前。
//
// 时间层与 Fortran 逐条一致：tn/o2/o1/he/ne/te/ti/op/o2p/xnmbar/xnmbari/scht/
// schti 取 time_level（Fortran 传 itp）；n2 与 nplus/n2p/nop 是无时间维的三维
// 场；qji_ti 取自 work（qjoule_ti 刚写的）。输出写 state 的 te/ti 的
// output_level（itc）层，顶层 lev1 写 spval。
//
// 它还会把电子/中性与电子/离子碰撞加热 q_eni **累加**进 work->qtotal
//（settei.F:632-643），所以必须排在 dt 之前——dt 消费的是 qrj+qinite+qjion+
// settei 累加完的 qtotal。
//
// 三对角求解用 numerics::SolveTridiagonal（=trsolv），跳过 lon0==1 的头两列与
// 到达 lon_max 的尾两列（周期列），与 dt 一致。周期列的 te 保留传入的 itc 旧值
// 再走 (2/7) 与钳位——这是 Fortran 的原样行为（trsolv 不写它们）。
// 只循环 lon0:lon1、lat0:lat1，不碰晕区，没有 MPI。磁纬 rlatm 与磁倾角 dipmag
// 取自 SampleOplusMagnetic 的整网格结果。
void SolveElectronTemperature(const DerivedConstants& constants,
                              const State& input, int time_level,
                              int output_level, const OplusMagnetic& magnetic,
                              const ElectronTemperatureConfig& config, int lev0,
                              int lev1, int lon0, int lon1, int lat0, int lat1,
                              int lon_max, ThermalWorkspace* work,
                              State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SETTEI_H_
