#ifndef TIEGCM_COMPOSITION_QJOULE_H_
#define TIEGCM_COMPOSITION_QJOULE_H_

#include "constants.h"
#include "field.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qjoule_tn（qjoule.F:92-185）的 3D 切片版本，供手造气柱的闭式单测用。离子速度
// 和 lam1 为界面量，中性风和标高为整层。顶层不写。joulefac 的 namelist 缺省值
// 为 1.5。生产路径走下面的 JouleHeatingNeutral，两者的算术逐行对应。
void JouleHeating(const Field<3>& un, const Field<3>& vn, const Field<3>& omega,
                  const Field<3>& ui, const Field<3>& vi, const Field<3>& wi,
                  const Field<3>& lam1, const Field<3>& scht, int lev0,
                  int lev1, int lon0, int lon1, int lat, double joulefac,
                  Field<3>* qji_tn);

// qjoule_tn 的生产入口：中性温度的焦耳加热，写 work->qji_tn，dt 在 qtotal 之外
// 单独把它计进 total_heat（dt.F:196）。对应 dynamics.F:812-829 的逐纬度调用，
// 排在 hdif3（794）之后、dt（857）之前，**不受任何开关门控**。
//
// un/vn/omega/scht 取 time_level——Fortran 传的是 itp，也就是**上一步**的 swdot
// 结果，不是本步 swdot 刚写好的 itc（dt 与 duv 用的才是 itc 那一份）。ui/vi/wi
// 与 lam1 是无时间维的三维场。只循环 lon0:lon1，不碰晕区，所以没有 MPI。
//
// E=0 降级位形里 ui/vi/wi 恒为 0，但 qji_tn 并不为 0：(0-un)²、(0-vn)² 与
// (0-(-H·omega))² 三项都还在，而 lam1 从 WP3-2 起是真值。
void JouleHeatingNeutral(const State& input, int time_level, int lev0, int lev1,
                         int lon0, int lon1, int lat, double joulefac,
                         ThermalWorkspace* work);

// qjoule_ti（qjoule.F:9-90）：进 settei 的离子焦耳加热。对应 dynamics.F:692 的
// 逐纬度调用。中性风 un/vn、垂直速度 omega、平均分子量 mbar、标高 scht 与
// O+/O2+ 都取 time_level（Fortran 传 itp）；ui/vi/wi/lam1 与三种次要离子
// nplus/n2p/nop 是无时间维的三维场。产物写进 work->qji_ti，只到 lev1-1（顶层
// 不定义）。只循环 lon0:lon1、lat0:lat1，不碰晕区，所以没有 MPI。
//
// E=0 降级位形里 ui/vi/wi 恒为 0（ionvel 算的是纯 E×B/B² 漂移），但 qji_ti 并
// 不为 0：中性风项 (0-u_n)² 与 mfac·λ₁ 还在。这正是 settei 的离子温度所需要的。
void JouleHeatingIon(const DerivedConstants& constants, const State& input,
                     int time_level, int lev0, int lev1, int lon0, int lon1,
                     int lat0, int lat1, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJOULE_H_
