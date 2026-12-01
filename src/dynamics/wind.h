#ifndef TIEGCM_DYNAMICS_WIND_H_
#define TIEGCM_DYNAMICS_WIND_H_

#include <functional>

#include "constants.h"
#include "field.h"
#include "filter.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// 离子拖曳。指针为空表示该项为 0。ui/vi 与 lxx 等是地理网格上的三维场。
struct IonDrag {
  const Field<3>* ui = nullptr;
  const Field<3>* vi = nullptr;
  const Field<3>* lxx = nullptr;
  const Field<3>* lyy = nullptr;
  const Field<3>* lxy = nullptr;
  const Field<3>* lyx = nullptr;
  const Field<3>* fe = nullptr;
  const Field<3>* fn = nullptr;
};

// glp 里 dldp 之前那次 ztmp 的经度晕区交换（duv.F:647-649 的
// mp_periodic_f3d + mp_bndlons_f3d）。dynamics 层不碰 MPI，所以由编排层注入；
// 空回调表示不需要交换——本进程已经拥有整圈经度时 ztmp 的周期点由 state.z 的
// 周期点直接算出来，与 mp_periodic_f3d 的结果一致。
// 传进来的场按 (lev0:lev1, lon0-2:lon1+2, lat0-2:lat1+2) 分配。
using ZtmpHaloExchanger = std::function<void(Field<3>*)>;

// glp + dldp。zl、zp 按 (k, i, j) 列主序，范围
// lev0:lev1、lon0:lon1、lat0:lat1。tn_upd 取 updated_level，其余诊断量取
// time_level。
void PressureGradient(const DerivedConstants& constants, const State& state,
                      int time_level, int updated_level, int lev0, int lev1,
                      int lon0, int lon1, int lat0, int lat1, int lon_max,
                      double* zl, double* zp,
                      const ZtmpHaloExchanger& halo = {});

// duv.F。读 u_lbc/v_lbc 作为本步风的底边界，结束时
// ulbc_nm = ulbc，ulbc = u_lbc（v 同样）。
// 垂直速度用 output_level 的 OMEGA（dynamics.F:901 传给 duv 的是 w(...,itc)，
// 即本步 swdot 的结果）。
// 离子拖曳可空。uv_filter 非空时在第三次纬度扫描之后对刚解出的 un/vn 调
// filter_uv（duv.F:488-491，层只到 lev1-1），空的回调表示不滤波。
// 返回 2×2 块方程的最大相对残差。
double AdvanceWind(const DerivedConstants& constants, const State& input,
                   int time_level, int output_level, int lev0, int lev1,
                   int lon0, int lon1, int lat0, int lat1, int lon_max, int day,
                   const IonDrag* drag, ThermalWorkspace* work, State* state,
                   const ZtmpHaloExchanger& halo = {},
                   const GlobalRingFilter& uv_filter = {});

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_WIND_H_
