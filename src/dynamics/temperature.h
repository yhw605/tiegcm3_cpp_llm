#ifndef TIEGCM_DYNAMICS_TEMPERATURE_H_
#define TIEGCM_DYNAMICS_TEMPERATURE_H_

#include "constants.h"
#include "filter.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// dt.F。qtotal 与 qji_tn 从 work 读入。垂直速度用 omega 的 output_level 层
// （dynamics.F:874 传给 dt 的是本步 swdot 刚写好的 w(...,itc)）。
// 更新后的 TN、TN_NM 写到 itc。每一纬结束后把 tlbc 存进 tlbc_nm，
// 再把本步 t_lbc 写入 tlbc。返回三对角相对残差的最大值。
//
// tn_filter 非空时在第二次与第三次纬度扫描之间对刚解出的 tn 调 filter_tn
// （dt.F:389，层 lev0..lev1，与 filter_uv 同一段代码），空的回调表示不滤波。
// 与 Fortran 一致：此时 lev1 还是上一步留下的 spval，环滤波逐层独立，
// 不会污染 lev1-1，第三次扫描再把它写回 kMissing。
// day 是年积日 1..366（Fortran iday）：eddy_dif>0 时涡扩散背景按日查表。
double AdvanceTemperature(const DerivedConstants& constants, const State& input,
                          int time_level, int output_level, int lev0, int lev1,
                          int lon0, int lon1, int lat0, int lat1, int lon_max,
                          int day, ThermalWorkspace* work, State* state,
                          const GlobalRingFilter& tn_filter = {});

// dt.F 在该纬更新结束后：tlbc_nm = tlbc，tlbc = t_lbc。
void StoreTemperatureBoundary(int lon0, int lon1, int lat,
                              ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_TEMPERATURE_H_
