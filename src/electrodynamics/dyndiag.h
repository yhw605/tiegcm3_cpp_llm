#ifndef TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_
#define TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_

#include <vector>

#include "field.h"
#include "state.h"

namespace tiegcm {

// dyndiag.F:54-236 的逐纬度核（AMIE 位形的发电机诊断）。只有 amie active 才调
// （Fortran 的 iamie>0 门，dynamics.F:839-851）。
//
// sigma1/sigma2: ped/hall 半层列（lev0..lev1-1 有效）；
// z: itc 的位势高度；un/vn: itp 的中性风；ui/vi: 无时间维的离子速度；
// qji_tn: 离子焦耳加热（qjoule_sec 整列拷贝）。
// mag: 该纬度的 bmod（Gauss 量级）与 dipmag/sndec/csdec/sn2dec 列，模型经度序
// （调用方按 InteriorLon 映射好，省掉 Fortran 的 bmod_lat 周期拼凑）。
//
// 输出 11 张 3D（顶层 nlevp1 是柱积分，中间层是 *1e-9 的量——Fortran 原样混量级；
// ped/hall 顶层是高度积分的电导，qjoule 顶层 Fortran 未赋值、C++ 侧为 0）。
// |sndip|<=0.1 的格点（磁赤道）3D 场写 0（Fortran 靠模块数组旧值，首步为 0；
// 这里每步全列重写，确定性相同），柱积分只累加满足 guard 的层。
struct DyndiagMagColumn {
  std::vector<double> bmod, dipmag, sndec, csdec, sn2dec;  // 长 nlon
};

struct DyndiagSecOutputs {
  Field<3>* qamie_sec = nullptr;
  Field<3>* qwind_sec = nullptr;
  Field<3>* ped_sec = nullptr;
  Field<3>* hall_sec = nullptr;
  Field<3>* qjoule_sec = nullptr;
  Field<3>* work_sec = nullptr;
  Field<3>* wtot_sec = nullptr;
  Field<3>* fwindu_sec = nullptr;
  Field<3>* fwindv_sec = nullptr;
  Field<3>* famieu_sec = nullptr;
  Field<3>* famiev_sec = nullptr;
};

void DyndiagLatitude(const State& state, int itp, int itc,
                     const DyndiagMagColumn& mag, int lev0, int lev1,
                     int lon0, int lon1, int lat, const Field<3>& qji_tn,
                     DyndiagSecOutputs* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_
