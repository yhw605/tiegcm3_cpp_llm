#ifndef TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_
#define TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_

#include <vector>

#include "field.h"

namespace tiegcm {

// amieoutput.F:24-80 的场向电流（FAC）：由 dyndiag 的水平电流
// fwindu/v_sec、famieu/v_sec 经散度算 fwind/famie_sec（A/m² 量级由公式自带）。
// 只在 amie active 时调（advance.F:762-765 的 iamie>0 门），且必须在
// dyndiag_bndlatlon 的晕区交换之后（输入读 lon±1、lat±1，输出只写本 rank）。
//
// dipmag: 该纬度各经度的磁倾角（弧度），与 dyndiag 同一列；
// sn_jm1/sn_j/sn_jp1: 地理纬度 j-1/j/j+1 的正弦（cons.F:306 的 sn）；
// dlamda/dphi: 经度/纬度间距（弧度）；nlat: 全球纬数（极行判定用）。
struct AmieFacInputs {
  const Field<3>* fwindu_sec = nullptr;
  const Field<3>* fwindv_sec = nullptr;
  const Field<3>* famieu_sec = nullptr;
  const Field<3>* famiev_sec = nullptr;
  const std::vector<double>* dipmag_col = nullptr;  // 长 nlon（本纬）
  double sn_jm1 = 0.0;
  double sn_j = 0.0;
  double sn_jp1 = 0.0;
  double dlamda = 0.0;
  double dphi = 0.0;
  int nlat = 0;
  int lat0 = 1;
  int lat1 = 1;
};

void AmieFacLatitude(const AmieFacInputs& in, int lev0, int lev1, int lon0,
                     int lon1, int lat, Field<3>* fwind_sec,
                     Field<3>* famie_sec);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_
