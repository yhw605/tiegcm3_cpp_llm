#include "amie_fac.h"

#include <cmath>

namespace tiegcm {

void AmieFacLatitude(const AmieFacInputs& in, int lev0, int lev1, int lon0,
                     int lon1, int lat, Field<3>* fwind_sec,
                     Field<3>* famie_sec) {
  constexpr double kRe = 6.481e6;
  // 极行：amieoutput.F:53-72，南北两端各由相邻两行差分，读的是本趟刚算好的
  // fwind/famie（不是电流）。lat0==1 / lat1==nlat 只在边带 rank 成立。
  if (lat == 1 && in.lat0 == 1) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= lev1; ++k) {
        (*fwind_sec)(k, i, 1) =
            ((*fwind_sec)(k, i, 2) - (*fwind_sec)(k, i, 1)) / kRe / in.dphi;
        (*famie_sec)(k, i, 1) =
            ((*famie_sec)(k, i, 2) - (*famie_sec)(k, i, 1)) / kRe / in.dphi;
      }
    }
    return;
  }
  if (lat == in.nlat && in.lat1 == in.nlat) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= lev1; ++k) {
        (*fwind_sec)(k, i, in.nlat) =
            ((*fwind_sec)(k, i, in.nlat) - (*fwind_sec)(k, i, in.nlat - 1)) /
            kRe / in.dphi;
        (*famie_sec)(k, i, in.nlat) =
            ((*famie_sec)(k, i, in.nlat) - (*famie_sec)(k, i, in.nlat - 1)) /
            kRe / in.dphi;
      }
    }
    return;
  }
  // 内行：amieoutput.F:29-50。结合顺序是 X/A/B 左结合
  //（`.../dphi)/(2*re*sn)/(-sin(dip))`），不是 X/(A/B)——差 sin²(dip) 因子。
  // |dipmag|<=0.55 的格点保持 0（Fortran 的初值，首步为 0；这里调用前清零，
  // 确定性相同）。
  for (int i = lon0; i <= lon1; ++i) {
    const std::size_t c = static_cast<std::size_t>(i - lon0);
    const double dip = (*in.dipmag_col)[c];
    if (std::fabs(dip) <= 0.55) {
      continue;
    }
    const double sndip = std::sin(dip);
    const int lonm = i - 1;
    const int lonp = i + 1;
    for (int k = 1; k <= lev1; ++k) {
      // X/A/B 左结合，与 Fortran 的 `.../dphi)/(2*re*sn)/(-sin)` 同序。
      const double du_dl =
          ((*in.fwindu_sec)(k, lonp, lat) - (*in.fwindu_sec)(k, lonm, lat)) /
          in.dlamda;
      const double dv_dp =
          (in.sn_jp1 * (*in.fwindv_sec)(k, i, lat + 1) -
           in.sn_jm1 * (*in.fwindv_sec)(k, i, lat - 1)) /
          in.dphi;
      const double fwind = ((du_dl + dv_dp) / (2.0 * kRe * in.sn_j)) / (-sndip);
      const double au_dl =
          ((*in.famieu_sec)(k, lonp, lat) - (*in.famieu_sec)(k, lonm, lat)) /
          in.dlamda;
      const double av_dp =
          (in.sn_jp1 * (*in.famiev_sec)(k, i, lat + 1) -
           in.sn_jm1 * (*in.famiev_sec)(k, i, lat - 1)) /
          in.dphi;
      const double famie = ((au_dl + av_dp) / (2.0 * kRe * in.sn_j)) / (-sndip);
      (*fwind_sec)(k, i, lat) = fwind;
      (*famie_sec)(k, i, lat) = famie;
    }
  }
}

}  // namespace tiegcm
