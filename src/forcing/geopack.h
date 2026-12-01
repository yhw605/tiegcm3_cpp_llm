#ifndef TIEGCM_FORCING_GEOPACK_H_
#define TIEGCM_FORCING_GEOPACK_H_

#include <expected>
#include <string>

namespace tiegcm {

// geopack.F 的 recalc/geogsw_08/smgsw_08 与 dates.F 的 mjd2ut 中，
// GAMERA oneway 实际用到的子集（mage_oneway.cc 的三处 bind 调用）。
// 状态显式收进 GeopackState，不用 Fortran 的 COMMON 块。
//
// 只搬了坐标旋转需要的部分：IGRF 系数只取偶极三项（G_10/G_11/H_11，
// Schmidt 归一化对它们恒为 1，见 geopack.F:300），E 矩阵、CFI/SFI、PSI
// 与 IGRF 场本身（IGRF_GEO_08 一家）都不读不写——oneway 的两段旋转
// （GEO→GSW、GSW→SM）只用 A 矩阵与 SPS/CPS。
struct GeopackState {
  double a11 = 0.0;
  double a21 = 0.0;
  double a31 = 0.0;
  double a12 = 0.0;
  double a22 = 0.0;
  double a32 = 0.0;
  double a13 = 0.0;
  double a23 = 0.0;
  double a33 = 0.0;
  double sps = 0.0;
  double cps = 0.0;
};

// recalc(year, iday, ihour, minute, second)。VGSE 固定 (-400,0,0)，
// 即标准 GSM（geopack.F:536-538 的注释）。年份钳到 [1965,2025]，
// 与 RECALC_08 的 IY 钳位一致（那里的 WRITE 警告不搬：只是日志）。
[[nodiscard]] std::expected<void, std::string> RecalcGeopack(
    int year, int iday, int ihour, int minute, int second, GeopackState* state);

// tiegcm_geo_to_sm：先 geogsw_08(J=+1) GEO→GSW，再 smgsw_08(J=-1) GSW→SM。
// 输入输出都是地心直角坐标（单位任意，两段都是纯旋转）。
inline void GeoToSm(const GeopackState& state, double xgeo, double ygeo,
                    double zgeo, double* xsm, double* ysm, double* zsm) {
  const double xgsw = state.a11 * xgeo + state.a12 * ygeo + state.a13 * zgeo;
  const double ygsw = state.a21 * xgeo + state.a22 * ygeo + state.a23 * zgeo;
  const double zgsw = state.a31 * xgeo + state.a32 * ygeo + state.a33 * zgeo;
  *xsm = xgsw * state.cps - zgsw * state.sps;
  *ysm = ygsw;
  *zsm = xgsw * state.sps + zgsw * state.cps;
}

// dates.F 的 mjd2ut：MJD → 年/积日/月/日/时/分/秒。id 固定走
// julian(11) → date_doy(1) → hms_sod(1) 那条分支；其他分支（ut2mjd、
// id=0 的正向）oneway 不用，不搬。非法积日按 date_doy 原样拒绝
// （Fortran 是 STOP，C++ 走 expected）。
struct UtBreakdown {
  int year = 0;
  int doy = 0;
  int month = 0;
  int day = 0;
  int hour = 0;
  int minute = 0;
  double second = 0.0;
};

[[nodiscard]] std::expected<UtBreakdown, std::string> MjdToUt(double mjd);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_GEOPACK_H_
