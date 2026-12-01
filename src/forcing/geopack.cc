#include "geopack.h"

#include <cmath>

namespace tiegcm {
namespace {

// geopack.F 的 IGRF 历元系数里偶极三项（G(2),G(3),H(3)）。完整 105 项用不到：
// Schmidt 归一化在 N=2 那一档恒为 1（geopack.F:300 的 S/P 都是 1），而偶极轴
// 只读 G_10=-G(2)、G_11=G(3)、H_11=H(3)。
struct DipoleEpoch {
  double g2 = 0.0;
  double g3 = 0.0;
  double h3 = 0.0;
};

// G65..G20、H65..H20 的 (2,3,3) 三项，按 DATA 语句原样抄。
constexpr DipoleEpoch kEpochs[12] = {
    {-30334.0, -2119.0, 5776.0},     // 1965
    {-30220.0, -2068.0, 5737.0},     // 1970
    {-30100.0, -2013.0, 5675.0},     // 1975
    {-29992.0, -1956.0, 5604.0},     // 1980
    {-29873.0, -1905.0, 5500.0},     // 1985
    {-29775.0, -1848.0, 5406.0},     // 1990
    {-29692.0, -1784.0, 5306.0},     // 1995
    {-29619.4, -1728.2, 5186.1},     // 2000
    {-29554.6, -1669.0, 5078.0},     // 2005
    {-29496.57, -1586.42, 4944.26},  // 2010
    {-29441.46, -1501.77, 4795.99},  // 2015
    {-29404.8, -1450.9, 4652.5},     // 2020
};
// 2020 年之后的外推用 DG20/DH20（geopack.F 的 40 分支，只取 2、3 两项）。
constexpr double kDg2 = 5.7;
constexpr double kDg3 = 7.4;
constexpr double kDh2 = 0.0;
constexpr double kDh3 = -25.9;

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = 57.295779513;  // SUN_08 的 RAD 字面值

// SUN_08（geopack.F:340）：太阳位置四量。IYEAR 超出 [1901,2099] 时 Fortran
// 直接 RETURN（输出未定义），C++ 走拒绝——调用方只给 MIX 文件的真实日期。
struct SunPosition {
  double gst = 0.0;
  double slong = 0.0;
  double srasn = 0.0;
  double sdec = 0.0;
};

std::expected<SunPosition, std::string> SunPositionAt(int year, int iday,
                                                      int ihour, int minute,
                                                      int second) {
  if (year < 1901 || year > 2099) {
    return std::unexpected("SUN_08 年份超出 [1901,2099]");
  }
  const double fday =
      static_cast<double>(ihour * 3600 + minute * 60 + second) / 86400.0;
  const double dj =
      static_cast<double>(365 * (year - 1900) + (year - 1901) / 4 + iday) -
      0.5 + fday;
  const double t = dj / 36525.0;
  const double vl = std::fmod(279.696678 + 0.9856473354 * dj, 360.0);
  const double gst =
      std::fmod(279.690983 + 0.9856473354 * dj + 360.0 * fday + 180.0, 360.0) /
      kDeg;
  const double g = std::fmod(358.475845 + 0.985600267 * dj, 360.0) / kDeg;
  double slong = (vl + (1.91946 - 0.004789 * t) * std::sin(g) +
                  0.020094 * std::sin(2.0 * g)) /
                 kDeg;
  // 阈值与回减量字面值不同（6.2831853 对 6.283185307），照抄原文。
  if (slong > 6.2831853) slong -= 6.283185307;
  if (slong < 0.0) slong += 6.283185307;
  const double obliq = (23.45229 - 0.0130125 * t) / kDeg;
  const double sob = std::sin(obliq);
  const double slp = slong - 9.924e-5;
  const double sind = sob * std::sin(slp);
  const double cosd = std::sqrt(1.0 - sind * sind);
  const double sc = sind / cosd;
  SunPosition sun;
  sun.gst = gst;
  sun.slong = slong;
  sun.sdec = std::atan(sc);
  sun.srasn = 3.141592654 -
              std::atan2(std::cos(obliq) / sob * sc, -std::cos(slp) / cosd);
  return sun;
}

bool IsLeapYear(int year) {
  return year / 4 * 4 == year &&
         (year < 1582 || year / 100 * 100 != year || year / 400 * 400 == year);
}

}  // namespace

std::expected<void, std::string> RecalcGeopack(int year, int iday, int ihour,
                                               int minute, int second,
                                               GeopackState* state) {
  if (state == nullptr) return std::unexpected("RecalcGeopack 缺输出状态");
  // RECALC_08 的 IY 钳位（geopack.F:930-935 的 IY=IYEAR 加两处钳制）。
  int iy = year;
  if (iy < 1965) iy = 1965;
  if (iy > 2025) iy = 2025;
  const double frac =
      (static_cast<double>(iy) + static_cast<double>(iday - 1) / 365.25);
  // 偶极三项的历元插值/2020 后外推（geopack.F:936-1000 的分支结构，
  // G95 那一档起含 DG/DH 的只有 2020 外推；Schmidt 归一化对 2、3 两项恒为 1）。
  double g2 = 0.0;
  double g3 = 0.0;
  double h3 = 0.0;
  if (iy >= 2020) {
    const double dt = frac - 2020.0;
    g2 = kEpochs[11].g2 + kDg2 * dt;
    g3 = kEpochs[11].g3 + kDg3 * dt;
    h3 = kEpochs[11].h3 + kDh3 * dt;
  } else {
    const int slot = (iy - 1965) / 5;
    const double f2 = (frac - (1965.0 + 5.0 * slot)) / 5.0;
    const double f1 = 1.0 - f2;
    g2 = kEpochs[slot].g2 * f1 + kEpochs[slot + 1].g2 * f2;
    g3 = kEpochs[slot].g3 * f1 + kEpochs[slot + 1].g3 * f2;
    h3 = kEpochs[slot].h3 * f1 + kEpochs[slot + 1].h3 * f2;
  }
  const double g10 = -g2;
  const double g11 = g3;
  const double h11 = h3;
  const double sq = g11 * g11 + h11 * h11;
  const double sqq = std::sqrt(sq);
  const double sqr = std::sqrt(g10 * g10 + sq);
  const double sl0 = -h11 / sqq;
  const double cl0 = -g11 / sqq;
  const double st0 = sqq / sqr;
  const double ct0 = g10 / sqr;
  const double stcl = st0 * cl0;
  const double stsl = st0 * sl0;
  const double ctsl = ct0 * sl0;
  const double ctcl = ct0 * cl0;

  auto sun = SunPositionAt(iy, iday, ihour, minute, second);
  if (!sun) return std::unexpected(sun.error());
  const double gst = sun->gst;
  const double srasn = sun->srasn;
  const double sdec = sun->sdec;

  const double s1 = std::cos(srasn) * std::cos(sdec);
  const double s2 = std::sin(srasn) * std::cos(sdec);
  const double s3 = std::sin(sdec);

  // geopack.F:1129-1132 的 DJ/T/OBLIQ（字面 57.2957795 与 SUN_08 的 RAD 不同）。
  const double dj =
      static_cast<double>(365 * (iy - 1900) + (iy - 1901) / 4 + iday) - 0.5 +
      static_cast<double>(ihour * 3600 + minute * 60 + second) / 86400.0;
  const double t = dj / 36525.0;
  const double obliq = (23.45229 - 0.0130125 * t) / 57.2957795;
  const double dz1 = 0.0;
  const double dz2 = -std::sin(obliq);
  const double dz3 = std::cos(obliq);

  const double dy1 = dz2 * s3 - dz3 * s2;
  const double dy2 = dz3 * s1 - dz1 * s3;
  const double dy3 = dz1 * s2 - dz2 * s1;

  // VGSE 固定 (-400,0,0)：X 就是 S（geopack.F:536-538）。
  const double x1 = s1;
  const double x2 = s2;
  const double x3 = s3;

  const double cgst = std::cos(gst);
  const double sgst = std::sin(gst);
  const double dip1 = stcl * cgst - stsl * sgst;
  const double dip2 = stcl * sgst + stsl * cgst;
  const double dip3 = ct0;

  double y1 = dip2 * x3 - dip3 * x2;
  double y2 = dip3 * x1 - dip1 * x3;
  double y3 = dip1 * x2 - dip2 * x1;
  const double ylen = std::sqrt(y1 * y1 + y2 * y2 + y3 * y3);
  y1 /= ylen;
  y2 /= ylen;
  y3 /= ylen;

  const double z1 = x2 * y3 - x3 * y2;
  const double z2 = x3 * y1 - x1 * y3;
  const double z3 = x1 * y2 - x2 * y1;

  // E 矩阵、CFI/SFI、PSI：GEO→GSW→SM 两段旋转都不读，不算（见头文件注释）。
  state->sps = dip1 * x1 + dip2 * x2 + dip3 * x3;
  state->cps = std::sqrt(1.0 - state->sps * state->sps);

  state->a11 = x1 * cgst + x2 * sgst;
  state->a12 = -x1 * sgst + x2 * cgst;
  state->a13 = x3;
  state->a21 = y1 * cgst + y2 * sgst;
  state->a22 = -y1 * sgst + y2 * cgst;
  state->a23 = y3;
  state->a31 = z1 * cgst + z2 * sgst;
  state->a32 = -z1 * sgst + z2 * cgst;
  state->a33 = z3;
  (void)ctsl;
  (void)ctcl;
  return {};
}

std::expected<UtBreakdown, std::string> MjdToUt(double mjd) {
  // julian(idin=11)：jd2000=51544.5（MJD 纪元），id=MOD(11,10)=1 走 JD→日期。
  constexpr double kMjdEpoch = 51544.5;
  double jd = mjd - kMjdEpoch;
  // jepoch/bepoch 只写不读，跳过（无副作用）。
  jd += 0.5;
  // INT() 向零截断，jd<jd0 时 jd0=jd-1 再截断（dates.F:309-310）。
  int jd0 = static_cast<int>(jd);
  if (jd < jd0) jd0 = static_cast<int>(jd - 1.0);
  double frac = jd - jd0;
  int laps = 0;
  int idoy = jd0;
  while (std::abs(idoy) > 365) {
    laps += idoy / 366;
    int i = laps;
    if (laps > 0) i = laps - 1;
    const int j = i > -418 ? i : -418;
    int leap = i / 4 - j / 100 + j / 400;
    if (laps > 0) leap += 1;
    idoy = jd0 - laps * 365 - leap;
    if (laps <= -418) idoy -= 10;
  }
  int year = 2000 + laps;
  if (idoy < 0) {
    year -= 1;
    if (year == 1582) {
      idoy += 355;
      if (idoy < 0) year -= 1;
    }
  }
  const int leap = IsLeapYear(year) ? 1 : 0;
  if (idoy < 0) idoy = 365 + leap + idoy;
  if (idoy == 365 + leap) {
    idoy = 0;
    year += 1;
  }
  // julian 的 doy=idoy+1+frac（frac∈[0,1)），mjd2ut 再截断回整数：
  // date_doy 拿到的是 loop 值 +1。
  idoy += 1;
  // date_doy(id=1)：积日→月/日。idoy<1 或 >367-leap 时 Fortran STOP。
  if (idoy < 1 || idoy > 367 - leap) {
    return std::unexpected("MJD 积日超出 [1,367]，date_doy 拒绝");
  }
  int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  month_days[1] = 28 + leap;
  int month = 1;
  int day = idoy;
  if (year == 1582) {
    if (idoy > 355) {
      return std::unexpected("MJD 落在 1582 年的历法空隙里");
    }
    month_days[9] = 21;
  }
  while ((day - 1) / month_days[month - 1] >= 1) {
    day -= month_days[month - 1];
    ++month;
  }
  if (year == 1582 && month == 10 && day >= 5) day += 10;

  // hms_sod(id=1)：秒数→时/分/秒。rsec 初值不读，直接覆盖。
  const double rsod = (mjd - static_cast<long long>(mjd)) * 86400.0;
  const int hour = static_cast<int>(rsod / 3600.0);
  const int minute = static_cast<int>((rsod - 3600.0 * hour) / 60.0);
  const double second =
      rsod - 3600.0 * hour - 60.0 * static_cast<double>(minute);

  UtBreakdown out;
  out.year = year;
  out.doy = idoy;
  out.month = month;
  out.day = day;
  out.hour = hour;
  out.minute = minute;
  out.second = second;
  return out;
}

}  // namespace tiegcm
