#include "apex_math.h"

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

// WGS84 constants from geopack (convrt parameter block, copied verbatim).
constexpr double kFlatteningInverse = 298.25;
constexpr double kE2 = (2.0 - 1.0 / kFlatteningInverse) / kFlatteningInverse;
constexpr double kE4 = kE2 * kE2;
constexpr double kE6 = kE4 * kE2;
constexpr double kE8 = kE4 * kE4;
constexpr double kReqKm = 6378.16;  // Equatorial radius (note: distinct from re=6371.2)
constexpr double kOme2req = (1.0 - kE2) * kReqKm;
constexpr double kA21 =
    (512.0 * kE2 + 128.0 * kE4 + 60.0 * kE6 + 35.0 * kE8) / 1024.0;
constexpr double kA22 = (kE6 + kE8) / 32.0;
constexpr double kA23 = -3.0 * (4.0 * kE6 + 3.0 * kE8) / 256.0;
constexpr double kA41 = -(64.0 * kE4 + 48.0 * kE6 + 35.0 * kE8) / 1024.0;
constexpr double kA42 = (4.0 * kE4 + 2.0 * kE6 + kE8) / 16.0;
constexpr double kA43 = 15.0 * kE8 / 256.0;
constexpr double kA44 = -kE8 / 16.0;
constexpr double kA61 = 3.0 * (4.0 * kE6 + 5.0 * kE8) / 1024.0;
constexpr double kA62 = -3.0 * (kE6 + kE8) / 32.0;
constexpr double kA63 = 35.0 * (4.0 * kE6 + 3.0 * kE8) / 768.0;
constexpr double kA81 = -5.0 * kE8 / 2048.0;
constexpr double kA82 = 64.0 * kE8 / 2048.0;
constexpr double kA83 = -252.0 * kE8 / 2048.0;
constexpr double kA84 = 320.0 * kE8 / 2048.0;

}  // namespace

ApexDipoleGeometry MakeDipoleGeometry(const DipolePole& pole) {
  const double dtr = ApexDegreesToRadians();
  ApexDipoleGeometry dipole;
  dipole.colat_deg = pole.colat;
  dipole.elon_deg = pole.elon;
  dipole.ctp = std::cos(pole.colat * dtr);
  dipole.stp = std::sqrt(1.0 - dipole.ctp * dipole.ctp);
  return dipole;
}

CylindricalPoint GeodeticToCylindrical(double gdlat_deg, double alt_km) {
  const double dtr = ApexDegreesToRadians();
  const double sinlat = std::sin(gdlat_deg * dtr);
  const double coslat = std::sqrt(1.0 - sinlat * sinlat);
  const double d = std::sqrt(1.0 - kE2 * sinlat * sinlat);
  CylindricalPoint out;
  out.z_km = (alt_km + kOme2req / d) * sinlat;
  out.rho_km = (alt_km + kReqKm / d) * coslat;
  return out;
}

GeocentricPoint GeodeticToGeocentric(double gdlat_deg, double alt_km) {
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  const CylindricalPoint cyl = GeodeticToCylindrical(gdlat_deg, alt_km);
  GeocentricPoint out;
  out.r_km = std::sqrt(cyl.z_km * cyl.z_km + cyl.rho_km * cyl.rho_km);
  out.glat_deg = rtd * std::atan2(cyl.z_km, cyl.rho_km);
  return out;
}

GeodeticPoint CylindricalToGeodetic(double rho_km, double z_km) {
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  const double rkm = std::sqrt(z_km * z_km + rho_km * rho_km);
  const double scl = z_km / rkm;
  const double gclat = std::asin(scl) * rtd;
  const double ri = kReqKm / rkm;
  const double a2 = ri * (kA21 + ri * (kA22 + ri * kA23));
  const double a4 = ri * (kA41 + ri * (kA42 + ri * (kA43 + ri * kA44)));
  const double a6 = ri * (kA61 + ri * (kA62 + ri * kA63));
  const double a8 = ri * (kA81 + ri * (kA82 + ri * (kA83 + ri * kA84)));
  const double ccl = std::sqrt(1.0 - scl * scl);
  const double s2cl = 2.0 * scl * ccl;
  const double c2cl = 2.0 * ccl * ccl - 1.0;
  const double s4cl = 2.0 * s2cl * c2cl;
  const double c4cl = 2.0 * c2cl * c2cl - 1.0;
  const double s8cl = 2.0 * s4cl * c4cl;
  const double s6cl = s2cl * c4cl + c2cl * s4cl;
  const double dltcl = s2cl * a2 + s4cl * a4 + s6cl * a6 + s8cl * a8;
  GeodeticPoint out;
  out.gdlat_deg = dltcl * rtd + gclat;
  const double sgl = std::sin(out.gdlat_deg * dtr);
  out.alt_km =
      rkm * std::cos(dltcl) - kReqKm * std::sqrt(1.0 - kE2 * sgl * sgl);
  return out;
}

namespace {

// Spherical harmonic synthesis from feldg (shared by iflag=1/2; iflag=3 only
// swaps babs for potential in the final step).
// nmax=13 is hardcoded (module parameter); g/h each have 196 entries (kApexCoefSize).
struct CartVec {
  double x = 0.0, y = 0.0, z = 0.0;
};

CartVec FeldgCore(double xxx, double yyy, double zzz,
                  const std::array<double, kApexCoefSize>& g) {
  constexpr int kNmax = 13;
  constexpr int kIhmax = kNmax * kNmax + 1;      // 170
  constexpr int kLast = kIhmax + kNmax + kNmax;  // 196
  constexpr int kImax = kNmax + kNmax - 1;       // 25
  std::array<double, kApexCoefSize> h{};
  std::array<double, kApexCoefSize> gg{};
  const double rq = 1.0 / (xxx * xxx + yyy * yyy + zzz * zzz);
  const double xi1 = xxx * rq;
  const double xi2 = yyy * rq;
  const double xi3 = zzz * rq;
  for (int i = 0; i < kLast; ++i)
    gg[static_cast<std::size_t>(i)] = g[static_cast<std::size_t>(i)];
  for (int i = kIhmax - 1; i < kLast; ++i) {
    h[static_cast<std::size_t>(i)] = gg[static_cast<std::size_t>(i)];
  }
  int mk = 3;
  if (kImax == 1) mk = 1;
  for (int k = 1; k <= mk; k += 2) {
    int i = kImax;
    int ih = kIhmax;
    while (true) {
      const int il = ih - i;
      const double f = 2.0 / static_cast<double>(i - k + 2);
      const double x = xi1 * f;
      const double y = xi2 * f;
      const double z = xi3 * (f + f);
      i -= 2;
      // Fortran 1-based indices shifted by -1: h(il)->h[il-1], h(ih)->h[ih-1], etc.
      const int il0 = il - 1;
      const int ih0 = ih - 1;
      if (i < 1) {
        h[il0] = gg[il0] + z * h[ih0] + 2.0 * (x * h[ih0 + 1] + y * h[ih0 + 2]);
      } else if (i == 1) {
        h[il0 + 2] = gg[il0 + 2] + z * h[ih0 + 2] + x * h[ih0 + 4] -
                     y * (h[ih0 + 3] + h[ih0]);
        h[il0 + 1] = gg[il0 + 1] + z * h[ih0 + 1] + y * h[ih0 + 4] +
                     x * (h[ih0 + 3] - h[ih0]);
        h[il0] = gg[il0] + z * h[ih0] + 2.0 * (x * h[ih0 + 1] + y * h[ih0 + 2]);
      } else {
        for (int m = 3; m <= i; m += 2) {
          const int ihm = ih + m;
          const int ilm = il + m;
          const int ihm0 = ihm - 1;
          const int ilm0 = ilm - 1;
          h[ilm0 + 1] = gg[ilm0 + 1] + z * h[ihm0 + 1] +
                        x * (h[ihm0 + 3] - h[ihm0 - 1]) -
                        y * (h[ihm0 + 2] + h[ihm0 - 2]);
          h[ilm0] = gg[ilm0] + z * h[ihm0] + x * (h[ihm0 + 2] - h[ihm0 - 2]) +
                    y * (h[ihm0 + 3] + h[ihm0 - 1]);
        }
        h[il0 + 2] = gg[il0 + 2] + z * h[ih0 + 2] + x * h[ih0 + 4] -
                     y * (h[ih0 + 3] + h[ih0]);
        h[il0 + 1] = gg[il0 + 1] + z * h[ih0 + 1] + y * h[ih0 + 4] +
                     x * (h[ih0 + 3] - h[ih0]);
        h[il0] = gg[il0] + z * h[ih0] + 2.0 * (x * h[ih0 + 1] + y * h[ih0 + 2]);
      }
      ih = il;
      if (i < k) break;
    }
  }
  const double s = 0.5 * h[0] + 2.0 * (h[1] * xi3 + h[2] * xi1 + h[3] * xi2);
  const double t = (rq + rq) * std::sqrt(rq);
  CartVec b;
  b.x = t * (h[2] - s * xxx);
  b.y = t * (h[3] - s * yyy);
  b.z = t * (h[1] - s * zzz);
  return b;
}

}  // namespace

GeoField IgrfGeodetic(double gdlat_deg, double glon_deg, double alt_km,
                      const std::array<double, kApexCoefSize>& gb) {
  const double dtr = ApexDegreesToRadians();
  const double rlat = gdlat_deg * dtr;
  const double ct = std::sin(rlat);
  const double st = std::cos(rlat);
  const double rlon = glon_deg * dtr;
  const double cp = std::cos(rlon);
  const double sp = std::sin(rlon);
  double x_km = 0.0, y_km = 0.0, z_km = 0.0;
  GeoToCartesian(gdlat_deg, glon_deg, alt_km, &x_km, &y_km, &z_km);
  constexpr double kRe = 6371.2;
  const CartVec b = FeldgCore(x_km / kRe, y_km / kRe, z_km / kRe, gb);
  const double babs = std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
  GeoField out;
  const double beast = b.y * cp - b.x * sp;
  const double brho = b.y * sp + b.x * cp;
  out.east = beast;
  out.north = b.z * st - brho * ct;
  out.down = -b.z * ct - brho * st;
  out.magnitude = babs;
  return out;
}

CartField IgrfCartesian(double x_re, double y_re, double z_re,
                        const std::array<double, kApexCoefSize>& gb) {
  const CartVec b = FeldgCore(x_re, y_re, z_re, gb);
  CartField out;
  out.x = b.x;
  out.y = b.y;
  out.z = b.z;
  out.magnitude = std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
  return out;
}

double IgrfPotential(double x_re, double y_re, double z_re,
                     const std::array<double, kApexCoefSize>& gv) {
  const CartVec b = FeldgCore(x_re, y_re, z_re, gv);
  constexpr double kRe = 6371.2;
  return (b.x * x_re + b.y * y_re + b.z * z_re) * kRe * 0.1;
}

DipoleApexApprox DipoleApex(double gdlat_deg, double gdlon_deg, double alt_km,
                            double bnorth, double beast, double bdown,
                            const ApexDipoleGeometry& dipole) {
  const double bhor = std::sqrt(bnorth * bnorth + beast * beast);
  DipoleApexApprox out;
  if (bhor == 0.0) {
    out.alon = 0.0;
    out.a = 1.0e34;
    return out;
  }
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  const double cottd = bdown * 0.5 / bhor;
  const double std_ = 1.0 / std::sqrt(1.0 + cottd * cottd);
  const double ctd = cottd * std_;
  const double sb = -beast / bhor;
  const double cb = -bnorth / bhor;
  // Note: Fortran stores sin in ctg and cos in stg; counterintuitive, kept verbatim.
  const double ctg = std::sin(gdlat_deg * dtr);
  const double stg = std::cos(gdlat_deg * dtr);
  const double ang = (gdlon_deg - dipole.elon_deg) * dtr;
  const double sang = std::sin(ang);
  const double cang = std::cos(ang);
  const double cte = ctg * std_ + stg * ctd * cb;
  const double ste = std::sqrt(1.0 - cte * cte);
  const double sa = sb * ctd / ste;
  const double ca = (std_ * stg - ctd * ctg * cb) / ste;
  const double capang = ca * cang - sa * sang;
  const double sapang = ca * sang + sa * cang;
  const double stfcpa = ste * dipole.ctp * capang - cte * dipole.stp;
  const double stfspa = sapang * ste;
  out.alon = std::atan2(stfspa, stfcpa) * rtd;
  // Note: r uses re=6371.2 (module parameter), while a's denominator uses req=6378.16.
  constexpr double kRe = 6371.2;
  constexpr double kReq = 6378.16;
  const double r = alt_km + kRe;
  const double ha = alt_km + r * cottd * cottd;
  out.a = 1.0 + ha / kReq;
  return out;
}

int ItraceStep(TracerState* state) {
  int iapx = 1;
  const double b[3] = {state->bx, state->by, state->bz};
  for (int i = 0; i < 3; ++i)
    state->yploc[i][3] = state->sgn * b[i] / state->bb;
  const auto rdus = [](double d, double e, double f) {
    return std::sqrt(d * d + e * e + f * f);
  };
  auto yploc_at = [&](int i, int j) -> double& {
    return state
        ->yploc[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
  };
  if (state->nstp > 7) {
    for (int i = 0; i < 3; ++i) {
      state->yapx[i][0] = state->yapx[i][1];
      state->yapx[i][1] = state->y[i];
      state->yp[i] = state->y[i];
      const double term = 55.0 * yploc_at(i, 3) - 59.0 * yploc_at(i, 2) +
                          37.0 * yploc_at(i, 1) - 9.0 * yploc_at(i, 0);
      state->y[i] = state->yp[i] + state->d24 * term;
      state->yapx[i][2] = state->y[i];
      for (int j = 0; j < 3; ++j) yploc_at(i, j) = yploc_at(i, j + 1);
    }
    const double rc = rdus(state->y[0], state->y[1], state->y[2]);
    const double rp = rdus(state->yp[0], state->yp[1], state->yp[2]);
    if (rc < rp) iapx = 2;
    return iapx;
  }
  for (int i = 0; i < 3; ++i) {
    switch (state->nstp) {
      case 1:
        state->d2 = state->ds / 2.0;
        state->d6 = state->ds / 6.0;
        state->d12 = state->ds / 12.0;
        state->d24 = state->ds / 24.0;
        yploc_at(i, 0) = yploc_at(i, 3);
        state->yp[i] = state->y[i];
        state->yapx[i][0] = state->y[i];
        state->y[i] = state->yp[i] + state->ds * yploc_at(i, 0);
        break;
      case 2:
        yploc_at(i, 1) = yploc_at(i, 3);
        state->y[i] =
            state->yp[i] + state->d2 * (yploc_at(i, 1) + yploc_at(i, 0));
        break;
      case 3:
        state->y[i] =
            state->yp[i] + state->d6 * (2.0 * yploc_at(i, 3) + yploc_at(i, 1) +
                                        3.0 * yploc_at(i, 0));
        break;
      case 4:
        yploc_at(i, 1) = yploc_at(i, 3);
        state->yapx[i][1] = state->y[i];
        state->yp[i] = state->y[i];
        state->y[i] =
            state->yp[i] + state->d2 * (3.0 * yploc_at(i, 1) - yploc_at(i, 0));
        break;
      case 5:
        state->y[i] =
            state->yp[i] + state->d12 * (5.0 * yploc_at(i, 3) +
                                         8.0 * yploc_at(i, 1) - yploc_at(i, 0));
        break;
      case 6:
        yploc_at(i, 2) = yploc_at(i, 3);
        state->yp[i] = state->y[i];
        state->yapx[i][2] = state->y[i];
        state->y[i] = state->yp[i] + state->d12 * (23.0 * yploc_at(i, 2) -
                                                   16.0 * yploc_at(i, 1) +
                                                   5.0 * yploc_at(i, 0));
        break;
      case 7:
        state->yapx[i][0] = state->yapx[i][1];
        state->yapx[i][1] = state->yapx[i][2];
        state->y[i] =
            state->yp[i] +
            state->d24 * (9.0 * yploc_at(i, 3) + 19.0 * yploc_at(i, 2) -
                          5.0 * yploc_at(i, 1) + yploc_at(i, 0));
        state->yapx[i][2] = state->y[i];
        break;
      default:
        return -1;
    }
  }
  if (state->nstp == 6 || state->nstp == 7) {
    const double rc =
        rdus(state->yapx[0][2], state->yapx[1][2], state->yapx[2][2]);
    const double rp =
        rdus(state->yapx[0][1], state->yapx[1][1], state->yapx[2][1]);
    if (rc < rp) iapx = 2;
  }
  return iapx;
}

std::expected<ApexCrossing, std::string> FindApex(
    const double yapx[3][3], double alt_km, double zmag,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole) {
  const double rtd = ApexRadiansToDegrees();
  const double dtr = ApexDegreesToRadians();
  double z[3] = {0.0, 0.0, 0.0};
  double ht[3] = {0.0, 0.0, 0.0};
  double yloc[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < 3; ++i) {
    const double rho =
        std::sqrt(yapx[0][i] * yapx[0][i] + yapx[1][i] * yapx[1][i]);
    const GeodeticPoint gp = CylindricalToGeodetic(rho, yapx[2][i]);
    const double gdln = rtd * std::atan2(yapx[1][i], yapx[0][i]);
    ht[i] = gp.alt_km;
    const GeoField field = IgrfGeodetic(gp.gdlat_deg, gdln, ht[i], gb);
    z[i] = field.down;
  }
  for (int i = 0; i < 3; ++i) {
    yloc[i] =
        QuadInterp(z[0], z[1], z[2], yapx[i][0], yapx[i][1], yapx[i][2], 0.0);
  }
  double xinter = QuadInterp(z[0], z[1], z[2], ht[0], ht[1], ht[2], 0.0);
  xinter = std::max(alt_km, xinter);
  constexpr double kReq = 6378.16;
  const double a = (kReq + xinter) / kReq;
  if (a < 1.0) {
    return std::unexpected("fndapx: a < 1");
  }
  ApexCrossing out;
  out.a = a;
  const double rasq = rtd * std::acos(std::sqrt(1.0 / a));
  out.alat = (zmag < 0.0 ? -rasq : rasq);
  const double xlon = std::atan2(yloc[1], yloc[0]);
  const double ang = xlon - dipole.elon_deg * dtr;
  const double cang = std::cos(ang);
  const double sang = std::sin(ang);
  const double r =
      std::sqrt(yloc[0] * yloc[0] + yloc[1] * yloc[1] + yloc[2] * yloc[2]);
  const double cte = yloc[2] / r;
  const double ste = std::sqrt(1.0 - cte * cte);
  const double stfcpa = ste * dipole.ctp * cang - cte * dipole.stp;
  const double stfspa = sang * ste;
  out.alon = std::atan2(stfspa, stfcpa) * rtd;
  return out;
}

DipolePole DipolePoleFromGb(double g2, double g3, double g4) {
  const double rtd = ApexRadiansToDegrees();
  constexpr double kReKm = 6371.2;
  const double gpl = std::sqrt(g2 * g2 + g3 * g3 + g4 * g4);
  const double ctp = g2 / gpl;
  DipolePole pole;
  pole.colat = std::acos(ctp) * rtd;
  pole.elon = std::atan2(g4, g3) * rtd;
  pole.vp = 0.2 * gpl * kReKm;
  return pole;
}

std::expected<SubsolarPoint, std::string> SubsolarPointAt(int year,
                                                          int day_of_year,
                                                          int hour, int minute,
                                                          double second) {
  constexpr int kMinYear = 1601;
  constexpr int kMaxYear = 2100;
  constexpr double kD2r = 0.0174532925199432957692369076847;
  constexpr double kR2d = 57.2957795130823208767981548147;
  if (year < kMinYear) {
    return std::unexpected("subsol 年份早于 1601");
  }
  if (year > kMaxYear) {
    return std::unexpected("subsol 年份晚于 2100");
  }
  const int yr = year - 2000;
  int nleap = (year - 1601) / 4 - 99;
  if (year <= 1900) {
    const int ncent = (year - kMinYear) / 100;
    nleap += 3 - ncent;
  }
  const double l0 =
      -79.549 + (-0.238699 * (yr - 4 * nleap) + 3.08514e-2 * nleap);
  const double g0 =
      -2.472 + (-0.2558905 * (yr - 4 * nleap) - 3.79617e-2 * nleap);
  const double ut = static_cast<double>(hour * 3600 + minute * 60) + second;
  const double df = (ut / 86400.0 - 1.5) + day_of_year;
  const double lf = 0.9856474 * df;
  const double gf = 0.9856003 * df;
  const double l = l0 + lf;
  const double g = g0 + gf;
  const double grad = g * kD2r;
  const double lambda =
      l + 1.915 * std::sin(grad) + 0.020 * std::sin(2.0 * grad);
  const double lamrad = lambda * kD2r;
  const double sinlam = std::sin(lamrad);
  const double n = df + 365.0 * yr + static_cast<double>(nleap);
  const double epsilon = 23.439 - 4.0e-7 * n;
  const double epsrad = epsilon * kD2r;
  const double alpha =
      std::atan2(std::cos(epsrad) * sinlam, std::cos(lamrad)) * kR2d;
  const double delta = std::asin(std::sin(epsrad) * sinlam) * kR2d;
  SubsolarPoint point;
  point.lat_deg = delta;
  const double etdeg = l - alpha;
  const long nrot = std::lround(etdeg / 360.0);
  const double wrapped_et = etdeg - static_cast<double>(360 * nrot);
  const double aptime = ut / 240.0 + wrapped_et;
  double lon = 180.0 - aptime;
  const long nrot_lon = std::lround(lon / 360.0);
  lon -= static_cast<double>(360 * nrot_lon);
  point.lon_deg = lon;
  return point;
}

double SoloGmlon(double xlat_deg, double xlon_deg, double colat_deg,
                 double elon_deg) {
  constexpr double kRtod = 5.72957795130823e1;
  constexpr double kDtor = 1.745329251994330e-2;
  const double ctp = std::cos(colat_deg * kDtor);
  const double stp = std::sqrt(1.0 - ctp * ctp);
  const double ang = (xlon_deg - elon_deg) * kDtor;
  const double cang = std::cos(ang);
  const double sang = std::sin(ang);
  const double cte = std::sin(xlat_deg * kDtor);
  const double ste = std::sqrt(1.0 - cte * cte);
  const double stfcpa = ste * ctp * cang - cte * stp;
  const double stfspa = sang * ste;
  return std::atan2(stfspa, stfcpa) * kRtod;
}

TrilinResult Trilinear(const double u[8], double xi, double yj, double zk) {
  const double omxi = 1.0 - xi;
  const double omyj = 1.0 - yj;
  const double omzk = 1.0 - zk;
  // Fortran column-major: u(1,1,1) at index 0, u(2,1,1) at 1, u(1,2,1) at 2, ...
  const double u000 = u[0], u100 = u[1], u010 = u[2], u110 = u[3];
  const double u001 = u[4], u101 = u[5], u011 = u[6], u111 = u[7];
  TrilinResult out;
  out.fu = u000 * omxi * omyj * omzk + u100 * xi * omyj * omzk +
           u010 * omxi * yj * omzk + u001 * omxi * omyj * zk +
           u110 * xi * yj * omzk + u101 * xi * omyj * zk +
           u011 * omxi * yj * zk + u111 * xi * yj * zk;
  out.dfudx = (u100 - u000) * omyj * omzk + (u110 - u010) * yj * omzk +
              (u101 - u001) * omyj * zk + (u111 - u011) * yj * zk;
  out.dfudy = (u010 - u000) * omxi * omzk + (u110 - u100) * xi * omzk +
              (u011 - u001) * omxi * zk + (u111 - u101) * xi * zk;
  out.dfudz = (u001 - u000) * omxi * omyj + (u101 - u100) * xi * omyj +
              (u011 - u010) * omxi * yj + (u111 - u110) * xi * yj;
  return out;
}

namespace {
// Element (i,j,k) of C-order [lat][lon][alt] table (i=lon, j=lat, k=alt, 0-based).
inline double TableAt(const std::vector<double>& t, int nlon, int nalt, int i,
                      int j, int k) {
  return t[(static_cast<std::size_t>(j) * nlon + i) * nalt + k];
}
}  // namespace

std::expected<InterpResult, std::string> InterpField(
    const std::vector<double>& x, const std::vector<double>& y,
    const std::vector<double>& z, const std::vector<double>& v, int nlat,
    int nlon, int nalt, const std::vector<double>& gplat,
    const std::vector<double>& gplon, const std::vector<double>& gpalt,
    double glat_deg, double glon_deg, double alt_km) {
  const double rtd = ApexRadiansToDegrees();
  constexpr double kReKm = 6371.2;
  // Reject empty or undersized tables immediately: callers before Setup (e.g. Mall)
  // pass zero-sized tables and must not reach front()/indexing below.
  if (nlat < 2 || nlon < 2 || nalt < 2 ||
      gplat.size() < static_cast<std::size_t>(nlat) ||
      gplon.size() < static_cast<std::size_t>(nlon) ||
      gpalt.size() < static_cast<std::size_t>(nalt) ||
      x.size() < static_cast<std::size_t>(nlat) * nlon * nalt ||
      y.size() < static_cast<std::size_t>(nlat) * nlon * nalt ||
      z.size() < static_cast<std::size_t>(nlat) * nlon * nalt ||
      v.size() < static_cast<std::size_t>(nlat) * nlon * nalt) {
    return std::unexpected("intrp: 网格为空或尺寸不足");
  }
  double glonloc = glon_deg;
  if (glonloc < gplon.front()) glonloc += 360.0;
  if (glonloc > gplon.back()) glonloc -= 360.0;
  (void)glonloc;  // Original computes glonloc but brackets with raw glon: preserve verbatim.
  int lat0 = -1;
  double xi = 0.0, dlat = 0.0;
  for (int i = 0; i + 1 < nlat; ++i) {
    if (glat_deg >= gplat[static_cast<std::size_t>(i)] &&
        glat_deg <= gplat[static_cast<std::size_t>(i + 1)]) {
      lat0 = i;
      dlat = gplat[static_cast<std::size_t>(i + 1)] -
             gplat[static_cast<std::size_t>(i)];
      xi = (glat_deg - gplat[static_cast<std::size_t>(i)]) / dlat;
      break;
    }
  }
  int lon0 = -1;
  double yj = 0.0, dlon = 0.0;
  for (int j = 0; j + 1 < nlon; ++j) {
    if (glon_deg >= gplon[static_cast<std::size_t>(j)] &&
        glon_deg <= gplon[static_cast<std::size_t>(j + 1)]) {
      lon0 = j;
      dlon = gplon[static_cast<std::size_t>(j + 1)] -
             gplon[static_cast<std::size_t>(j)];
      yj = (glon_deg - gplon[static_cast<std::size_t>(j)]) / dlon;
      break;
    }
  }
  if (lat0 < 0) return std::unexpected("intrp: 纬度无包围盒");
  int k0 = -1;
  double zk = 0.0, diht = 0.0, hti = 0.0;
  for (int k = 0; k + 1 < nalt; ++k) {
    if (alt_km >= gpalt[static_cast<std::size_t>(k)] &&
        alt_km <= gpalt[static_cast<std::size_t>(k + 1)]) {
      k0 = k;
      hti = kReKm / (kReKm + alt_km);
      diht = kReKm / (kReKm + gpalt[static_cast<std::size_t>(k + 1)]) -
             kReKm / (kReKm + gpalt[static_cast<std::size_t>(k)]);
      zk = (hti - kReKm / (kReKm + gpalt[static_cast<std::size_t>(k)])) / diht;
      break;
    }
  }
  if (k0 < 0) return std::unexpected("intrp: 高度无包围盒");
  // box(t, lat, lon, k): u's 1st dim runs along latitude (xi) and 2nd along
  // longitude (yj), matching Fortran's xarray(i0:i0+1,j0:j0+1,k0:k0+1) elementwise.
  // TableAt(t,nlon,nalt,lon,lat,k) uses C-order [lat][lon][alt].
  auto box = [&](const std::vector<double>& t, int lat, int lon, int kk0,
                 double* f, double* dfdn, double* dfde, double* dfdd) {
    double u[8];
    for (int kk = 0; kk < 2; ++kk)
      for (int jj = 0; jj < 2; ++jj)
        for (int ii = 0; ii < 2; ++ii)
          u[ii + 2 * jj + 4 * kk] =
              TableAt(t, nlon, nalt, lon + jj, lat + ii, kk0 + kk);
    const TrilinResult r = Trilinear(u, xi, yj, zk);
    *f = r.fu;
    *dfdn = r.dfudx;
    *dfde = r.dfudy;
    *dfdd = r.dfudz;
  };
  InterpResult out;
  double dfxdn = 0, dfxde = 0, dfxdd = 0;
  double dfydn = 0, dfyde = 0, dfydd = 0;
  double dfzdn = 0, dfzde = 0, dfzdd = 0;
  double dfvdn = 0, dfvde = 0, dfvdd = 0;
  box(x, lat0, lon0, k0, &out.fx, &dfxdn, &dfxde, &dfxdd);
  out.dfxdth = -dfxdn * rtd / dlat;
  out.dfxdln = dfxde * rtd / dlon;
  out.dfxdh = -hti * hti * dfxdd / (kReKm * diht);
  box(y, lat0, lon0, k0, &out.fy, &dfydn, &dfyde, &dfydd);
  out.dfydth = -dfydn * rtd / dlat;
  out.dfydln = dfyde * rtd / dlon;
  out.dfydh = -hti * hti * dfydd / (kReKm * diht);
  box(z, lat0, lon0, k0, &out.fz, &dfzdn, &dfzde, &dfzdd);
  out.dfzdth = -dfzdn * rtd / dlat;
  out.dfzdln = dfzde * rtd / dlon;
  out.dfzdh = -hti * hti * dfzdd / (kReKm * diht);
  box(v, lat0, lon0, k0, &out.fv, &dfvdn, &dfvde, &dfvdd);
  out.dfvdth = -dfvdn * rtd / dlat;
  out.dfvdln = dfvde * rtd / dlon;
  out.dfvdh = -hti * hti * dfvdd / (kReKm * diht);
  if (nlat < 3) return out;
  // Polar fix: adjust only the longitude-derivative column (present for x/y/v,
  // absent for z—matching original).
  auto polar = [&](const std::vector<double>& t) {
    double dm = 0, ddn = 0, dde = 0, ddd = 0;
    box(t, lat0, lon0, k0, &dm, &ddn, &dde, &ddd);
    return dde;
  };
  if (glat_deg < dlat - 90.0) {
    const double fac = 0.5 * xi;
    const double omfac = 1.0 - fac;
    xi -= 1.0;
    // Matches Fortran i0=i0+1 (0-based +1 as well, shifting the lat box up by one cell).
    ++lat0;
    out.dfxdln = out.dfxdln * omfac + fac * polar(x) * rtd / dlon;
    out.dfydln = out.dfydln * omfac + fac * polar(y) * rtd / dlon;
    out.dfvdln = out.dfvdln * omfac + fac * polar(v) * rtd / dlon;
  }
  if (glat_deg > 90.0 - dlat) {
    const double fac = 0.5 * (1.0 - xi);
    const double omfac = 1.0 - fac;
    xi += 1.0;
    --lat0;
    out.dfxdln = out.dfxdln * omfac + fac * polar(x) * rtd / dlon;
    out.dfydln = out.dfydln * omfac + fac * polar(y) * rtd / dlon;
    out.dfvdln = out.dfvdln * omfac + fac * polar(v) * rtd / dlon;
  }
  return out;
}

ApexField AddDipole(ApexField field, double glat_deg, double glon_deg,
                    const ApexDipoleGeometry& dipole) {
  const double dtr = ApexDegreesToRadians();
  const double cph = std::cos((glon_deg - dipole.elon_deg) * dtr);
  const double sph = std::sin((glon_deg - dipole.elon_deg) * dtr);
  // Naming pitfall (same as in dipapx): cth=sin, sth=cos. Kept verbatim.
  const double cth = std::sin(glat_deg * dtr);
  const double sth = std::cos(glat_deg * dtr);
  const double ctm = dipole.ctp * cth + dipole.stp * sth * cph;
  // Next four lines must be left-associative two-step add/sub (bit-identical to
  // Fortran evaluation order): `a += b - c` evaluates (b-c) first, whereas
  // original is ((a+b)-c).
  field.fx = field.fx + sth * dipole.ctp * cph - cth * dipole.stp;
  field.fy += sth * sph;
  field.fz += ctm;
  field.fv -= ctm;
  field.dfxdth = field.dfxdth + dipole.ctp * cth * cph + dipole.stp * sth;
  field.dfydth += cth * sph;
  field.dfzdth = field.dfzdth - dipole.ctp * sth + dipole.stp * cth * cph;
  field.dfvdth = field.dfvdth + dipole.ctp * sth - dipole.stp * cth * cph;
  field.dfxdln += -dipole.ctp * sth * sph;
  field.dfydln += sth * cph;
  field.dfzdln += -dipole.stp * sth * sph;
  field.dfvdln += dipole.stp * sth * sph;
  return field;
}

std::expected<TracedPoint, std::string> TraceFieldLine(
    double gdlat_deg, double gdlon_deg, double alt_km,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole) {
  constexpr int kMaxStep = 200;
  constexpr double kReKm = 6371.2;
  // convrt(iflag=2): starting geocentric latitude and radius; singml/cgml2 set step size.
  const GeocentricPoint geo = GeodeticToGeocentric(gdlat_deg, alt_km);
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  const double singml = dipole.ctp * std::sin(geo.glat_deg * dtr) +
                        dipole.stp * std::cos(geo.glat_deg * dtr) *
                            std::cos((gdlon_deg - dipole.elon_deg) * dtr);
  const double cgml2 = std::max(0.25, 1.0 - singml * singml);
  const double ds = 0.06 * geo.r_km / cgml2 - 370.0;
  TracerState state;
  state.sgn = 1.0;
  state.ds = ds;
  state.nstp = 0;
  GeoToCartesian(gdlat_deg, gdlon_deg, alt_km, &state.y[0], &state.y[1],
                 &state.y[2]);
  // Starting field determines trace direction (linapx feldg(iflag=1) + sign(1,-zmag)).
  const GeoField start = IgrfGeodetic(gdlat_deg, gdlon_deg, alt_km, gb);
  if (!(start.magnitude > 0.0) || !std::isfinite(start.magnitude)) {
    return std::unexpected("linapx: 起点场强非正或非有限");
  }
  if (start.down > 0.0) state.sgn = -1.0;
  for (int step = 0; step < kMaxStep; ++step) {
    const CartField b = IgrfCartesian(state.y[0] / kReKm, state.y[1] / kReKm,
                                      state.y[2] / kReKm, gb);
    if (!(b.magnitude > 0.0) || !std::isfinite(b.magnitude)) {
      return std::unexpected("linapx: 步中场强非正或非有限");
    }
    state.bx = b.x;
    state.by = b.y;
    state.bz = b.z;
    state.bb = b.magnitude;
    state.nstp += 1;
    if (state.nstp >= kMaxStep) {
      // maxs fallback: dipapx approximation + alat formula (verbatim from linapx).
      const double rho =
          std::sqrt(state.y[0] * state.y[0] + state.y[1] * state.y[1]);
      const GeodeticPoint gp = CylindricalToGeodetic(rho, state.y[2]);
      const double xlon = rtd * std::atan2(state.y[1], state.y[0]);
      const GeoField bf = IgrfGeodetic(gp.gdlat_deg, xlon, gp.alt_km, gb);
      const DipoleApexApprox approx = DipoleApex(
          gp.gdlat_deg, xlon, gp.alt_km, bf.north, bf.east, bf.down, dipole);
      TracedPoint out;
      out.aht = approx.a;
      out.alat = -state.sgn * rtd * std::acos(std::sqrt(1.0 / approx.a));
      out.alon = approx.alon;
      out.xmag = bf.north;
      out.ymag = bf.east;
      out.zmag = bf.down;
      out.fmag = bf.magnitude;
      return out;
    }
    const int iapx = ItraceStep(&state);
    if (iapx == 2) {
      auto cross = FindApex(state.yapx, alt_km, start.down, gb, dipole);
      if (!cross) return std::unexpected(cross.error());
      TracedPoint out;
      out.aht = cross->a;
      out.alat = cross->alat;
      out.alon = cross->alon;
      out.xmag = start.north;
      out.ymag = start.east;
      out.zmag = start.down;
      out.fmag = start.magnitude;
      return out;
    }
  }
  return std::unexpected("linapx: 200 步内未越过 apex 且未触发 maxs");
}

std::expected<ApexTables, std::string> BuildApexTables(
    const std::array<double, kApexCoefSize>& gb,
    const std::array<double, kApexCoefSize>& gv,
    const ApexDipoleGeometry& dipole, double vp,
    const std::vector<double>& gplat, const std::vector<double>& gplon,
    const std::vector<double>& gpalt) {
  const int nlat = static_cast<int>(gplat.size());
  const int nlon = static_cast<int>(gplon.size());
  const int nalt = static_cast<int>(gpalt.size());
  if (nlat < 3 || nlon < 1 || nalt < 1) {
    return std::unexpected("BuildApexTables: 网格太小");
  }
  const double dtr = ApexDegreesToRadians();
  constexpr double kRe = 6371.2;
  constexpr double kReq = 6378.16;
  constexpr double kGlatLim = 89.9;
  constexpr double kPrecise = 7.6e-11;
  const double pola = 90.0 - std::sqrt(kPrecise) * ApexRadiansToDegrees();
  const double reqore = kReq / kRe;
  const double rqorm1 = reqore - 1.0;
  ApexTables t;
  t.nlat = nlat;
  t.nlon = nlon;
  t.nalt = nalt;
  t.glat = gplat;
  t.glon = gplon;
  t.galt = gpalt;
  const std::size_t npoint =
      static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon) * nalt;
  t.x.assign(npoint, 0.0);
  t.y.assign(npoint, 0.0);
  t.z.assign(npoint, 0.0);
  t.v.assign(npoint, 0.0);
  auto at = [&](int j, int i, int k) -> std::size_t {
    return (static_cast<std::size_t>(j) * static_cast<std::size_t>(nlon) +
            static_cast<std::size_t>(i)) *
               static_cast<std::size_t>(nalt) +
           static_cast<std::size_t>(k);
  };
  for (int j = 0; j < nlat; ++j) {
    const double ct = std::sin(gplat[static_cast<std::size_t>(j)] * dtr);
    const double st = std::cos(gplat[static_cast<std::size_t>(j)] * dtr);
    const bool kpol = std::abs(gplat[static_cast<std::size_t>(j)]) > pola;
    for (int i = 0; i < nlon; ++i) {
      if (kpol && i > 0) {
        for (int k = 0; k < nalt; ++k) {
          t.x[at(j, i, k)] = t.x[at(j, 0, k)];
          t.y[at(j, i, k)] = t.y[at(j, 0, k)];
          t.z[at(j, i, k)] = t.z[at(j, 0, k)];
          t.v[at(j, i, k)] = t.v[at(j, 0, k)];
        }
        continue;
      }
      const double cp = std::cos(
          (gplon[static_cast<std::size_t>(i)] - dipole.elon_deg) * dtr);
      const double sp = std::sin(
          (gplon[static_cast<std::size_t>(i)] - dipole.elon_deg) * dtr);
      const double ctm = dipole.ctp * ct + dipole.stp * st * cp;
      const double stmcpm = st * dipole.ctp * cp - ct * dipole.stp;
      const double stmspm = st * sp;
      for (int k = 0; k < nalt; ++k) {
        const double gdlat = gplat[static_cast<std::size_t>(j)];
        const double gdlon = gplon[static_cast<std::size_t>(i)];
        const double alt = gpalt[static_cast<std::size_t>(k)];
        auto traced = TraceFieldLine(gdlat, gdlon, alt, gb, dipole);
        if (!traced) return std::unexpected(traced.error());
        double xkm = 0.0, ykm = 0.0, zkm = 0.0;
        GeoToCartesian(gdlat, gdlon, alt, &xkm, &ykm, &zkm);
        const double vmp = IgrfPotential(xkm / kRe, ykm / kRe, zkm / kRe, gv);
        const double vnor = vmp / vp;
        const double rp = 1.0 + alt / kRe;
        t.v[at(j, i, k)] = vnor * rp * rp + ctm;
        const double reqam1 = kReq * (traced->aht - 1.0);
        double slp = std::sqrt(std::max(reqam1 - alt, 0.0) / (reqam1 + kRe));
        GeoField start = IgrfGeodetic(gdlat, gdlon, alt, gb);
        if (start.down < 0.0) slp = -slp;
        const double clp = std::sqrt(rp / (reqore * traced->aht - rqorm1));
        const double phiar = traced->alon * dtr;
        t.x[at(j, i, k)] = clp * std::cos(phiar) - stmcpm;
        t.y[at(j, i, k)] = clp * std::sin(phiar) - stmspm;
        t.z[at(j, i, k)] = slp - ctm;
      }
    }
  }
  t.glatmx = std::max(kGlatLim, gplat[static_cast<std::size_t>(nlat - 3)]);
  t.glatmn = std::min(-kGlatLim, gplat[1]);
  return t;
}

namespace {
// Ellipsoid geometry shared by gradxyzv/grapxyzv: rho (eastward arc-length
// factor) and ddisdth (northward). Constants use original literals (req**2
// rounded to 40680925, req**2*E2 = 272340) rather than recomputing from req.
struct EllipsoidFactors {
  double rho = 0.0;
  double ddisdth = 0.0;
};
EllipsoidFactors GeoidFactors(double alt_km, double cth, double sth) {
  constexpr double kReq2 = 40680925.0;
  constexpr double kReq2E2 = 272340.0;
  constexpr double kReq2M = 40408585.0;
  const double d2 = kReq2 - kReq2E2 * cth * cth;
  const double d = std::sqrt(d2);
  EllipsoidFactors out;
  out.rho = sth * (alt_km + kReq2 / d);
  const double dddthod = kReq2E2 * cth * sth / d2;
  const double drhodth = alt_km * cth + (kReq2 / d) * (cth - sth * dddthod);
  const double dzetdth = -alt_km * sth - (kReq2M / d) * (sth + cth * dddthod);
  out.ddisdth = std::sqrt(drhodth * drhodth + dzetdth * dzetdth);
  return out;
}
// cth/sth from adpl (naming pitfall: cth=sin, sth=cos; kept verbatim).
inline void DipoleTrig(double glat_deg, double* cth, double* sth) {
  const double dtr = ApexDegreesToRadians();
  *cth = std::sin(glat_deg * dtr);
  *sth = std::cos(glat_deg * dtr);
}
}  // namespace

FieldGrads GradXyzV(double alt_km, double cth, double sth,
                    const ApexField& field, double dfxdh, double dfydh,
                    double dfzdh, double dfvdh) {
  const EllipsoidFactors g = GeoidFactors(alt_km, cth, sth);
  FieldGrads out;
  out.x[0] = field.dfxdln / g.rho;
  out.y[0] = field.dfydln / g.rho;
  out.z[0] = field.dfzdln / g.rho;
  out.v[0] = field.dfvdln / g.rho;
  out.x[1] = -field.dfxdth / g.ddisdth;
  out.y[1] = -field.dfydth / g.ddisdth;
  out.z[1] = -field.dfzdth / g.ddisdth;
  out.v[1] = -field.dfvdth / g.ddisdth;
  out.x[2] = dfxdh;
  out.y[2] = dfydh;
  out.z[2] = dfzdh;
  out.v[2] = dfvdh;
  return out;
}

std::array<double, 4> GradEastNearPole(double alt_km, double cth, double sth,
                                       double dfxdln, double dfydln,
                                       double dfzdln, double dfvdln) {
  const EllipsoidFactors g = GeoidFactors(alt_km, cth, sth);
  return {dfxdln / g.rho, dfydln / g.rho, dfzdln / g.rho, dfvdln / g.rho};
}

std::expected<GradLpvResult, std::string> GradLpv(double hr_km, double alt_km,
                                                  double fx, double fy,
                                                  double fz, double fv,
                                                  const FieldGrads& grads,
                                                  double vp) {
  constexpr double kRe = 6371.2;
  const double rtd = ApexRadiansToDegrees();
  GradLpvResult out;
  const double rr = kRe + hr_km;
  const double r = kRe + alt_km;
  const double rn = r / kRe;
  const double sqrror = std::sqrt(rr / r);
  out.r3_2 = 1.0 / sqrror / sqrror / sqrror;
  const double xlonm = std::atan2(fy, fx);
  const double cpm = std::cos(xlonm);
  const double spm = std::sin(xlonm);
  out.alon_deg = rtd * xlonm;
  const double bo = vp * 1.0e6;
  const double rn2 = rn * rn;
  out.vmp = vp * fv / rn2;
  out.b[0] = -bo * grads.v[0] / rn2;
  out.b[1] = -bo * grads.v[1] / rn2;
  out.b[2] = -bo * (grads.v[2] - 2.0 * fv / r) / rn2;
  const double x2py2 = fx * fx + fy * fy;
  const double xlp = std::atan2(fz, std::sqrt(x2py2));
  const double slp = std::sin(xlp);
  const double clp = std::cos(xlp);
  out.qdlat_deg = xlp * rtd;
  out.clm = sqrror * clp;
  if (out.clm > 1.0) {
    return std::unexpected("gradlpv: 点在线峰高低于参考高的场线下方");
  }
  out.xlatm_deg = rtd * std::acos(out.clm);
  if (slp < 0.0) out.xlatm_deg = -out.xlatm_deg;
  for (int i = 0; i < 3; ++i) {
    const double grclp = cpm * grads.x[i] + spm * grads.y[i];
    out.rgrlp[i] = r * (clp * grads.z[i] - slp * grclp);
    out.grclm[i] = sqrror * grclp;
    out.clmgrp[i] = sqrror * (cpm * grads.y[i] - spm * grads.x[i]);
  }
  out.grclm[2] = out.grclm[2] - sqrror * clp / (2.0 * r);
  return out;
}

BaseVecResult BaseVec(double hr_km, double xlatm_deg,
                      const std::array<double, 3>& grclm,
                      const std::array<double, 3>& clmgrp,
                      const std::array<double, 3>& rgrlp,
                      const std::array<double, 3>& b_nt, double clm,
                      double r3_2) {
  constexpr double kRe = 6371.2;
  const double dtr = ApexDegreesToRadians();
  const double rr = kRe + hr_km;
  BaseVecResult out;
  const double simoslm = 2.0 / std::sqrt(4.0 - 3.0 * clm * clm);
  out.sim = simoslm * std::sin(xlatm_deg * dtr);
  out.bmag =
      std::sqrt(b_nt[0] * b_nt[0] + b_nt[1] * b_nt[1] + b_nt[2] * b_nt[2]);
  double d1db = 0.0;
  double d2db = 0.0;
  for (int i = 0; i < 3; ++i) {
    out.bhat[i] = b_nt[i] / out.bmag;
    out.d1[i] = rr * clmgrp[i];
    d1db = d1db + out.d1[i] * out.bhat[i];
    out.d2[i] = rr * simoslm * grclm[i];
    d2db = d2db + out.d2[i] * out.bhat[i];
  }
  for (int i = 0; i < 3; ++i) {
    out.d1[i] = out.d1[i] - d1db * out.bhat[i];
    out.d2[i] = out.d2[i] - d2db * out.bhat[i];
  }
  out.e3[0] = out.d1[1] * out.d2[2] - out.d1[2] * out.d2[1];
  out.e3[1] = out.d1[2] * out.d2[0] - out.d1[0] * out.d2[2];
  out.e3[2] = out.d1[0] * out.d2[1] - out.d1[1] * out.d2[0];
  out.d = out.bhat[0] * out.e3[0] + out.bhat[1] * out.e3[1] +
          out.bhat[2] * out.e3[2];
  for (int i = 0; i < 3; ++i) {
    out.d3[i] = out.bhat[i] / out.d;
    out.e3[i] = out.bhat[i] * out.d;
  }
  out.e1[0] = out.d2[1] * out.d3[2] - out.d2[2] * out.d3[1];
  out.e1[1] = out.d2[2] * out.d3[0] - out.d2[0] * out.d3[2];
  out.e1[2] = out.d2[0] * out.d3[1] - out.d2[1] * out.d3[0];
  out.e2[0] = out.d3[1] * out.d1[2] - out.d3[2] * out.d1[1];
  out.e2[1] = out.d3[2] * out.d1[0] - out.d3[0] * out.d1[2];
  out.e2[2] = out.d3[0] * out.d1[1] - out.d3[1] * out.d1[0];
  out.w = rr * rr * clm * std::abs(out.sim) / (out.bmag * out.d);
  out.si = -out.bhat[2];
  out.f1[0] = rgrlp[1];
  out.f1[1] = -rgrlp[0];
  out.f2[0] = -out.d1[1] * r3_2;
  out.f2[1] = out.d1[0] * r3_2;
  out.f = out.f1[0] * out.f2[1] - out.f1[1] * out.f2[0];
  return out;
}

std::expected<ApexMallResult, std::string> ApexMall(
    const ApexTables& tables, const ApexDipoleGeometry& dipole, double vp,
    double glat_deg, double glon_deg, double alt_km, double hr_km) {
  auto miss = []() {
    ApexMallResult r;
    r.ier = 1;
    r.point.bmag = kApexMissing;
    r.point.b = {kApexMissing, kApexMissing, kApexMissing};
    r.point.si = kApexMissing;
    r.point.sim = kApexMissing;
    r.point.alon = kApexMissing;
    r.point.xlatm = kApexMissing;
    r.point.xlatqd = kApexMissing;
    r.point.d = kApexMissing;
    r.point.be3 = kApexMissing;
    r.point.f = kApexMissing;
    r.point.d1 = {kApexMissing, kApexMissing, kApexMissing};
    r.point.d2 = {kApexMissing, kApexMissing, kApexMissing};
    r.point.e1 = {kApexMissing, kApexMissing, kApexMissing};
    r.point.e2 = {kApexMissing, kApexMissing, kApexMissing};
    r.point.f1 = {kApexMissing, kApexMissing};
    r.point.f2 = {kApexMissing, kApexMissing};
    return r;
  };
  auto interp = InterpField(tables.x, tables.y, tables.z, tables.v, tables.nlat,
                            tables.nlon, tables.nalt, tables.glat, tables.glon,
                            tables.galt, glat_deg, glon_deg, alt_km);
  if (!interp) return miss();
  double cth = 0.0, sth = 0.0;
  DipoleTrig(glat_deg, &cth, &sth);
  ApexField field;
  field.fx = interp->fx;
  field.fy = interp->fy;
  field.fz = interp->fz;
  field.fv = interp->fv;
  field.dfxdth = interp->dfxdth;
  field.dfydth = interp->dfydth;
  field.dfzdth = interp->dfzdth;
  field.dfvdth = interp->dfvdth;
  field.dfxdln = interp->dfxdln;
  field.dfydln = interp->dfydln;
  field.dfzdln = interp->dfzdln;
  field.dfvdln = interp->dfvdln;
  field = AddDipole(field, glat_deg, glon_deg, dipole);
  FieldGrads grads = GradXyzV(alt_km, cth, sth, field, interp->dfxdh,
                              interp->dfydh, interp->dfzdh, interp->dfvdh);
  if (glat_deg > tables.glatmx || glat_deg < tables.glatmn) {
    const double glatx = glat_deg < 0.0 ? tables.glatmn : tables.glatmx;
    auto polar = InterpField(tables.x, tables.y, tables.z, tables.v,
                             tables.nlat, tables.nlon, tables.nalt, tables.glat,
                             tables.glon, tables.galt, glatx, glon_deg, alt_km);
    if (!polar) return miss();
    double pcth = 0.0, psth = 0.0;
    DipoleTrig(glatx, &pcth, &psth);
    ApexField pfield;
    pfield.fx = polar->fx;
    pfield.fy = polar->fy;
    pfield.fz = polar->fz;
    pfield.fv = polar->fv;
    pfield.dfxdth = polar->dfxdth;
    pfield.dfydth = polar->dfydth;
    pfield.dfzdth = polar->dfzdth;
    pfield.dfvdth = polar->dfvdth;
    pfield.dfxdln = polar->dfxdln;
    pfield.dfydln = polar->dfydln;
    pfield.dfzdln = polar->dfzdln;
    pfield.dfvdln = polar->dfvdln;
    pfield = AddDipole(pfield, glatx, glon_deg, dipole);
    const std::array<double, 4> east =
        GradEastNearPole(alt_km, pcth, psth, pfield.dfxdln, pfield.dfydln,
                         pfield.dfzdln, pfield.dfvdln);
    grads.x[0] = east[0];
    grads.y[0] = east[1];
    grads.z[0] = east[2];
    grads.v[0] = east[3];
  }
  auto lpv =
      GradLpv(hr_km, alt_km, field.fx, field.fy, field.fz, field.fv, grads, vp);
  if (!lpv) return std::unexpected(lpv.error());
  const BaseVecResult bv =
      BaseVec(hr_km, lpv->xlatm_deg, lpv->grclm, lpv->clmgrp, lpv->rgrlp,
              lpv->b, lpv->clm, lpv->r3_2);
  ApexMallResult out;
  out.ier = 0;
  out.point.bmag = bv.bmag;
  out.point.b = lpv->b;
  out.point.si = bv.si;
  out.point.sim = bv.sim;
  out.point.alon = lpv->alon_deg;
  out.point.xlatm = lpv->xlatm_deg;
  out.point.xlatqd = lpv->qdlat_deg;
  out.point.d = bv.d;
  out.point.be3 = bv.bmag / bv.d;
  out.point.f = bv.f;
  out.point.d1 = bv.d1;
  out.point.d2 = bv.d2;
  out.point.e1 = bv.e1;
  out.point.e2 = bv.e2;
  out.point.f1 = bv.f1;
  out.point.f2 = bv.f2;
  return out;
}

GeocentricGuess DipoleToGeoGuess(double qdlat_deg, double qdlon_deg,
                                 const ApexDipoleGeometry& dipole) {
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  const double stm = std::cos(qdlat_deg * dtr);
  const double ctm = std::sin(qdlat_deg * dtr);
  double ctc = dipole.ctp * ctm - dipole.stp * stm * std::cos(qdlon_deg * dtr);
  ctc = std::min(ctc, 1.0);
  ctc = std::max(ctc, -1.0);
  GeocentricGuess out;
  out.glat_deg = std::asin(ctc) * rtd;
  out.glon_deg = std::atan2(dipole.stp * stm * std::sin(qdlon_deg * dtr),
                            ctm - dipole.ctp * ctc) *
                     rtd +
                 dipole.elon_deg;
  if (out.glon_deg < -180.0) out.glon_deg += 360.0;
  return out;
}

std::expected<GeoPoint, std::string> QuasiDipoleToGeo(
    const ApexTables& tables, const ApexDipoleGeometry& dipole,
    double qdlat_deg, double qdlon_deg, double alt_km) {
  constexpr double kPrecise = 7.6e-11;
  constexpr int kMaxIter = 20;
  const double dtr = ApexDegreesToRadians();
  const double rtd = ApexRadiansToDegrees();
  double qdlat_offset = qdlat_deg;
  // Shift only on exact match to +/-90 (Fortran == comparison, bit-identical in double).
  if (qdlat_deg == 90.0) {
    qdlat_offset = 90.0 - std::sqrt(kPrecise) * rtd;
  } else if (qdlat_deg == -90.0) {
    qdlat_offset = -90.0 + std::sqrt(kPrecise) * rtd;
  }
  const double x0 = std::cos(qdlat_offset * dtr) * std::cos(qdlon_deg * dtr);
  const double y0 = std::cos(qdlat_offset * dtr) * std::sin(qdlon_deg * dtr);
  const double z0 = std::sin(qdlat_offset * dtr);
  GeocentricGuess guess = DipoleToGeoGuess(qdlat_offset, qdlon_deg, dipole);
  double ylat = guess.glat_deg;
  double ylon = guess.glon_deg;
  for (int iter = 0; iter < kMaxIter; ++iter) {
    auto interp = InterpField(
        tables.x, tables.y, tables.z, tables.v, tables.nlat, tables.nlon,
        tables.nalt, tables.glat, tables.glon, tables.galt, ylat, ylon, alt_km);
    if (!interp) return std::unexpected(interp.error());
    ApexField field;
    field.fx = interp->fx;
    field.fy = interp->fy;
    field.fz = interp->fz;
    field.fv = interp->fv;
    field.dfxdth = interp->dfxdth;
    field.dfydth = interp->dfydth;
    field.dfzdth = interp->dfzdth;
    field.dfvdth = interp->dfvdth;
    field.dfxdln = interp->dfxdln;
    field.dfydln = interp->dfydln;
    field.dfzdln = interp->dfzdln;
    field.dfvdln = interp->dfvdln;
    field = AddDipole(field, ylat, ylon, dipole);
    double distlon = std::cos(ylat * dtr);
    if (ylat > tables.glatmx || ylat < tables.glatmn) {
      const double glatx = ylat < 0.0 ? tables.glatmn : tables.glatmx;
      distlon = std::cos(glatx * dtr);
      auto polar =
          InterpField(tables.x, tables.y, tables.z, tables.v, tables.nlat,
                      tables.nlon, tables.nalt, tables.glat, tables.glon,
                      tables.galt, glatx, ylon, alt_km);
      if (!polar) return std::unexpected(polar.error());
      ApexField pfield;
      pfield.fx = polar->fx;
      pfield.fy = polar->fy;
      pfield.fz = polar->fz;
      pfield.fv = polar->fv;
      pfield.dfxdth = polar->dfxdth;
      pfield.dfydth = polar->dfydth;
      pfield.dfzdth = polar->dfzdth;
      pfield.dfvdth = polar->dfvdth;
      pfield.dfxdln = polar->dfxdln;
      pfield.dfydln = polar->dfydln;
      pfield.dfzdln = polar->dfzdln;
      pfield.dfvdln = polar->dfvdln;
      pfield = AddDipole(pfield, glatx, ylon, dipole);
      field.dfxdln = pfield.dfxdln;
      field.dfydln = pfield.dfydln;
      field.dfzdln = pfield.dfzdln;
      field.dfvdln = pfield.dfvdln;
    }
    const double xnorm = std::sqrt(field.fx * field.fx + field.fy * field.fy +
                                   field.fz * field.fz);
    const double xdif = field.fx / xnorm - x0;
    const double ydif = field.fy / xnorm - y0;
    const double zdif = field.fz / xnorm - z0;
    const double dist2 = xdif * xdif + ydif * ydif + zdif * zdif;
    if (dist2 <= kPrecise) {
      return GeoPoint{ylat, ylon, 0};
    }
    const double hgrd2e =
        (xdif * field.dfxdln + ydif * field.dfydln + zdif * field.dfzdln) /
        distlon;
    const double hgrd2n =
        -(xdif * field.dfxdth + ydif * field.dfydth + zdif * field.dfzdth);
    const double hgrd2 = std::sqrt(hgrd2e * hgrd2e + hgrd2n * hgrd2n);
    const double angdist = dist2 / hgrd2;
    const double cal = -hgrd2n / hgrd2;
    const double sal = -hgrd2e / hgrd2;
    const double coslm = std::cos(ylat * dtr);
    const double slm = std::sin(ylat * dtr);
    const double cad = std::cos(angdist);
    const double sad = std::sin(angdist);
    const double slp = slm * cad + coslm * sad * cal;
    const double clm2 = coslm * coslm;
    const double slm2 = slm * slm;
    const double sad2 = sad * sad;
    // Original `cal*caL` (case typo, Fortran is case-insensitive) means cal*cal.
    const double cal2 = cal * cal;
    const double clp2 = clm2 + slm2 * sad2 -
                        2.0 * slm * cad * coslm * sad * cal -
                        clm2 * sad2 * cal2;
    const double clp = std::sqrt(std::max(0.0, clp2));
    ylat = std::atan2(slp, clp) * rtd;
    ylat = std::min(ylat, tables.glat.back());
    ylat = std::max(ylat, tables.glat.front());
    const double dylon =
        std::atan2(sad * sal, cad * coslm - sad * slm * cal) * rtd;
    ylon += dylon;
    if (ylon > tables.glon.back()) ylon -= 360.0;
    if (ylon < tables.glon.front()) ylon += 360.0;
  }
  return GeoPoint{0.0, 0.0, 1};
}

}  // namespace tiegcm
