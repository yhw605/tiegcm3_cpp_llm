#include "mag_geometry.h"

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

// cons.F constants. pi=4*atan(1); pi_dyn is the literal dedicated to magnetic field calculations.
constexpr double kPi = 3.14159265358979323846;
constexpr double kPiDyn = 3.14159265358979312;
constexpr double kE = 1.0e-6;
constexpr double kRtd = 180.0 / kPi;
constexpr double kDtr = kPi / 180.0;

// apxparm altitudes and Earth radii (cm -> km). re_dyn is for apex; re is for consdyn r0.
constexpr double kReDynKm = 6.378165e8 * 1.0e-5;  // 6378.165 km
constexpr double kH0Km = 9.0e6 * 1.0e-5;          // 90 km
constexpr double kAltKm = 1.3e7 * 1.0e-5;         // hs = 130 km

// consdyn constants (cons.F: re=6.37122e8, h0=9e6, r1=1.06e7, alfa=1.668).
constexpr double kR0 = 6.37122e8 + 9.0e6;  // 6.46122e8 cm
constexpr double kR1 = 1.06e7;
constexpr double kAlfa = 1.668;

}  // namespace

std::expected<MagneticGeometry, std::string> SetupMagneticGeometry(
    double date, const Grid& grid, const MagneticGrid& mgrid, ApexBackend& apex,
    int dynamo) {
  MagneticGeometry g;
  g.nlat = grid.Nlat();
  g.nlon = grid.Nlon();
  g.nlatp1 = g.nlat + 1;
  g.nlonp1 = g.nlon + 1;
  const int nlonp2 = g.nlon + 2;
  g.nmlat = mgrid.nmlat;
  g.nmlon = mgrid.nmlon;
  g.nmlonp1 = mgrid.nmlon + 1;

  // ---- Initialize apex interpolation arrays (apex_mka). apxparm geographic grid: ----
  // gplat: nlatp1 points, -90..90; gplon: nlonp2 points, (i-1.5)*dellon-180.
  std::vector<double> gplat(g.nlatp1);
  const double dellat = 180.0 / (g.nlatp1 - 1);
  for (int j = 0; j < g.nlatp1; ++j) gplat[j] = j * dellat - 90.0;
  std::vector<double> gplon(nlonp2);
  const double dellon = 360.0 / (nlonp2 - 2);
  for (int i = 0; i < nlonp2; ++i) gplon[i] = (i - 0.5) * dellon - 180.0;
  const std::vector<double> gpalt = {90.0, 170.0};
  if (const int ier = apex.Setup(date, gplat, gplon, gpalt); ier != 0) {
    return std::unexpected("apex_mka 返回 ier=" + std::to_string(ier));
  }

  // ---- Allocate arrays. ----
  const std::size_t ngeo =
      static_cast<std::size_t>(g.nlatp1 + 1) * g.nlonp1;  // j=0..nlatp1
  const std::size_t nint =
      static_cast<std::size_t>(g.nlat) * g.nlonp1;        // j=1..nlat
  const std::size_t nmag =
      static_cast<std::size_t>(g.nmlat) * g.nmlonp1;
  g.ylatg.assign(g.nlatp1 + 1, 0.0);
  g.ylong.assign(g.nlonp1, 0.0);
  for (auto* v : {&g.alatm, &g.alonm, &g.xb, &g.yb, &g.zb, &g.bmod, &g.p,
                  &g.rjacd, &g.dim, &g.djm})
    v->assign(ngeo, 0.0);
  g.av.assign(ngeo * 6, 0.0);
  g.rjac.assign(ngeo * 4, 0.0);
  g.im.assign(ngeo, 0);
  g.jm.assign(ngeo, 0);
  for (auto* v : {&g.dddarr, &g.be3arr, &g.cslatm, &g.snlatm, &g.cslonm,
                  &g.snlonm})
    v->assign(nint, 0.0);
  g.dvec.assign(nint * 6, 0.0);
  g.cslatg.assign(g.nlatp1 + 1, 0.0);
  g.snlatg.assign(g.nlatp1 + 1, 0.0);
  g.cslong.assign(g.nlonp1, 0.0);
  g.snlong.assign(g.nlonp1, 0.0);
  g.gdlatdeg.assign(nmag, 0.0);
  g.gdlondeg.assign(nmag, 0.0);
  g.wt.assign(nmag * 4, 0.0);
  g.ig.assign(nmag, 0);
  g.jg.assign(nmag, 0);
  g.dt0dts.assign(g.nmlat, 0.0);
  g.dt1dts.assign(g.nmlat, 0.0);

  // ---- Geographic coordinates (radians), including pole halo points j=0/nlatp1. ----
  const double dlatg = kPi / g.nlat;
  const double dlong = 2.0 * kPi / g.nlon;
  g.ylatg[0] = -kPi / 2.0 + kE;
  for (int j = 1; j <= g.nlat; ++j)
    g.ylatg[j] = -0.5 * (kPi - dlatg) + (j - 1) * dlatg;
  g.ylatg[g.nlatp1] = kPi / 2.0 - kE;
  for (int i = 1; i <= g.nlonp1; ++i) g.ylong[i - 1] = -kPi + (i - 1) * dlong;

  const double ror03 = std::pow((kReDynKm + kAltKm) / (kReDynKm + kH0Km), 3.0);
  const double dlonm = 2.0 * kPiDyn / g.nmlon;
  const double ylonm1 = mgrid.ylonm[0];
  const double ylatm_top = mgrid.ylatm[g.nmlat - 1];

  // ---- Main loop: geographic points -> apex_mall. ----
  for (int j = 0; j <= g.nlatp1; ++j) {
    const double glat = g.ylatg[j] * kRtd;
    g.cslatg[j] = std::cos(g.ylatg[j]);
    g.snlatg[j] = std::sin(g.ylatg[j]);
    for (int i = 1; i <= g.nlonp1; ++i) {
      const double glon = g.ylong[i - 1] * kRtd;
      int ier = 0;
      const ApexPoint a = apex.Mall(glat, glon, kAltKm, kAltKm, &ier);
      if (ier != 0) {
        return std::unexpected("apex_mall 在 i=" + std::to_string(i) + " j=" +
                               std::to_string(j) + " 返回 ier=" +
                               std::to_string(ier));
      }
      const std::size_t idx = g.Geo(i, j);
      g.bmod[idx] = a.bmag * 1.0e-5;
      g.xb[idx] = a.b[1] * 1.0e-5;   // north
      g.yb[idx] = a.b[0] * 1.0e-5;   // east
      g.zb[idx] = -a.b[2] * 1.0e-5;  // down
      g.alonm[idx] = a.alon * kDtr;
      g.p[idx] = 1.0e5 * std::fabs(a.sim / a.si) / (a.bmag * a.d);

      for (int k = 0; k < 3; ++k) {
        g.av[g.AvIdx(i, j, k + 1, 1)] = a.d1[k] * g.p[idx] * a.si;
        g.av[g.AvIdx(i, j, k + 1, 2)] = -a.d2[k] * g.p[idx] * a.si / a.sim;
        if (j != 0 && j != g.nlatp1) {
          g.dvec[g.DvecIdx(i, j, k + 1, 1)] = a.d1[k];
          g.dvec[g.DvecIdx(i, j, k + 1, 2)] = a.d2[k];
        }
      }
      g.rjac[g.RjacIdx(i, j, 1, 1)] = a.f2[1];
      g.rjac[g.RjacIdx(i, j, 1, 2)] = -a.f2[0];
      g.rjac[g.RjacIdx(i, j, 2, 1)] = -a.f1[1];
      g.rjac[g.RjacIdx(i, j, 2, 2)] = a.f1[0];
      g.rjacd[idx] = a.f;

      // Magnetic latitude (clamped to magnetic-grid top) and geo->mag interpolation base.
      double alatm = std::min(a.xlatm * kDtr, ylatm_top);
      g.alatm[idx] = alatm;
      double xlonmi = (g.alonm[idx] - ylonm1) / dlonm;
      if (xlonmi < 0.0) xlonmi += g.nmlon;
      int im = static_cast<int>(xlonmi);
      g.dim[idx] = xlonmi - im;
      im += 1;
      if (im >= g.nmlonp1) im -= g.nmlon;
      g.im[idx] = im;
      for (int jjm = 2; jjm <= g.nmlat; ++jjm) {
        if (alatm > mgrid.ylatm[jjm - 1]) continue;
        const int jm = jjm - 1;
        g.jm[idx] = jm;
        g.djm[idx] =
            (alatm - mgrid.ylatm[jm - 1]) /
            (mgrid.ylatm[jjm - 1] - mgrid.ylatm[jm - 1]);
        break;
      }

      if (j != 0 && j != g.nlatp1) {
        const std::size_t k = g.Interior(i, j);
        g.dddarr[k] = a.d;
        g.be3arr[k] = a.be3 * ror03;
        g.cslatm[k] = std::cos(alatm);
        g.snlatm[k] = std::sin(alatm);
        g.cslonm[k] = std::cos(g.alonm[idx]);
        g.snlonm[k] = std::sin(g.alonm[idx]);
      }
    }
  }

  for (int i = 1; i <= g.nlonp1; ++i) {
    g.cslong[i - 1] = std::cos(g.ylong[i - 1]);
    g.snlong[i - 1] = std::sin(g.ylong[i - 1]);
  }

  // ---- Magnetic grid -> apex_q2g -> geographic interpolation base and weights. ----
  const double ylong1 = g.ylong[0];  // = -pi
  const double ylatg_top = g.ylatg[g.nlatp1];
  for (int i = 1; i <= g.nmlonp1; ++i) {
    const double qdlon = mgrid.ylonm[i - 1] * kRtd;
    for (int j = 1; j <= g.nmlat; ++j) {
      const double qdlat = mgrid.ylatm[j - 1] * kRtd;
      const GeoPoint q = apex.Q2g(qdlat, qdlon, kAltKm);
      if (q.ier != 0) {
        return std::unexpected("apex_q2g 在 i=" + std::to_string(i) + " j=" +
                               std::to_string(j) + " 返回 ier=" +
                               std::to_string(q.ier));
      }
      const double gdlon = q.gdlon_deg * kDtr;
      double gdlat = std::min(q.gdlat_deg * kDtr, ylatg_top);
      const std::size_t m = g.Mag(i, j);
      double xlongi = (gdlon - ylong1) / dlong;
      if (xlongi < 0.0) xlongi += g.nlon;
      int ig = static_cast<int>(xlongi);
      const double frki = xlongi - ig;
      ig += 1;
      if (ig >= g.nlonp1) ig -= g.nlon;
      g.ig[m] = ig;

      int jg = 0;
      double frkj = 0.0;
      for (int jjg = 1; jjg <= g.nlatp1; ++jjg) {
        if (gdlat > g.ylatg[jjg]) continue;
        jg = jjg - 1;
        frkj = (gdlat - g.ylatg[jg]) / (g.ylatg[jjg] - g.ylatg[jg]);
        jg += 1;  // AG second index is 1-based (see getapex.F comment)
        break;
      }
      g.jg[m] = jg;
      g.wt[g.WtIdx(1, i, j)] = (1.0 - frki) * (1.0 - frkj);
      g.wt[g.WtIdx(2, i, j)] = frki * (1.0 - frkj);
      g.wt[g.WtIdx(3, i, j)] = frki * frkj;
      g.wt[g.WtIdx(4, i, j)] = (1.0 - frki) * frkj;
      g.gdlatdeg[m] = gdlat * kRtd;
      g.gdlondeg[m] = gdlon * kRtd;
    }
  }

  // ---- consdyn: theta coordinate derivatives dt0dts/dt1dts. ----
  const double dlatm = kPiDyn / (g.nmlat - 1.0);
  g.dt0dts[0] = 1.0;
  g.dt0dts[g.nmlat - 1] = 1.0;
  // dt1dts stays at module default 0 at both poles.
  for (int j = 1; j <= g.nmlat - 2; ++j) {
    const double theta0 = -kPiDyn / 2.0 + j * dlatm;
    const double tanth0 = std::fabs(std::tan(theta0));
    const double t0sq = tanth0 * tanth0;
    const double hamh0 =
        kR1 * tanth0 +
        kR0 * std::pow(tanth0, 2.0 + 2.0 * kAlfa) / std::pow(1.0 + t0sq, kAlfa);
    const double tanths = std::sqrt(hamh0 / kR0);
    const double thsq = tanths * tanths;
    const double denom =
        kR1 * (1.0 + t0sq) + 2.0 * kR0 * std::pow(tanth0, 2.0 * kAlfa + 1.0) *
                                 (1.0 + kAlfa + t0sq) / std::pow(1.0 + t0sq, kAlfa);
    if (dynamo <= 0) {
      g.dt1dts[j] = 0.0;
      g.dt0dts[j] = (2.0 * kR0 * tanths * (1.0 + thsq)) / denom;
    } else {
      g.dt1dts[j] =
          (kR0 * std::sqrt(1.0 + 4.0 * thsq) * (1.0 + thsq)) / denom;
      g.dt0dts[j] =
          g.dt1dts[j] * 2.0 * tanths / std::sqrt(1.0 + 4.0 * thsq);
    }
  }

  return g;
}

}  // namespace tiegcm
