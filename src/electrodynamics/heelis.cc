#include "heelis.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDtr = kPi / 180.0;  // degrees to radians
constexpr double kH2deg = 15.0;       // hours to degrees

// Fortran amod: truncated remainder taking the dividend's sign, equivalent to std::fmod.
[[nodiscard]] double Amod(double x, double y) { return std::fmod(x, y); }

// flwv32: Heelis potential along one magnetic latitude circle. ihem is 0 (south) or 1 (north).
// dlon and poten both have length nmlon.
void Flwv32(const HeelisParams& p, int ihem, double dlat,
            std::span<const double> dlon, std::span<double> poten) {
  const std::size_t nmlon = poten.size();

  const double ofdc = std::sqrt(p.offc[ihem] * p.offc[ihem] +
                                p.dskofc[ihem] * p.dskofc[ihem]);
  const double cosofc = std::cos(ofdc);
  const double sinofc = std::sin(ofdc);
  const double aslonc = std::asin(p.dskofc[ihem] / ofdc);

  const double width0 = p.phin[ihem] - p.phid[ihem];
  const double phdpmx = 0.5 * std::min(kPi, width0);
  const double phnpmx = 0.5 * std::min(kPi, 2.0 * kPi - width0);
  const double phnmmx = phdpmx;
  const double phdmmx = phnpmx;

  // psi(1..8): alternating dusk and dawn potentials.
  std::array<double, 9> psi{};  // indices 1..8 used
  psi[1] = p.psie[ihem];
  psi[3] = p.psim[ihem];
  psi[2] = psi[1];
  psi[4] = psi[3];
  for (int n = 1; n <= 4; ++n) {
    psi[n + 4] = psi[n];
  }

  const double sinlat = std::sin(std::fabs(dlat));
  const double coslat = std::cos(dlat);

  std::vector<double> colat(nmlon);
  std::vector<double> alonrc(nmlon);
  std::vector<double> alonrcrot(nmlon);
  std::vector<std::array<double, 9>> phi(nmlon);  // indices 1..8 used

  for (std::size_t idx = 0; idx < nmlon; ++idx) {
    const double sinlon = std::sin(dlon[idx] + aslonc);
    const double coslon = std::cos(dlon[idx] + aslonc);
    colat[idx] = std::acos(cosofc * sinlat - sinofc * coslat * coslon);
    const double alon =
        Amod(std::atan2(sinlon * coslat,
                        sinlat * sinofc + cosofc * coslat * coslon) -
                 aslonc + 3.0 * kPi,
             2.0 * kPi) -
        kPi;

    const double w = ((colat[idx] - p.theta0[ihem]) / p.theta0[ihem]);
    const double width = w * w;
    std::array<double, 9>& ph = phi[idx];
    ph[4] = p.phid[ihem] -
            std::min(p.phidm0[ihem] + width * (0.5 * kPi - p.phidm0[ihem]),
                     phdmmx);
    ph[5] = p.phid[ihem] +
            std::min(p.phidp0[ihem] + width * (0.5 * kPi - p.phidp0[ihem]),
                     phdpmx);
    ph[6] = p.phin[ihem] -
            std::min(p.phinm0[ihem] + width * (0.5 * kPi - p.phinm0[ihem]),
                     phnmmx);
    ph[7] = p.phin[ihem] +
            std::min(p.phinp0[ihem] + width * (0.5 * kPi - p.phinp0[ihem]),
                     phnpmx);
    ph[1] = ph[5] - 2.0 * kPi;
    ph[2] = ph[6] - 2.0 * kPi;
    ph[3] = ph[7] - 2.0 * kPi;
    ph[8] = ph[4] + 2.0 * kPi;

    // Ring-current rotation phirc = 0.
    const double phirc = 0.0;
    alonrc[idx] = Amod(alon + phirc + 5.0 * kPi, 2.0 * kPi) - kPi;
    alonrcrot[idx] = Amod(alon + phirc + 6.0 * kPi, 2.0 * kPi) - kPi;
  }

  std::vector<double> phifun(nmlon, 0.0);
  std::vector<double> phifn2(nmlon, 0.0);
  for (int n = 1; n <= 7; ++n) {
    for (std::size_t idx = 0; idx < nmlon; ++idx) {
      const std::array<double, 9>& ph = phi[idx];
      double fac1 = 0.0;
      if ((alonrc[idx] - ph[n]) * (alonrc[idx] - ph[n + 1]) < 0.0) {
        fac1 = 0.5 * (psi[n] + psi[n + 1] +
                      (psi[n] - psi[n + 1]) *
                          std::cos(kPi * (alonrc[idx] - ph[n]) /
                                   (ph[n + 1] - ph[n])));
      }
      phifun[idx] += fac1;

      double fac2 = 0.0;
      if ((alonrcrot[idx] - ph[n]) * (alonrcrot[idx] - ph[n + 1]) < 0.0) {
        fac2 = 0.5 * (psi[n] + psi[n + 1] +
                      (psi[n] - psi[n + 1]) *
                          std::cos(kPi * (alonrcrot[idx] - ph[n]) /
                                   (ph[n + 1] - ph[n])));
      }
      phifn2[idx] += fac2;
    }
  }

  for (std::size_t idx = 0; idx < nmlon; ++idx) {
    if (colat[idx] < p.theta0[ihem]) {
      const double width = colat[idx] / p.theta0[ihem];
      poten[idx] =
          (2.0 * (p.pcen[ihem] - phifun[idx]) +
           (phifun[idx] - phifn2[idx]) * 0.75) *
              width * width * width +
          (1.5 * (phifun[idx] + phifn2[idx]) - 3.0 * p.pcen[ihem]) * width *
              width +
          0.75 * (phifun[idx] - phifn2[idx]) * width + p.pcen[ihem];
    } else {
      const double sincolat = std::sin(colat[idx]);
      const double sinth0 = std::sin(p.theta0[ihem]);
      const double fac1 =
          (sincolat < sinth0) ? 1.0 : std::pow(sincolat / sinth0, p.rr1[ihem]);
      const double sinthr1 = std::sin(p.theta0[ihem] + 0.1972);
      const double fac2 =
          (sincolat < sinthr1) ? 1.0 : std::exp(7.0 * (1.0 - sincolat / sinthr1));
      poten[idx] = phifun[idx] * fac1 * fac2;
    }
  }
}

}  // namespace

HeelisParams AuroraConsHeelis(double ctpoten, double byimf, bool heelis) {
  double byloc = byimf;
  if (heelis) {
    if (byloc > 7.0) byloc = 7.0;
    if (byloc < -11.0) byloc = -11.0;
  }

  HeelisParams p{};
  const double ct = ctpoten * 1000.0;  // kV -> V

  const double theta0_south = (-3.80 + 8.48 * std::pow(ctpoten, 0.1875)) * kDtr;
  p.theta0[0] = theta0_south;
  p.theta0[1] = theta0_south;

  p.offc[0] = 1.1 * kDtr;
  p.offc[1] = 1.1 * kDtr;
  p.dskofc[0] = (-0.08 + 0.15 * byloc) * kDtr;
  p.dskofc[1] = (-0.08 - 0.15 * byloc) * kDtr;
  p.phid[0] = (9.39 + 0.21 * byloc - 12.0) * kH2deg * kDtr;
  p.phid[1] = (9.39 - 0.21 * byloc - 12.0) * kH2deg * kDtr;
  p.phin[0] = (23.50 + 0.15 * byloc - 12.0) * kH2deg * kDtr;
  p.phin[1] = (23.50 - 0.15 * byloc - 12.0) * kH2deg * kDtr;
  p.psim[0] = 0.44 * ct;
  p.psim[1] = 0.44 * ct;
  p.psie[0] = -0.56 * ct;
  p.psie[1] = -0.56 * ct;
  p.pcen[0] = (-0.168 + 0.027 * byloc) * ct;
  p.pcen[1] = (-0.168 - 0.027 * byloc) * ct;
  p.phidp0[0] = 90.0 * kDtr;
  p.phidp0[1] = 90.0 * kDtr;
  p.phidm0[0] = 90.0 * kDtr;
  p.phidm0[1] = 90.0 * kDtr;
  p.phinp0[0] = 90.0 * kDtr;
  p.phinp0[1] = 90.0 * kDtr;
  p.phinm0[0] = 90.0 * kDtr;
  p.phinm0[1] = 90.0 * kDtr;
  p.rr1[0] = -2.6;
  p.rr1[1] = -2.6;

  // Shift of phin moved here from heelis.F (matching aurora_cons).
  if (p.phin[0] < p.phid[0]) p.phin[0] += 2.0 * kPi;
  if (p.phin[1] < p.phid[1]) p.phin[1] += 2.0 * kPi;

  return p;
}

void HeelisPotential(const HeelisParams& params, std::span<const double> ylatm,
                     std::span<const double> ylonm, double sunlon,
                     std::span<double> phihm) {
  const std::size_t nmlat = ylatm.size();
  const std::size_t nmlon = ylonm.size() - 1;
  const std::size_t nmlonp1 = nmlon + 1;

  // dlon(:) = ylonm(1:nmlon) - sunlon
  std::vector<double> dlon(nmlon);
  for (std::size_t i = 0; i < nmlon; ++i) {
    dlon[i] = ylonm[i] - sunlon;
  }

  std::vector<double> poten(nmlon);
  for (std::size_t j = 0; j < nmlat; ++j) {
    double* row = phihm.data() + j * nmlonp1;
    if (std::fabs(ylatm[j]) > kPi / 6.0) {
      const int ihem = (ylatm[j] < 0.0) ? 0 : 1;
      Flwv32(params, ihem, ylatm[j], dlon, poten);
      for (std::size_t i = 0; i < nmlon; ++i) {
        row[i] = poten[i];
      }
    } else {
      for (std::size_t i = 0; i < nmlon; ++i) {
        row[i] = 0.0;
      }
    }
    // Periodic longitude point.
    row[nmlon] = row[0];
  }
}

}  // namespace tiegcm
