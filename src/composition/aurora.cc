#include "aurora.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDtr = kPi / 180.0;
constexpr double kH2deg = 15.0;
constexpr double kFacP2e = 3.204e-9;
constexpr double kConvert = 3.1211e8;
constexpr double kAlfac = 0.1;
constexpr double kAlfad = 0.5;
// aurora.F:479-482. pi_cusp is a literal, not pi from cons.
constexpr double kS5 = 0.08726646;
constexpr double kS20 = 0.34906585;
constexpr double kPiCusp = 3.1415927;
constexpr double kCc[8] = {3.2333134511131,  2.5658873458085, 2.2540957232641,
                           0.72971983372673, 1.1069072431948, 1.7134937681128,
                           1.8835442312993,  0.86472135072090};
constexpr double kBionCc[8] = {0.12718, 4.9119, 1.8429,  0.99336,
                               0.52472, 1.5565, 0.85732, 1.4116};
constexpr double kAlfaSp = 10.0;
constexpr double kESp = 1.0e-20;
constexpr double kFlxSp = kESp / 1.602e-6;
constexpr double kAlfa30 = 40.0;
constexpr double kE30 = 0.05;
// aurora.F:482. Truncated literal for 10 deg, rather than recomputing pi/18.
constexpr double kS10 = 0.174532925;
// cion P(4,8); Fortran RESHAPE is column-major, so P(1:4, ii) is one group.
constexpr double kCionP[8][4] = {
    {3.49979e-1, -6.18200e-2, -4.08124e-2, 1.65414e-2},
    {5.85425e-1, -5.00793e-2, 5.69309e-2, -4.02491e-3},
    {1.69692e-1, -2.58981e-2, 1.96822e-2, 1.20505e-3},
    {-1.22271e-1, -1.15532e-2, 5.37951e-6, 1.20189e-3},
    {1.57018, 2.87896e-1, -4.14857e-1, 5.18158e-2},
    {8.83195e-1, 4.31402e-2, -8.33599e-2, 1.02515e-2},
    {1.90953, -4.74704e-2, -1.80200e-1, 2.46652e-2},
    {-1.29566, -2.10952e-1, 2.73106e-1, -2.92752e-2},
};

struct Column {
  double alfa = 0;
  double flux = 0;
  double alfa2 = 0;
  double flux2 = 0;
  double cusp = 0;
  double drizl = 0;
  double aurspread = 0;
};

double FortranModulo(double value, double period) {
  const double wrapped = std::fmod(value, period);
  return wrapped < 0.0 ? wrapped + period : wrapped;
}

[[nodiscard]] int Hemisphere(double rlatm) { return rlatm > 0.0 ? 1 : 0; }

}  // namespace

void ApplyAmieAuroraCons(AuroraOval* oval, const std::array<double, 2>& crad,
                         const std::array<double, 2>& phida, double hpi_south,
                         double hpi_north) {
  oval->from_amie = true;
  oval->theta0 = crad;
  oval->phid = phida;
  const double hp = 0.5 * (hpi_south + hpi_north);
  const double plevel = 2.09 * std::log(hp);
  const double h1 = std::min(2.35, 0.83 + 0.33 * plevel);
  const double h2 = 2.87 + 0.15 * plevel;
  constexpr double kDtr = 3.14159265358979323846 / 180.0;
  oval->h0 = 0.5 * (h1 + h2) * kDtr;
  oval->rroth = (12.18 - 0.89 * plevel) * kDtr;
  oval->rrote = (2.62 - 0.55 * plevel) * kDtr;
  oval->rradp[0] = std::min(crad[0] + h2 * kDtr, 31.0 * kDtr);
  oval->rradp[1] = std::min(crad[1] + h2 * kDtr, 31.0 * kDtr);
  oval->rrad[0] = oval->rradp[0] + 0.5 * kDtr;
  oval->rrad[1] = oval->rradp[1] + 0.5 * kDtr;
}

AuroraOval AuroraConsOval(const double power, const double ctpoten,
                          const double by_imf, const bool heelis) {
  double byloc = by_imf;
  if (heelis) {
    if (byloc > 7.0) {
      byloc = 7.0;
    }
    if (byloc < -11.0) {
      byloc = -11.0;
    }
  }

  const double plevel = power >= 1.0 ? 2.09 * std::log(power) : 0.0;
  const double e1 = std::max(0.50, -2.15 + 0.62 * plevel);
  const double e2 = 1.0 + 0.11 * power;
  const double h1 = std::min(2.35, 0.83 + 0.33 * plevel);
  const double h2 =
      2.5 + 0.025 * std::max(power, 55.0) + 0.01 * std::min(0.0, power - 55.0);
  const double rhp = 14.20 + 0.96 * plevel;
  const double rcp = -0.43 + 9.69 * std::pow(ctpoten, 0.1875);
  const double arad = std::max(rcp, rhp);
  const double roth = 0.81 - 0.06 * plevel;
  const double rote = 0.17 - 0.04 * plevel;
  const double theta0 = (-3.80 + 8.48 * std::pow(ctpoten, 0.1875)) * kDtr;
  const double phid_s = (9.39 + 0.21 * byloc - 12.0) * kH2deg * kDtr;
  const double phid_n = (9.39 - 0.21 * byloc - 12.0) * kH2deg * kDtr;

  AuroraOval p;
  p.theta0 = {theta0, theta0};
  p.offa = {1.0 * kDtr, 1.0 * kDtr};
  p.dskofa = {0.0, 0.0};
  p.phid = {phid_s, phid_n};
  p.rrad = {arad * kDtr, arad * kDtr};
  p.alfa0 = 0.5 * (1.5 + 2.0);
  p.ralfa = (2.0 - 1.5) / (1.5 + 2.0);
  p.rrote = rote * kH2deg * kDtr;
  p.rroth = roth * kH2deg * kDtr;
  p.h0 = 0.5 * (h1 + h2) * kDtr;
  p.rh = (h2 - h1) / (h1 + h2);
  p.e0 = 0.5 * (e1 + e2);
  p.ree = (e2 - e1) / (e1 + e2);
  p.e1 = e1;
  p.e2 = e2;
  p.h1 = h1;
  p.h2 = h2;
  p.alfa20 = 0.075;
  p.ralfa2 = 0.0;
  p.e20 = 1.0e-80;
  p.re2 = 0.0;
  p.alfac = kAlfac;
  p.alfad = kAlfad;
  p.ec = (0.24 + 0.0067 * power) / 5.0;
  p.ed = 0.0012 + 0.0006 * power;
  p.fc = kConvert * p.ec / kAlfac;
  p.fd = kConvert * p.ed / kAlfad;
  return p;
}

AuroraOval ResolveAuroraOval(const AuroraForcing& forcing) {
  AuroraOval oval = AuroraConsOval(forcing.power, forcing.ctpoten,
                                   forcing.by_imf, forcing.heelis);
  if (forcing.geometry != nullptr) {
    oval.theta0 = forcing.geometry->theta0;
    oval.offa = forcing.geometry->offa;
    oval.dskofa = forcing.geometry->dskofa;
    oval.phid = forcing.geometry->phid;
    oval.rrad = forcing.geometry->rrad;
  }
  if (forcing.amie) {
    ApplyAmieAuroraCons(&oval, forcing.amie_crad, forcing.amie_phida,
                        forcing.amie_hpi_south, forcing.amie_hpi_north);
  }
  return oval;
}

std::array<double, 2> AuroraCriticalDegrees(const AuroraOval& oval,
                                            const bool gamera,
                                            const double aurllb_n_deg,
                                            const double aurllb_s_deg) {
  // colath.F computes in degrees then stores radians; nchist.F multiplies by rtd
  // on output. Follow the same round-trip instead of algebraically equivalent
  // `deg + 15` to avoid a 1-ULP difference in the last bit.
  constexpr double kRtd = 180.0 / kPi;
  const auto written = [](double crit1_rad, double crit2_rad) {
    return std::array<double, 2>{crit1_rad * (180.0 / kPi),
                                 crit2_rad * (180.0 / kPi)};
  };
  if (gamera) {
    const double crit1_deg =
        std::max(std::max(aurllb_n_deg, aurllb_s_deg) + 5.0, 15.0);
    const double crit1 = crit1_deg / kRtd;
    return written(crit1, crit1 + 10.0 / kRtd);
  }
  if (oval.from_amie) {
    return written(35.0 * kDtr, 40.0 * kDtr);
  }
  const double crit1_deg = std::min(
      30.0,
      std::max(15.0, 0.5 * (oval.theta0[0] + oval.theta0[1]) / kDtr + 5.0));
  const double crit1 = crit1_deg / kRtd;
  return written(crit1, crit1 + 15.0 / kRtd);
}

void Aion(const std::span<const double> si, const std::span<double> so) {
  const std::size_t n = si.size();
  for (std::size_t m = 0; m < n; ++m) {
    const double xlog = std::log(si[m]);
    so[m] =
        kCc[0] * std::exp(kCc[1] * xlog - kCc[2] * std::exp(kCc[3] * xlog)) +
        kCc[4] * std::exp(kCc[5] * xlog - kCc[6] * std::exp(kCc[7] * xlog));
  }
}

void Bion(const std::span<const double> si, const std::span<double> so) {
  const std::size_t n = si.size();
  for (std::size_t m = 0; m < n; ++m) {
    const double xlog = std::log(si[m]);
    so[m] = kBionCc[0] * std::exp(kBionCc[1] * xlog -
                                  kBionCc[2] * std::exp(kBionCc[3] * xlog)) +
            kBionCc[4] * std::exp(kBionCc[5] * xlog -
                                  kBionCc[6] * std::exp(kBionCc[7] * xlog));
  }
}

void Cion(const std::span<const double> si, const std::span<double> so,
          const double alpha) {
  const std::size_t n = si.size();
  if (alpha < 0.1) {
    for (std::size_t m = 0; m < n; ++m) so[m] = 0.0;
    return;
  }
  const double log_e = std::log(alpha);
  const double log_e2 = log_e * log_e;
  const double log_e3 = log_e2 * log_e;
  double cc[8];
  for (int ii = 0; ii < 8; ++ii) {
    cc[ii] = std::exp(kCionP[ii][0] + kCionP[ii][1] * log_e +
                      kCionP[ii][2] * log_e2 + kCionP[ii][3] * log_e3);
  }
  for (std::size_t m = 0; m < n; ++m) {
    const double log_y = std::log(si[m]);
    so[m] = cc[0] * std::exp(cc[1] * log_y - cc[2] * std::exp(cc[3] * log_y)) +
            cc[4] * std::exp(cc[5] * log_y - cc[6] * std::exp(cc[7] * log_y));
  }
}

void ApplyAurora(const DerivedConstants& constants, const Grid& grid,
                 State& state, const int time_level,
                 const OplusMagnetic& magnetic, const AuroraForcing& forcing,
                 const int lev0, const int lev1, const int lon0, const int lon1,
                 const int lat0, const int lat1, ThermalWorkspace* work) {
  AuroraOval oval = ResolveAuroraOval(forcing);
  const int nlon = lon1 - lon0 + 1;
  const int nmid = lev1 - lev0;
  const int nk = nmid + 1;
  std::vector<Column> col(static_cast<std::size_t>(nlon));

  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_he = constants.RmassInvHe();
  const double ri_n2 = constants.RmassInvN2();
  const double p0 = constants.P0();
  const double grav = constants.Grav();

  std::vector<double> p0ez(static_cast<std::size_t>(nmid));
  for (int k = lev0; k <= lev1 - 1; ++k) {
    p0ez[static_cast<std::size_t>(k - lev0)] =
        std::pow(p0 * constants.Expz(k) / (grav * 4.0e-6), 0.606);
  }

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const int c = i - lon0;
      Column& col_i = col[static_cast<std::size_t>(c)];
      const double dlat = magnetic.rlatm(i, lat);
      const double dlon = magnetic.rlonm(i, lat) - forcing.sunlon_rad;
      const int ihem = Hemisphere(dlat);
      const double ofda = std::sqrt(oval.offa[ihem] * oval.offa[ihem] +
                                    oval.dskofa[ihem] * oval.dskofa[ihem]);
      const double cosofa = std::cos(ofda);
      const double sinofa = std::sin(ofda);
      const double aslona = std::asin(oval.dskofa[ihem] / ofda);
      const double sinlat = std::sin(std::abs(dlat));
      const double coslat = std::cos(dlat);
      const double sinlon = std::sin(dlon + aslona);
      const double coslon = std::cos(dlon + aslona);
      const double colat =
          std::acos(cosofa * sinlat - sinofa * coslat * coslon);
      const double alon =
          std::fmod(std::atan2(sinlon * coslat,
                               sinlat * sinofa + cosofa * coslat * coslon) -
                        aslona + 3.0 * kPi,
                    2.0 * kPi) -
          kPi;

      const double cusplon = std::atan2(std::sin(alon - oval.phid[ihem]),
                                        std::cos(alon - oval.phid[ihem]));
      col_i.cusp = (std::exp(-std::pow((oval.theta0[ihem] - colat) / kS5, 2)) +
                    std::exp(-std::pow(
                        (kPiCusp - oval.theta0[ihem] - colat) / kS5, 2))) *
                   std::exp(-std::pow(cusplon / kS20, 2));

      const double lamda =
          std::atan2(std::sin(alon - oval.rrote), std::cos(alon - oval.rrote));
      const double coslamda = std::cos(lamda);
      const double aurmlt =
          std::atan2(std::sin(alon - oval.rroth), std::cos(alon - oval.rroth));
      const double halfwidth = oval.h0 * (1.0 - oval.rh * std::cos(aurmlt));
      const double dtheta = colat - oval.rrad[ihem];
      const double aurspread = std::exp(-std::pow(dtheta / halfwidth, 2));
      col_i.aurspread = aurspread;

      col_i.alfa = oval.alfa0 * (1.0 - oval.ralfa * coslamda);
      double eflux = oval.e0 * (1.0 - oval.ree * coslamda) * aurspread;
      col_i.flux = eflux / (kFacP2e * col_i.alfa);
      col_i.alfa2 = oval.alfa20 * (1.0 - oval.ralfa2 * coslamda);
      const double eflux2 = oval.e20 * (1.0 - oval.re2 * coslamda) * aurspread;
      col_i.flux2 = eflux2 / (kFacP2e * col_i.alfa2);
      col_i.drizl =
          dtheta > 0.0 ? std::exp(-std::pow(dtheta / oval.h0, 2)) : 1.0;
      work->qteaur(i, lat) = -7.0e8 * aurspread;
      // diags.F mkdiag_*: CUSP/DRIZZLE multiply by column energy; ALFA/NFLUX/EFLUX
      // are unchanged. Below 30 deg ionization is skipped, yet all five surfaces
      // are still written at every latitude. Defer eflux until after GAMERA override.
      work->cusp(i, lat) = col_i.cusp * oval.ec;
      if (forcing.amie && forcing.amie_ekvg != nullptr &&
          forcing.amie_efxg != nullptr) {
        const int nlon_g = grid.Nlon();
        const int nlonp4 = nlon_g + 4;
        int im2 = i - 2;
        if (i <= 2) {
          im2 = i - 2 + nlon_g;
        } else if (i >= nlonp4 - 1) {
          im2 = i - 2 - nlon_g;
        }
        const std::size_t slot =
            static_cast<std::size_t>(lat) * forcing.amie_nlonp1 + (im2 - 1);
        col_i.alfa = std::max(forcing.amie_ekvg[slot], 1.0) / 2.0;
        col_i.alfa2 = oval.alfa20;
        const double clat = std::acos(std::sin(std::abs(dlat)));
        col_i.flux =
            std::max(forcing.amie_efxg[slot] / (kFacP2e * col_i.alfa), 1.0e-20);
        if (clat - oval.rradp[ihem] > 0.0) {
          col_i.drizl =
              std::exp(-std::pow(2.0 * (clat - oval.rradp[ihem]) / kS10, 2.0));
        } else {
          col_i.drizl = 1.0;
        }
        col_i.flux2 =
            oval.e20 * (1.0 - oval.re2 * coslamda) *
            std::exp(-std::pow((clat - oval.rrad[ihem]) / halfwidth, 2.0)) /
            (kFacP2e * col_i.alfa2);
      }
      // aurora.F:632-635. Zero blows up ionization, so clamp at 0.01; update eflux accordingly.
      if (forcing.gamera && forcing.gamera_geng != nullptr &&
          forcing.gamera_gflx != nullptr) {
        const std::size_t slot =
            static_cast<std::size_t>(lat - 1) * (grid.Nlon() + 4) + (i - 1);
        col_i.alfa = std::max(forcing.gamera_geng[slot], 0.01);
        col_i.flux = std::max(forcing.gamera_gflx[slot], 0.01);
        eflux = col_i.flux * kFacP2e * col_i.alfa;
      }
      work->eflux(i, lat) = eflux;
      work->drizzle(i, lat) = col_i.drizl * oval.ed;
      work->alfa(i, lat) = col_i.alfa;
      work->nflux(i, lat) = col_i.flux;

      // aurora.F:638-671. AMIE uses aurbound and dlon_aur; otherwise use alon and colat.
      if (forcing.saps && forcing.saps_table != nullptr) {
        const double skp = forcing.kp < 1.0e35 ? forcing.kp : 0.0;
        if (skp >= 0.0 && skp <= 9.0) {
          double smlt = 0.0;
          double smlat = 0.0;
          if (forcing.amie && forcing.amie_aurbound != nullptr) {
            const int nlon_g = grid.Nlon();
            const int nlonp4 = nlon_g + 4;
            int im2 = i - 2;
            if (i <= 2) {
              im2 = i - 2 + nlon_g;
            } else if (i >= nlonp4 - 1) {
              im2 = i - 2 - nlon_g;
            }
            smlt = FortranModulo(12.0 + dlon / (kDtr * kH2deg), 24.0);
            smlat =
                (std::abs(forcing.amie_aurbound[static_cast<std::size_t>(ihem) *
                                                    nlon_g +
                                                (im2 - 1)]) -
                 std::abs(dlat)) /
                kDtr;
          } else {
            const double aurbound = oval.rrad[ihem] + halfwidth;
            smlt = FortranModulo(12.0 + alon / (kDtr * kH2deg), 24.0);
            smlat = (colat - aurbound) / kDtr;
          }
          if (smlat > 0.0 && smlat < 10.0) {
            const SapsDrift drift = forcing.saps_table->Drift(smlt, smlat, skp);
            const double sndec = magnetic.sndec(i, lat);
            const double csdec = magnetic.csdec(i, lat);
            double sui = 0.0;
            double svi = 0.0;
            if (ihem == 0) {
              sui = -drift.east * csdec - drift.north * sndec;
              svi = drift.east * sndec - drift.north * csdec;
            } else {
              sui = -drift.east * csdec + drift.north * sndec;
              svi = drift.east * sndec + drift.north * csdec;
            }
            for (int k = lev0; k <= lev1; ++k) {
              state.ui(k, i, lat) += sui * 100.0;
              state.vi(k, i, lat) += svi * 100.0;
            }
          }
        }
      }
    }

    // aurora.F:700-717. Skip ionization below 30 deg; qteaur has already been written.
    if (std::abs(grid.Glat(lat)) * kDtr < kPi / 6.0) {
      continue;
    }

    std::vector<double> qo2p_aur(static_cast<std::size_t>(nlon * nmid));
    std::vector<double> qop_aur(static_cast<std::size_t>(nlon * nmid));
    std::vector<double> qn2p_aur(static_cast<std::size_t>(nlon * nmid));
    auto at = [nmid](int m, int c) {
      return static_cast<std::size_t>(c * nmid + m);
    };

    std::vector<double> si(static_cast<std::size_t>(nmid));
    std::vector<double> ion(static_cast<std::size_t>(nmid));
    for (int c = 0; c < nlon; ++c) {
      const Column& col_i = col[static_cast<std::size_t>(c)];
      const int i = lon0 + c;
      const double falfa1 = col_i.alfa * col_i.flux;
      const double falfa2 = col_i.alfa2 * col_i.flux2;
      const double fcusp = col_i.cusp * oval.alfac * oval.fc;
      const double fdrizl = col_i.drizl * oval.alfad * oval.fd;

      auto deposit = [&](double energy) {
        for (int m = 0; m < nmid; ++m) {
          si[static_cast<std::size_t>(m)] =
              p0ez[static_cast<std::size_t>(m)] / energy;
        }
        // All four cion calls pass alfa1 as the third argument (aurora.F:824-827).
        if (forcing.use_cion) {
          Cion(si, ion, col_i.alfa);
        } else {
          Aion(si, ion);
        }
      };
      deposit(col_i.alfa);
      std::vector<double> ion1 = ion;
      deposit(col_i.alfa2);
      std::vector<double> ion2 = ion;
      deposit(kAlfac);
      std::vector<double> ionc = ion;
      deposit(kAlfad);
      const std::vector<double>& iond = ion;

      std::vector<double> ion3;
      std::vector<double> ion_sp;
      const double falfa3 = kAlfa30 * (kE30 * col_i.aurspread / 1.602e-6);
      if (forcing.add_helectron) {
        for (int m = 0; m < nmid; ++m) {
          si[static_cast<std::size_t>(m)] =
              p0ez[static_cast<std::size_t>(m)] / kAlfa30;
        }
        ion3.assign(static_cast<std::size_t>(nmid), 0.0);
        Aion(si, ion3);
      }
      if (forcing.add_sproton) {
        for (int m = 0; m < nmid; ++m) {
          const int k = lev0 + m;
          const double scht = state.scht(k, i, lat, time_level);
          const double xnm = state.xnmbar(k, i, lat, time_level);
          si[static_cast<std::size_t>(m)] =
              std::pow(scht * xnm / constants.Avo() / 0.00271, 0.58140) /
              kAlfaSp;
        }
        ion_sp.assign(static_cast<std::size_t>(nmid), 0.0);
        Bion(si, ion_sp);
      }

      for (int m = 0; m < nmid; ++m) {
        const int k = lev0 + m;
        const double scht = state.scht(k, i, lat, time_level);
        const double xnm = state.xnmbar(k, i, lat, time_level);
        const double o2_cm3 = xnm * state.o2(k, i, lat, time_level) * ri_o2;
        const double o1_cm3 = xnm * state.o1(k, i, lat, time_level) * ri_o1;
        const double he_cm3 = xnm * state.he(k, i, lat, time_level) * ri_he;
        const double n2_cm3 = xnm * state.n2(k, i, lat) * ri_n2;
        double qsum = falfa1 * ion1[static_cast<std::size_t>(m)] +
                      falfa2 * ion2[static_cast<std::size_t>(m)] +
                      fcusp * ionc[static_cast<std::size_t>(m)] +
                      fdrizl * iond[static_cast<std::size_t>(m)];
        if (forcing.add_helectron) {
          qsum += falfa3 * ion3[static_cast<std::size_t>(m)];
        }
        if (forcing.add_sproton) {
          const double falfa_sp = col_i.drizl * kFlxSp * 1.0e6 / (scht * 35.0);
          qsum += falfa_sp * ion_sp[static_cast<std::size_t>(m)];
        }
        qsum *= 1.0e3 / (scht * 35.0);
        const double denom =
            1.5 * o2_cm3 + 0.56 * o1_cm3 + 0.43 * he_cm3 + 1.15 * n2_cm3;
        qo2p_aur[at(m, c)] = qsum * o2_cm3 / denom;
        qop_aur[at(m, c)] = qsum * (0.5 * o2_cm3 + 0.56 * o1_cm3) / denom;
        qn2p_aur[at(m, c)] = qsum * 0.7 * n2_cm3 / denom;
      }
    }

    auto fold = [&](const std::vector<double>& aur, auto add) {
      for (int c = 0; c < nlon; ++c) {
        const int i = lon0 + c;
        std::vector<double> face(static_cast<std::size_t>(nk));
        for (int m = 1; m <= nmid - 1; ++m) {
          face[static_cast<std::size_t>(m)] =
              std::sqrt(aur[at(m, c)] * aur[at(m - 1, c)]);
        }
        face[0] = std::max(1.5 * aur[at(0, c)] - 0.5 * aur[at(1, c)], 0.0);
        face[static_cast<std::size_t>(nk - 1)] = std::max(
            1.5 * aur[at(nmid - 1, c)] - 0.5 * aur[at(nmid - 2, c)], 0.0);
        for (int m = 0; m < nk; ++m) {
          add(lev0 + m, i, face[static_cast<std::size_t>(m)]);
        }
      }
    };
    fold(qo2p_aur, [&](int k, int i, double v) { work->qo2p(k, i, lat) += v; });
    fold(qop_aur, [&](int k, int i, double v) { work->qop(k, i, lat) += v; });
    fold(qn2p_aur, [&](int k, int i, double v) {
      work->qn2p(k, i, lat) += v;
      work->qnp(k, i, lat) += (0.22 / 0.7) * v;
      work->qtef(k, i, lat) += 1.57 * v;
    });
  }
}

}  // namespace tiegcm
