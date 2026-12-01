#include "qrj.h"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <vector>

#include "inverse.h"
#include "solar_tables.h"
#include "vmath.h"

namespace tiegcm {
namespace {

constexpr double kDo2 = 8.203e-12;
constexpr double kDo22 = 1.1407e-11;
constexpr double kAband = 0.143;
constexpr double kBband = 9.64e8;
constexpr double kCband = 9.03e-19;
constexpr double kE3 = 0.33;
constexpr double kHc = 1.9845e-16;
constexpr double kEuvEfficiency = 0.05;

struct BoundaryMix {
  Eigen::Matrix<double, 3, 3> b = Eigen::Matrix<double, 3, 3>::Zero();
  Eigen::Vector3d fb = Eigen::Vector3d::Zero();
};

BoundaryMix LowerBoundaryMix(double dz) {
  constexpr double kAlfa = 0.22 + 0.014;
  constexpr double kPshelb = 0.1154e-5;
  Eigen::Matrix<double, 3, 3> e = Eigen::Matrix<double, 3, 3>::Zero();
  Eigen::Matrix<double, 3, 3> f = Eigen::Matrix<double, 3, 3>::Zero();
  e(1, 1) = 1.0;
  f(0, 0) = 1.0;
  f(0, 1) = 1.0;
  f(1, 1) = -1.0;
  f(2, 2) = 1.0;
  const Eigen::Matrix<double, 3, 3> left = e / dz - 0.5 * f;
  const Eigen::Matrix<double, 3, 3> right = e / dz + 0.5 * f;
  const Eigen::Matrix<double, 3, 3> inverse = Inverse3(left);
  BoundaryMix mix;
  mix.b = inverse * right;
  mix.fb << -kAlfa, 0.0, -kPshelb;
  mix.fb = inverse * mix.fb;
  return mix;
}

// Write n values of exp(-x) into y. Process chunks of 4 via AVX2 libmvec, and
// keep the tail on scalar std::exp (avoids AVX-512 frequency downclocking).
void ExpNegInto(const double* x, double* y, int n) {
  int t = 0;
  for (; t + 4 <= n; t += 4) {
    ExpNeg4(x + t, y + t);
  }
  for (; t < n; ++t) {
    y[t] = (x[t] < 690.0) ? std::exp(-x[t]) : 0.0;
  }
}

}  // namespace

void SolarHeating(const DerivedConstants& constants,
                  const SolarSpectrum& spectrum, const State& state,
                  int time_level, int lev0, int lev1, int lon0, int lon1,
                  int lat, double f107, double sfeps, ThermalWorkspace* work,
                  const double* eclipse_factor) {
  const int nlev = lev1 - lev0 + 1;
  static thread_local std::vector<double> o2i_col, o1i_col, n2i_col;
  o2i_col.resize(static_cast<std::size_t>(nlev));
  o1i_col.resize(static_cast<std::size_t>(nlev));
  n2i_col.resize(static_cast<std::size_t>(nlev));
  double* __restrict__ po2i = o2i_col.data();
  double* __restrict__ po1i = o1i_col.data();
  double* __restrict__ pn2i = n2i_col.data();

  static thread_local double cached_dz = -1.0;
  static thread_local BoundaryMix cached_mix;
  if (cached_dz != constants.Dz()) {
    cached_dz = constants.Dz();
    cached_mix = LowerBoundaryMix(cached_dz);
  }
  const BoundaryMix& mix = cached_mix;

  const double rinv_o2 = constants.RmassInvO2();
  const double rinv_o1 = constants.RmassInvO1();
  const double rinv_n2 = constants.RmassInvN2();
  const double rinv_no = constants.RmassInvNo();
  const double q_eff_avo = kEuvEfficiency * constants.Avo();
  const double srb_scale = (1.0 + 0.11 * (f107 - 65.0) / 165.0) * sfeps;
  const double avo_rinv_o2 = constants.Avo() * rinv_o2;

  // Hoist bin constants for the main (22 bins) and source (15 bins) bands once
  // outside the column loop.
  constexpr int kEuvBins = SolarSpectrum::kBins - SolarSpectrum::kSrcBins;
  constexpr int kSrc = SolarSpectrum::kSrcBins;
  double sig_o2[kEuvBins], sig_o[kEuvBins], sig_n2[kEuvBins];
  double c_dio2[kEuvBins], c_din2[kEuvBins], c_qn2p[kEuvBins], c_qo2p[kEuvBins];
  double c_qop2p[kEuvBins], c_qop2d[kEuvBins], c_qop[kEuvBins], c_rj[kEuvBins];
  double c_qtef[kEuvBins], c_qo2h[kEuvBins], c_qo1h[kEuvBins], c_qn2h[kEuvBins];
  for (int t = 0; t < kEuvBins; ++t) {
    const std::size_t w = static_cast<std::size_t>(SolarSpectrum::kSrcBins + t);
    const double s0 = spectrum.sigma[0][w];
    const double s1 = spectrum.sigma[1][w];
    const double s2 = spectrum.sigma[2][w];
    const double f = spectrum.feuv[w];
    const double hf = kHc * spectrum.wavelength_inv[w] * f;
    sig_o2[t] = s0;
    sig_o[t] = s1;
    sig_n2[t] = s2;
    const double ao2 = f * s0;
    const double ao = f * s1;
    const double an2 = f * s2;
    const double io2 = ao2 * solar_tables::kBPhotonIO2[w];
    const double io = ao * solar_tables::kBPhotonIO[w];
    const double in2 = an2 * solar_tables::kBPhotonIN2[w];
    c_dio2[t] =
        ao2 * solar_tables::kbro2DIPh[w] + io2 * solar_tables::kbro2DIEl[w];
    c_din2[t] =
        an2 * solar_tables::kbrn2DIPh[w] + in2 * solar_tables::kbrn2DIEl[w];
    c_qn2p[t] = in2 + in2 * solar_tables::kBElectronIN2[w];
    c_qo2p[t] = io2 + io2 * solar_tables::kBElectronIO2[w];
    c_qop2p[t] =
        ao * solar_tables::kbrop2pPh[w] + io * solar_tables::kbrop2pEl[w];
    c_qop2d[t] =
        ao * solar_tables::kbrop2dPh[w] + io * solar_tables::kbrop2dEl[w];
    c_qop[t] =
        ao * solar_tables::kbrop4sPh[w] + io * solar_tables::kbrop4sEl[w];
    c_rj[t] = ao2 * solar_tables::kbro2DPh[w] + io2 * solar_tables::kbro2DEl[w];
    c_qtef[t] =
        an2 * solar_tables::kbrn2DPh[w] + in2 * solar_tables::kbrn2DEl[w];
    c_qo2h[t] = hf * s0;
    c_qo1h[t] = hf * s1;
    c_qn2h[t] = hf * s2;
  }
  double src_sig[kSrc], src_sf_base[kSrc], src_hwd[kSrc];
  for (int bin = 0; bin < kSrc; ++bin) {
    const std::size_t w = static_cast<std::size_t>(bin);
    src_sig[bin] = spectrum.sigsrc[w];
    src_sf_base[bin] = spectrum.sigsrc[w] * spectrum.fsrc[w];
    src_hwd[bin] = kHc * spectrum.src_wavelength_inv[w] - kDo22;
  }

  // Fuse the four passes into a single column-wise pass (interface mixing ratios
  // stay in a 456 B L1 column buffer, qtot/rj/sco2/dens are read/written once
  // per column, and nightside skipping applies to the tail levels as well).
  for (int i = lon0; i <= lon1; ++i) {
    const double ecl = (eclipse_factor != nullptr) ? eclipse_factor[i] : 1.0;
    const double* __restrict__ p_o2 =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_he =
        state.he.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2 =
        state.n2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_no =
        state.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_beta9 =
        work->beta9.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_sco2 =
        work->sco2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_sco1 =
        work->sco1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_scn2 =
        work->scn2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_dens =
        state.xnmbari.ColumnK(lev0, lev1, i, lat, time_level).data();

    double* __restrict__ p_qtot =
        work->qtotal.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qo2p = work->qo2p.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qn2p = work->qn2p.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qnp = work->qnp.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qop = work->qop.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qop2p =
        work->qop2p.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qop2d =
        work->qop2d.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qtef = work->qtef.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_rj = work->rj.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qnop = work->qnop.ColumnK(lev0, lev1, i, lat).data();

#pragma GCC ivdep
    for (int k = 0; k < nlev - 1; ++k) {
      po2i[k + 1] = 0.5 * (p_o2[k] + p_o2[k + 1]);
      po1i[k + 1] = 0.5 * (p_o1[k] + p_o1[k + 1]);
      pn2i[k + 1] = 0.5 * (p_n2[k] + p_n2[k + 1]);
    }
    const double o2 = p_o2[0];
    const double o1 = p_o1[0];
    const double he = p_he[0];
    const double hei0 = 0.5 * (mix.b(2, 0) * o2 + mix.b(2, 1) * o1 +
                               (mix.b(2, 2) + 1.0) * he + mix.fb(2));
    po2i[0] = 0.5 * ((mix.b(0, 0) + 1.0) * o2 + mix.b(0, 1) * o1 +
                     mix.b(0, 2) * he + mix.fb(0));
    po1i[0] = 0.5 * (mix.b(1, 0) * o2 + (mix.b(1, 1) + 1.0) * o1 +
                     mix.b(1, 2) * he + mix.fb(1));
    pn2i[0] = 1.0 - po2i[0] - po1i[0] - hei0;

    p_qnop[0] = p_beta9[0] * p_no[0] * p_dens[0] * rinv_no;
#pragma GCC ivdep
    for (int k = 1; k < nlev; ++k) {
      p_qnop[k] =
          p_beta9[k] * 0.5 * (p_no[k] + p_no[k - 1]) * p_dens[k] * rinv_no;
    }

    int n = 0;
    for (; n + 4 <= nlev; n += 4) {
      double qo2h[4] = {}, qo1h[4] = {}, qn2h[4] = {};
      double rj[4] = {}, qtef[4] = {}, qop2p[4] = {};
      double qop2d[4] = {}, qo2p[4] = {}, qop[4] = {}, qn2p[4] = {};
      double dio2[4] = {}, din2[4] = {};
      double sco2[4], sco1[4], scn2[4], mn_o2[4], mn_o1[4], mn_n2[4];
      double quench[4], src_heat[4] = {};
      for (int m = 0; m < 4; ++m) {
        sco2[m] = p_sco2[n + m];
        sco1[m] = p_sco1[n + m];
        scn2[m] = p_scn2[n + m];
        mn_o2[m] = po2i[n + m] * rinv_o2;
        mn_o1[m] = po1i[n + m] * rinv_o1;
        mn_n2[m] = pn2i[n + m] * rinv_n2;
      }
      bool all_night = true;
      for (int m = 0; m < 4; ++m) {
        if (sco2[m] < 1.0e25 || sco1[m] < 1.0e25 || scn2[m] < 1.0e25) {
          all_night = false;
          break;
        }
      }
      if (!all_night) {
        int active_t[kEuvBins];
        double active_att[kEuvBins][4];
        int n_act = 0;
        for (int t = 0; t < kEuvBins; ++t) {
          const double s0 = sig_o2[t], s1 = sig_o[t], s2 = sig_n2[t];
          double opt[4];
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            opt[m] = s0 * sco2[m] + s1 * sco1[m] + s2 * scn2[m];
          }
          if (opt[0] >= 690.0 && opt[1] >= 690.0 && opt[2] >= 690.0 &&
              opt[3] >= 690.0) {
            continue;
          }
          ExpNeg4(opt, active_att[n_act]);
          active_t[n_act] = t;
          ++n_act;
        }
        for (int u = 0; u < n_act; ++u) {
          const int t = active_t[u];
          const double* __restrict__ att = active_att[u];
          const double k_dio2 = c_dio2[t], k_din2 = c_din2[t];
          const double k_qn2p = c_qn2p[t], k_qo2p = c_qo2p[t];
          const double k_qop2p = c_qop2p[t], k_qop2d = c_qop2d[t];
          const double k_qop = c_qop[t], k_rj = c_rj[t], k_qtef = c_qtef[t];
          const double k_qo2h = c_qo2h[t], k_qo1h = c_qo1h[t],
                       k_qn2h = c_qn2h[t];
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            const double a = att[m];
            dio2[m] += a * k_dio2;
            din2[m] += a * k_din2;
            qn2p[m] += a * k_qn2p;
            qo2p[m] += a * k_qo2p;
            qop2p[m] += a * k_qop2p;
            qop2d[m] += a * k_qop2d;
            qop[m] += a * k_qop;
            rj[m] += a * k_rj;
            qtef[m] += a * k_qtef;
            qo2h[m] += a * k_qo2h;
            qo1h[m] += a * k_qo1h;
            qn2h[m] += a * k_qn2h;
          }
        }
      }

      bool all_night_src = true;
      for (int m = 0; m < 4; ++m) {
        if (sco2[m] < 1.0e25) {
          all_night_src = false;
          break;
        }
      }
      double rj_src[4] = {};
      if (!all_night_src) {
        for (int m = 0; m < 4; ++m) {
          const double qd =
              p_dens[n + m] * (solar_tables::kquench[0] * mn_n2[m] +
                               solar_tables::kquench[1] * mn_o2[m]);
          quench[m] =
              solar_tables::kquench[2] * qd / (solar_tables::kquench[3] + qd);
        }
        for (int bin = 0; bin < kSrc; ++bin) {
          const double sig = src_sig[bin];
          double opt[4], att[4];
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            opt[m] = sig * sco2[m];
          }
          if (opt[0] >= 690.0 && opt[1] >= 690.0 && opt[2] >= 690.0 &&
              opt[3] >= 690.0) {
            continue;
          }
          ExpNeg4(opt, att);
          const double sf = src_sf_base[bin] * ecl;
          const double hw_d = src_hwd[bin];
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            const double sigchap = sf * att[m];
            src_heat[m] += sigchap * (hw_d + quench[m]);
            rj_src[m] += sigchap;
          }
        }
      }

#pragma GCC ivdep
      for (int m = 0; m < 4; ++m) {
        const double density = p_dens[n + m];
        const double dn_o2 = mn_o2[m] * density * ecl;
        const double dn_o1 = mn_o1[m] * density * ecl;
        const double dn_n2 = mn_n2[m] * density * ecl;
        const double di_o2 = dio2[m] * dn_o2;
        const double di_n2 = din2[m] * dn_n2;
        const double qtot_euv =
            (qo2h[m] * mn_o2[m] + qo1h[m] * mn_o1[m] + qn2h[m] * mn_n2[m]) *
            ecl * q_eff_avo;
        const double s2 = sco2[m];
        const double p3f =
            s2 >= 1.0e18
                ? (1.0 / (kAband * s2 + kBband * std::sqrt(s2))) * srb_scale
                : kCband * srb_scale;
        const double o2fac = avo_rinv_o2 * po2i[n + m];
        p_qtot[n + m] = qtot_euv + src_heat[m] * o2fac + p3f * o2fac * kE3;
        p_qo2p[n + m] = qo2p[m] * dn_o2 - di_o2;
        p_qn2p[n + m] = qn2p[m] * dn_n2 - di_n2;
        p_qnp[n + m] = di_n2;
        p_qop[n + m] = qop[m] * dn_o1 + 0.54 * di_o2;
        p_qop2p[n + m] = qop2p[m] * dn_o1 + 0.22 * di_o2;
        p_qop2d[n + m] = qop2d[m] * dn_o1 + 0.24 * di_o2;
        p_qtef[n + m] = 2.0 * qtef[m] * dn_n2 + di_n2;
        p_rj[n + m] = rj[m] * ecl + rj_src[m] + p3f / kDo2;
      }
    }

    for (; n < nlev; ++n) {
      const double sco2 = p_sco2[n];
      const double sco1 = p_sco1[n];
      const double scn2 = p_scn2[n];
      const double mn_o2 = po2i[n] * rinv_o2;
      const double mn_o1 = po1i[n] * rinv_o1;
      const double mn_n2 = pn2i[n] * rinv_n2;
      double qo2h = 0.0, qo1h = 0.0, qn2h = 0.0, rj = 0.0, qtef = 0.0;
      double qop2p = 0.0, qop2d = 0.0, qo2p = 0.0, qop = 0.0, qn2p = 0.0;
      double dio2 = 0.0, din2 = 0.0;
      if (sco2 < 1.0e25 || sco1 < 1.0e25 || scn2 < 1.0e25) {
        double optical[kEuvBins], atten[kEuvBins];
        for (int t = 0; t < kEuvBins; ++t) {
          optical[t] = sig_o2[t] * sco2 + sig_o[t] * sco1 + sig_n2[t] * scn2;
        }
        ExpNegInto(optical, atten, kEuvBins);
        for (int t = 0; t < kEuvBins; ++t) {
          const double a = atten[t];
          dio2 += a * c_dio2[t];
          din2 += a * c_din2[t];
          qn2p += a * c_qn2p[t];
          qo2p += a * c_qo2p[t];
          qop2p += a * c_qop2p[t];
          qop2d += a * c_qop2d[t];
          qop += a * c_qop[t];
          rj += a * c_rj[t];
          qtef += a * c_qtef[t];
          qo2h += a * c_qo2h[t];
          qo1h += a * c_qo1h[t];
          qn2h += a * c_qn2h[t];
        }
      }
      const double density = p_dens[n];
      double src_heat = 0.0;
      double rj_src = 0.0;
      if (sco2 < 1.0e25) {
        const double quench_den = density * (solar_tables::kquench[0] * mn_n2 +
                                             solar_tables::kquench[1] * mn_o2);
        const double quench = solar_tables::kquench[2] * quench_den /
                              (solar_tables::kquench[3] + quench_den);
        double src_opt[kSrc], src_att[kSrc];
        for (int bin = 0; bin < kSrc; ++bin) {
          src_opt[bin] = src_sig[bin] * sco2;
        }
        ExpNegInto(src_opt, src_att, kSrc);
        for (int bin = 0; bin < kSrc; ++bin) {
          const double sigchap = src_sf_base[bin] * src_att[bin] * ecl;
          src_heat += sigchap * (src_hwd[bin] + quench);
          rj_src += sigchap;
        }
      }
      const double dn_o2 = mn_o2 * density * ecl;
      const double dn_o1 = mn_o1 * density * ecl;
      const double dn_n2 = mn_n2 * density * ecl;
      const double di_o2 = dio2 * dn_o2;
      const double di_n2 = din2 * dn_n2;
      const double qtot_euv =
          (qo2h * mn_o2 + qo1h * mn_o1 + qn2h * mn_n2) * ecl * q_eff_avo;
      const double p3f =
          sco2 >= 1.0e18
              ? (1.0 / (kAband * sco2 + kBband * std::sqrt(sco2))) * srb_scale
              : kCband * srb_scale;
      const double o2fac = avo_rinv_o2 * po2i[n];
      p_qtot[n] = qtot_euv + src_heat * o2fac + p3f * o2fac * kE3;
      p_qo2p[n] = qo2p * dn_o2 - di_o2;
      p_qn2p[n] = qn2p * dn_n2 - di_n2;
      p_qnp[n] = di_n2;
      p_qop[n] = qop * dn_o1 + 0.54 * di_o2;
      p_qop2p[n] = qop2p * dn_o1 + 0.22 * di_o2;
      p_qop2d[n] = qop2d * dn_o1 + 0.24 * di_o2;
      p_qtef[n] = 2.0 * qtef * dn_n2 + di_n2;
      p_rj[n] = rj * ecl + rj_src + p3f / kDo2;
    }
  }
}

}  // namespace tiegcm
