#include "chemrates.h"

#include <cmath>
#include <cstddef>
#include <span>

#include "vmath.h"

namespace tiegcm {

void ChemRatesTdep(const State& state, int time_level, int lev0, int lev1,
                   int lon0, int lon1, int lat, double f107, double sfeps,
                   bool duff, ThermalWorkspace* work) {
  // Main loop batched along k: branchless transcendentals use libmvec
  // (Exp4/PowC4, within a few ULPs of scalar and well inside tolerances);
  // branched rk3/ra2 and sqrt terms stay scalar. Constant factors depending on
  // f107/sfeps/duff are hoisted outside the i loop.
  const double c_b80 = 1.0 + 0.11 * (f107 - 65.0) / 165.0;
  const double c_b90 = 1.0 + 0.2 * (f107 - 65.0) / 100.0;
  for (int i = lon0; i <= lon1; ++i) {
    const std::span<const double> c_tn =
        state.tn.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_te =
        state.te.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_ti =
        state.ti.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_sco2 =
        work->sco2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<const double> c_vo2 =
        work->vo2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_tvib = work->tvib.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk1 = work->rk1.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk2 = work->rk2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk3 = work->rk3.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk19 = work->rk19.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk20 = work->rk20.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rk25 = work->rk25.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_rkm12 =
        work->rkm12.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_ra1 = work->ra1.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_ra2 = work->ra2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_ra3 = work->ra3.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta1 =
        work->beta1.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta2 =
        work->beta2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta3 =
        work->beta3.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta5 =
        work->beta5.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta8 =
        work->beta8.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta9 =
        work->beta9.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta9n =
        work->beta9n.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_beta17 =
        work->beta17.ColumnK(lev0, lev1 - 1, i, lat);
    const double* __restrict__ p_tn = c_tn.data();
    const double* __restrict__ p_te = c_te.data();
    const double* __restrict__ p_ti = c_ti.data();
    const double* __restrict__ p_sco2 = c_sco2.data();
    const double* __restrict__ p_vo2 = c_vo2.data();
    double* __restrict__ p_tvib = c_tvib.data();
    double* __restrict__ p_rk1 = c_rk1.data();
    double* __restrict__ p_rk2 = c_rk2.data();
    double* __restrict__ p_rk3 = c_rk3.data();
    double* __restrict__ p_rk19 = c_rk19.data();
    double* __restrict__ p_rk20 = c_rk20.data();
    double* __restrict__ p_rk25 = c_rk25.data();
    double* __restrict__ p_rkm12 = c_rkm12.data();
    double* __restrict__ p_ra1 = c_ra1.data();
    double* __restrict__ p_ra2 = c_ra2.data();
    double* __restrict__ p_ra3 = c_ra3.data();
    double* __restrict__ p_beta1 = c_beta1.data();
    double* __restrict__ p_beta2 = c_beta2.data();
    double* __restrict__ p_beta3 = c_beta3.data();
    double* __restrict__ p_beta5 = c_beta5.data();
    double* __restrict__ p_beta8 = c_beta8.data();
    double* __restrict__ p_beta9 = c_beta9.data();
    double* __restrict__ p_beta9n = c_beta9n.data();
    double* __restrict__ p_beta17 = c_beta17.data();
    int k = lev0;
    for (; k + 4 - 1 <= lev1 - 1; k += 4) {
      constexpr double kInv300 = 1.0 / 300.0;
      double tn[4], te[4], ti1[4], ti2[4], ti3[4], fno2[4], fnvo2[4];
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        tn[t] = p_tn[n];
        te[t] = p_te[n];
        const double ti = p_ti[n];
        ti1[t] = (0.667 * ti + 0.333 * tn[t]) * kInv300;
        ti2[t] = (0.6363 * ti + 0.3637 * tn[t]) * kInv300;
        ti3[t] = 0.5 * (ti + tn[t]) * kInv300;
        fno2[t] = p_sco2[n];
        fnvo2[t] = p_vo2[n];
        p_tvib[n] = tn[t];
      }
      double a1[4], etvib[4], rkm12e[4], te300[4];
      double b1e[4], b8p[4], b9e[4], b9ne[4];
      for (int t = 0; t < 4; ++t) {
        const double inv_tn = 1.0 / tn[t];
        a1[t] = -22.85 / ti1[t];
        etvib[t] = -3353.0 * inv_tn;
        rkm12e[t] = 480.0 * inv_tn;
        te300[t] = 300.0 / te[t];
        b1e[t] = -3600.0 * inv_tn;
        b8p[t] = fno2[t];
        b9e[t] = -8.0e-21 * fno2[t];
        b9ne[t] = -8.0e-21 * fnvo2[t];
      }
      double rk1pow[4], rk1e[4], etv[4], rkm12v[4], ra1v[4], ra3v[4], be1[4];
      double pw38[4], be8[4], be9[4], be9n[4];
      double rk3p[4], ra2p[4];
      PowC4(ti1, -0.52, rk1pow);
      Exp4Inline(a1, rk1e);
      Exp4Inline(etvib, etv);
      Exp4Inline(rkm12e, rkm12v);
      Exp4Inline(b1e, be1);
      if (ti3[0] >= 5.0 && ti3[1] >= 5.0 && ti3[2] >= 5.0 && ti3[3] >= 5.0) {
        PowC4(ti3, 0.2, rk3p);
        for (int t = 0; t < 4; ++t) rk3p[t] *= 5.2e-11;
      } else if (ti3[0] < 5.0 && ti3[1] < 5.0 && ti3[2] < 5.0 && ti3[3] < 5.0) {
        PowC4(ti3, -0.44, rk3p);
        for (int t = 0; t < 4; ++t) rk3p[t] *= 1.4e-10;
      } else {
        for (int t = 0; t < 4; ++t) {
          rk3p[t] = 300.0 * ti3[t] >= 1500.0
                        ? 5.2e-11 * std::pow(ti3[t], 0.2)
                        : 1.4e-10 * std::pow(ti3[t], -0.44);
        }
      }
      if (te[0] >= 1200.0 && te[1] >= 1200.0 && te[2] >= 1200.0 &&
          te[3] >= 1200.0) {
        PowC4Triple(te300, 0.85, 0.39, 0.55, ra1v, ra3v, ra2p);
        for (int t = 0; t < 4; ++t) ra2p[t] *= 1.6e-7;
      } else if (te[0] < 1200.0 && te[1] < 1200.0 && te[2] < 1200.0 &&
                 te[3] < 1200.0) {
        PowC4Triple(te300, 0.85, 0.39, 0.7, ra1v, ra3v, ra2p);
        for (int t = 0; t < 4; ++t) ra2p[t] *= 2.7e-7;
      } else {
        PowC4(te300, 0.85, ra1v);
        PowC4(te300, 0.39, ra3v);
        for (int t = 0; t < 4; ++t) {
          ra2p[t] = te[t] >= 1200.0 ? 1.6e-7 * std::pow(te300[t], 0.55)
                                    : 2.7e-7 * std::pow(te300[t], 0.7);
        }
      }
      // Nightside sco2/vo2 = 1e76 puts exponents well below -690; zero directly to skip 4 libmvec calls.
      if (fno2[0] >= 1.0e30 && fno2[1] >= 1.0e30 && fno2[2] >= 1.0e30 &&
          fno2[3] >= 1.0e30) {
        for (int t = 0; t < 4; ++t) {
          be8[t] = 0.0;
          be9[t] = 0.0;
        }
      } else {
        PowC4(b8p, 0.38, pw38);
        double b8e[4];
        for (int t = 0; t < 4; ++t) b8e[t] = -1.0e-8 * pw38[t];
        Exp4Inline(b8e, be8);
        Exp4Inline(b9e, be9);
      }
      if (fnvo2[0] >= 1.0e30 && fnvo2[1] >= 1.0e30 && fnvo2[2] >= 1.0e30 &&
          fnvo2[3] >= 1.0e30) {
        for (int t = 0; t < 4; ++t) be9n[t] = 0.0;
      } else {
        Exp4Inline(b9ne, be9n);
      }
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        const double rk1v = 1.6e-11 * rk1pow[t] + 5.5e-11 * rk1e[t];
        double rk2 = (8.6e-14 * ti2[t] - 5.92e-13) * ti2[t] + 1.533e-12;
        rk2 = (((((270.0 * etv[t] + 220.0) * etv[t] + 85.0) * etv[t] + 38.0) *
                    etv[t] +
                1.0) *
                   rk2 * etv[t] +
               rk2) *
              (1.0 - etv[t]);
        p_rk1[n] = rk1v;
        p_rk2[n] = rk2;
        p_rk3[n] = rk3p[t];
        const double sq_te300 = std::sqrt(te300[t]);
        p_rk19[n] = 4.0e-8 * sq_te300;
        p_rk20[n] = 1.5e-7 * sq_te300;
        p_rk25[n] = 6.6e-8 * sq_te300;
        p_rkm12[n] = 9.59e-34 * rkm12v[t];
        p_ra1[n] = 4.2e-7 * ra1v[t];
        p_ra2[n] = ra2p[t];
        p_ra3[n] = 1.8e-7 * ra3v[t];
        p_beta1[n] = 1.5e-11 * be1[t];
        p_beta2[n] = duff ? 6.2e-12 * tn[t] / 300.0 : 5.0e-12;
        p_beta3[n] = 3.4e-11 * std::sqrt(tn[t] / 300.0);
        p_beta5[n] = 3.6e-10 * std::sqrt(te[t] / 300.0);
        p_beta8[n] = 4.5e-6 * c_b80 * be8[t] * sfeps;
        p_beta9[n] = 2.91e11 * c_b90 * 2.0e-18 * be9[t] * sfeps;
        p_beta9n[n] = 5.0e9 * c_b90 * 2.0e-18 * be9n[t] * sfeps;
        p_beta17[n] = 1.0e-32 * sq_te300;
      }
    }
    for (; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double tn = p_tn[n];
      const double te = p_te[n];
      const double ti = p_ti[n];
      const double ti1 = (0.667 * ti + 0.333 * tn) / 300.0;
      const double ti2 = (0.6363 * ti + 0.3637 * tn) / 300.0;
      const double ti3 = 0.5 * (ti + tn) / 300.0;
      p_rk1[n] =
          1.6e-11 * std::pow(ti1, -0.52) + 5.5e-11 * std::exp(-22.85 / ti1);
      double rk2 = (8.6e-14 * ti2 - 5.92e-13) * ti2 + 1.533e-12;
      p_tvib[n] = tn;
      const double etvib = std::exp(-3353.0 / p_tvib[n]);
      rk2 =
          (((((270.0 * etvib + 220.0) * etvib + 85.0) * etvib + 38.0) * etvib +
            1.0) *
               rk2 * etvib +
           rk2) *
          (1.0 - etvib);
      p_rk2[n] = rk2;
      p_rk3[n] = 300.0 * ti3 >= 1500.0 ? 5.2e-11 * std::pow(ti3, 0.2)
                                       : 1.4e-10 * std::pow(ti3, -0.44);
      p_rk19[n] = 4.0e-8 * std::sqrt(300.0 / te);
      p_rk20[n] = 1.5e-7 * std::sqrt(300.0 / te);
      p_rk25[n] = 6.6e-8 * std::sqrt(300.0 / te);
      p_rkm12[n] = 9.59e-34 * std::exp(480.0 / tn);
      p_ra1[n] = 4.2e-7 * std::pow(300.0 / te, 0.85);
      p_ra2[n] = te >= 1200.0 ? 1.6e-7 * std::pow(300.0 / te, 0.55)
                              : 2.7e-7 * std::pow(300.0 / te, 0.7);
      p_ra3[n] = 1.8e-7 * std::pow(300.0 / te, 0.39);
      p_beta1[n] = 1.5e-11 * std::exp(-3600.0 / tn);
      p_beta2[n] = duff ? 6.2e-12 * tn / 300.0 : 5.0e-12;
      p_beta3[n] = 3.4e-11 * std::sqrt(tn / 300.0);
      p_beta5[n] = 3.6e-10 * std::sqrt(te / 300.0);
      const double fno2 = p_sco2[n];
      const double fnvo2 = p_vo2[n];
      p_beta8[n] =
          4.5e-6 * c_b80 * std::exp(-1.0e-8 * std::pow(fno2, 0.38)) * sfeps;
      p_beta9[n] =
          2.91e11 * c_b90 * 2.0e-18 * std::exp(-8.0e-21 * fno2) * sfeps;
      p_beta9n[n] =
          5.0e9 * c_b90 * 2.0e-18 * std::exp(-8.0e-21 * fnvo2) * sfeps;
      p_beta17[n] = 1.0e-32 * std::sqrt(300.0 / te);
    }
  }
  for (int i = lon0; i <= lon1; ++i) {
    const double fno2 = work->sco2(lev1, i, lat);
    const double fnvo2 = work->vo2(lev1, i, lat);
    work->beta8(lev1, i, lat) = 4.5e-6 * (1.0 + 0.11 * (f107 - 65.0) / 165.0) *
                                std::exp(-1.0e-8 * std::pow(fno2, 0.38));
    work->beta9(lev1, i, lat) = 2.91e11 * (1.0 + 0.2 * (f107 - 65.0) / 100.0) *
                                2.0e-18 * std::exp(-8.0e-21 * fno2);
    work->beta9n(lev1, i, lat) = 5.0e9 * (1.0 + 0.2 * (f107 - 65.0) / 100.0) *
                                 2.0e-18 * std::exp(-8.0e-21 * fnvo2);
  }
}

}  // namespace tiegcm
