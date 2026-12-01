#include "newton.h"

#include <cmath>
#include <iterator>
#include <vector>

#include "interp.h"
#include "vmath.h"

namespace tiegcm {

void NewtonCooling(const DerivedConstants& constants, const Grid& grid,
                   const State& state, int time_level, int year, int day,
                   double seconds, int lev0, int lev1, int lon0, int lon1,
                   int lat, ThermalWorkspace* work) {
  (void)grid;
  const double co2u = DerivedConstants::Co2MixingRatio(year, day, seconds);
  for (int i = lon0; i <= lon1; ++i) {
    std::vector<double> xmco2(static_cast<std::size_t>(lev1 - lev0 + 1));
    xmco2[0] = 0.25 * constants.RmassCo2() *
               (1.0 / state.barm(1, i, lat, time_level) +
                1.0 / state.barm(2, i, lat, time_level)) *
               constants.Dz();
    for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
      xmco2[static_cast<std::size_t>(k - lev0)] =
          xmco2[static_cast<std::size_t>(k - 1 - lev0)] +
          constants.RmassCo2() / state.barm(k, i, lat, time_level) *
              constants.Dz();
    }
    const std::span<const double> c_tn =
        state.tn.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_o2 =
        state.o2.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_n2 =
        state.n2.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<const double> c_o1 =
        state.o1.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_no =
        state.no.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_xnmbar =
        state.xnmbar.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_cp = work->cp.ColumnK(lev0, lev1, i, lat);
    const std::span<double> c_coolimp =
        work->cool_imp.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_coolexp =
        work->cool_exp.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_co2 =
        work->co2_cool.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_nocool =
        work->no_cool.ColumnK(lev0, lev1 - 1, i, lat);
    const double* __restrict__ p_tn = c_tn.data();
    const double* __restrict__ p_o2 = c_o2.data();
    const double* __restrict__ p_n2 = c_n2.data();
    const double* __restrict__ p_o1 = c_o1.data();
    const double* __restrict__ p_no = c_no.data();
    const double* __restrict__ p_xnmbar = c_xnmbar.data();
    const double* __restrict__ p_cp = c_cp.data();
    double* __restrict__ p_coolimp = c_coolimp.data();
    double* __restrict__ p_coolexp = c_coolexp.data();
    double* __restrict__ p_co2 = c_co2.data();
    double* __restrict__ p_nocool = c_nocool.data();
    const double rO2 = constants.RmassInvO2();
    const double rN2 = constants.RmassInvN2();
    const double rO1 = constants.RmassInvO1();
    const double rNo = constants.RmassInvNo();
    const double avo = constants.Avo();
    const double expz1 = constants.Expz(1);
    const double expzmi = constants.ExpzmidInv();
    const double boltz = constants.Boltz();
    int k = lev0;
    for (; k + 4 - 1 <= lev1 - 1; k += 4) {
      double e1[4], e2[4], e3[4];
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        e1[t] = -xmco2[n];
        e2[t] = -960.0 / p_tn[n];
        e3[t] = -2700.0 / p_tn[n];
      }
      double v1[4], v2[4], v3[4];
      Exp4(e1, v1);
      Exp4(e2, v2);
      Exp4(e3, v3);
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        const double tn = p_tn[n];
        const double nco2 =
            co2u * constants.P0() * expz1 * expzmi / (boltz * tn) * v1[t];
        const double aco2 =
            tn >= 200.0 ? 2.5e-15 * (1.0 + 0.03 * (tn - 200.0)) : 2.5e-15;
        double bco2 = 1.4e-12;
        if (tn < 260.0) {
          bco2 = 1.56e-12;
        } else if (tn <= 300.0) {
          bco2 = (2.6 - 0.004 * tn) * 1.0e-12;
        }
        const double co2_cool =
            2.65e-13 * nco2 * v2[t] * avo *
            ((p_o2[n] * rO2 + p_n2[n] * rN2) * aco2 + p_o1[n] * rO1 * bco2);
        const double ano =
            p_xnmbar[n] * (4.2e-11 * p_o1[n] * rO1 + 2.4e-14 * p_o2[n] * rO2);
        const double no_cool =
            4.956e-12 * (avo * p_no[n] * rNo) * (ano / (ano + 13.3)) * v3[t];
        const double cp_mid = 0.5 * (p_cp[n] + p_cp[n + 1]);
        p_coolimp[n] =
            (2700.0 * no_cool + 960.0 * co2_cool) / (cp_mid * tn * tn);
        p_coolexp[n] =
            ((1.0 - 2700.0 / tn) * no_cool + (1.0 - 960.0 / tn) * co2_cool) *
            constants.Expz(k + t);
        p_co2[n] = co2_cool;
        p_nocool[n] = no_cool;
      }
    }
    for (; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double tn = p_tn[n];
      const double nco2 = co2u * constants.P0() * expz1 * expzmi /
                          (boltz * tn) * std::exp(-xmco2[n]);
      const double aco2 =
          tn >= 200.0 ? 2.5e-15 * (1.0 + 0.03 * (tn - 200.0)) : 2.5e-15;
      double bco2 = 1.4e-12;
      if (tn < 260.0) {
        bco2 = 1.56e-12;
      } else if (tn <= 300.0) {
        bco2 = (2.6 - 0.004 * tn) * 1.0e-12;
      }
      const double co2_cool =
          2.65e-13 * nco2 * std::exp(-960.0 / tn) * avo *
          ((p_o2[n] * rO2 + p_n2[n] * rN2) * aco2 + p_o1[n] * rO1 * bco2);
      const double ano =
          p_xnmbar[n] * (4.2e-11 * p_o1[n] * rO1 + 2.4e-14 * p_o2[n] * rO2);
      const double no_cool = 4.956e-12 * (avo * p_no[n] * rNo) *
                             (ano / (ano + 13.3)) * std::exp(-2700.0 / tn);
      const double cp_mid = 0.5 * (p_cp[n] + p_cp[n + 1]);
      p_coolimp[n] = (2700.0 * no_cool + 960.0 * co2_cool) / (cp_mid * tn * tn);
      p_coolexp[n] =
          ((1.0 - 2700.0 / tn) * no_cool + (1.0 - 960.0 / tn) * co2_cool) *
          constants.Expz(k);
      p_co2[n] = co2_cool;
      p_nocool[n] = no_cool;
    }
    // newton.F:126-127: copy lev1-1 to top level before handing to mkdiag.
    work->co2_cool(lev1, i, lat) = work->co2_cool(lev1 - 1, i, lat);
    work->no_cool(lev1, i, lat) = work->no_cool(lev1 - 1, i, lat);
  }
}

void NewtonAtomicOxygen(const DerivedConstants& constants, const Grid& grid,
                        const State& state, int time_level, int lev0, int lev1,
                        int lon0, int lon1, int lat, ThermalWorkspace* work) {
  constexpr double kAn1 = 0.835e-18;
  constexpr double kAn2 = 0.6;
  constexpr double kAn3 = 0.2;
  constexpr double kBn1 = 228.0;
  constexpr double kBn2 = 228.0;
  constexpr double kBn3 = 325.0;
  constexpr double kXfac5[] = {0.01, 0.01, 0.01, 0.05, 0.1, 0.2, 0.4, 0.55,
                               0.7,  0.75, 0.8,  0.8,  0.8, 0.8, 0.8, 0.8,
                               0.8,  0.8,  0.8,  0.8,  0.8, 0.8, 0.8, 0.8,
                               0.8,  0.8,  0.8,  0.8,  0.8};
  const double zibot = grid.Zpint(1);
  std::vector<double> zpint(static_cast<std::size_t>(grid.Nlevp1()));
  std::vector<double> table_z(29);
  std::vector<double> table_f(std::begin(kXfac5), std::end(kXfac5));
  for (int k = 1; k <= grid.Nlevp1(); ++k) {
    zpint[static_cast<std::size_t>(k - 1)] = grid.Zpint(k);
  }
  for (int k = 1; k <= 29; ++k) {
    table_z[static_cast<std::size_t>(k - 1)] = zibot + (k - 1) * 0.5;
  }
  const std::vector<double> xfac = Interp1d(zpint, table_z, table_f);

  for (int i = lon0; i <= lon1; ++i) {
    const std::span<const double> c_tn =
        state.tn.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_o1 =
        state.o1.ColumnK(lev0, lev1 - 1, i, lat, time_level);
    const std::span<const double> c_cp = work->cp.ColumnK(lev0, lev1, i, lat);
    const std::span<double> c_coolimp =
        work->cool_imp.ColumnK(lev0, lev1 - 1, i, lat);
    const std::span<double> c_coolexp =
        work->cool_exp.ColumnK(lev0, lev1 - 1, i, lat);
    const double* __restrict__ p_tn = c_tn.data();
    const double* __restrict__ p_o1 = c_o1.data();
    const double* __restrict__ p_cp = c_cp.data();
    double* __restrict__ p_coolimp = c_coolimp.data();
    double* __restrict__ p_coolexp = c_coolexp.data();
    const double avo = constants.Avo();
    const double rO1 = constants.RmassInvO1();
    int k = lev0;
    // Only two distinct exp arguments (-228/tn and -325/tn, each used twice); batch once and reuse.
    for (; k + 4 - 1 <= lev1 - 1; k += 4) {
      double a1[4], a2[4], tnl[4], o1l[4];
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        tnl[t] = p_tn[n];
        o1l[t] = p_o1[n];
        a1[t] = -kBn1 / tnl[t];
        a2[t] = -kBn3 / tnl[t];
      }
      double e1[4], e2[4];
      Exp4(a1, e1);
      Exp4(a2, e2);
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        const double tn = tnl[t];
        double fac1 = kAn1 * 0.5 *
                      (xfac[static_cast<std::size_t>(k + t - 1)] +
                       xfac[static_cast<std::size_t>(k + t)]) *
                      avo * rO1;
        fac1 *= o1l[t] * e1[t];
        const double denom = 1.0 + kAn2 * e1[t] + kAn3 * e2[t];
        fac1 /= denom;
        const double fac2 =
            fac1 / denom / (tn * tn) * (kBn1 + (kBn1 - kBn3) * kAn3 * e2[t]);
        const double cp_mid = 0.5 * (p_cp[n] + p_cp[n + 1]);
        p_coolimp[n] += fac2 / cp_mid;
        p_coolexp[n] += (fac1 - tn * fac2) * constants.Expz(k + t);
      }
    }
    for (; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double tn = p_tn[n];
      double fac1 = kAn1 * 0.5 *
                    (xfac[static_cast<std::size_t>(k - 1)] +
                     xfac[static_cast<std::size_t>(k)]) *
                    avo * rO1;
      fac1 *= p_o1[n] * std::exp(-kBn1 / tn);
      const double denom =
          1.0 + kAn2 * std::exp(-kBn2 / tn) + kAn3 * std::exp(-kBn3 / tn);
      fac1 /= denom;
      const double fac2 = fac1 / denom / (tn * tn) *
                          (kBn1 + (kBn1 - kBn3) * kAn3 * std::exp(-kBn3 / tn));
      const double cp_mid = 0.5 * (p_cp[n] + p_cp[n + 1]);
      p_coolimp[n] += fac2 / cp_mid;
      p_coolexp[n] += (fac1 - tn * fac2) * constants.Expz(k);
    }
  }
}

}  // namespace tiegcm
