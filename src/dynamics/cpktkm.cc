#include "cpktkm.h"

#include <cmath>
#include <cstddef>
#include <span>

#include "vmath.h"

namespace tiegcm {

void SpecificHeat(const DerivedConstants& constants, const State& state,
                  int time_level, int lev0, int lev1, int lon0, int lon1,
                  int lat, ThermalWorkspace* work) {
  for (int i = lon0; i <= lon1; ++i) {
    const std::span<const double> mbar_c =
        state.mbar.ColumnK(lev0, lev1, i, lat, time_level);
    const std::span<const double> o2_c =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level);
    const std::span<const double> o1_c =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level);
    const std::span<const double> he_c =
        state.he.ColumnK(lev0, lev1, i, lat, time_level);
    const std::span<const double> n2_c = state.n2.ColumnK(lev0, lev1, i, lat);
    const std::span<double> cp_c = work->cp.ColumnK(lev0, lev1, i, lat);
    const std::span<double> km_c = work->km.ColumnK(lev0, lev1, i, lat);
    const std::span<double> kt_c = work->kt.ColumnK(lev0, lev1, i, lat);
    const double* __restrict__ mbar_p = mbar_c.data();
    const double* __restrict__ o2_p = o2_c.data();
    const double* __restrict__ o1_p = o1_c.data();
    const double* __restrict__ he_p = he_c.data();
    const double* __restrict__ n2_p = n2_c.data();
    double* __restrict__ cp_p = cp_c.data();
    double* __restrict__ km_p = km_c.data();
    double* __restrict__ kt_p = kt_c.data();
    const double rO2 = constants.RmassInvO2();
    const double rO1 = constants.RmassInvO1();
    const double rHe = constants.RmassInvHe();
    const double rN2 = constants.RmassInvN2();
    const double gask = constants.Gask();
#pragma GCC ivdep
    for (int k = lev0; k <= lev1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double mass = mbar_p[n];
      const double po2 = mass * o2_p[n] * rO2;
      const double po1 = mass * o1_p[n] * rO1;
      const double phe = mass * he_p[n] * rHe;
      const double pn2 = mass * n2_p[n] * rN2;
      cp_p[n] = gask * 0.5 *
                (po2 * 7.0 / 32.0 + po1 * 5.0 / 16.0 + phe * 5.0 / 4.0 +
                 pn2 * 7.0 / 28.0);
      km_p[n] = po2 * 4.03 + po1 * 3.9 + phe * 3.84 + pn2 * 3.42;
      kt_p[n] = po2 * 56.0 + po1 * 75.9 + phe * 299.0 + pn2 * 56.0;
    }
  }
  for (int i = lon0; i <= lon1; ++i) {
    const std::span<const double> tn_c =
        state.tn.ColumnK(lev0, lev1, i, lat, time_level);
    const std::span<double> km_c = work->km.ColumnK(lev0, lev1, i, lat);
    const std::span<double> kt_c = work->kt.ColumnK(lev0, lev1, i, lat);
    const double* __restrict__ tn_p = tn_c.data();
    double* __restrict__ km_p = km_c.data();
    double* __restrict__ kt_p = kt_c.data();
    // Batch pow(t, 0.69) via libmvec (PowC4 = exp(0.69*ln x), differs by a few ULP,
    // within tolerance); the ti expression is kept verbatim and the tail runs scalar.
    int k = lev0;
    for (; k + 4 - 1 <= lev1 - 1; k += 4) {
      double x[4];
      for (int t = 0; t < 4; ++t) {
        const int kk = k + t;
        x[t] = tn_p[static_cast<std::size_t>(kk - lev0)] +
               0.5 * (constants.T0(kk) + constants.T0(kk + 1));
      }
      double y[4];
      PowC4(x, 0.69, y);
      for (int t = 0; t < 4; ++t) {
        const std::size_t n = static_cast<std::size_t>(k + t - lev0);
        km_p[n] = km_p[n] * y[t] * 1.0e-6;
        kt_p[n] = kt_p[n] * y[t];
      }
    }
    for (; k <= lev1 - 1; ++k) {
      const double temperature = tn_p[static_cast<std::size_t>(k - lev0)] +
                                 0.5 * (constants.T0(k) + constants.T0(k + 1));
      const double factor = std::pow(temperature, 0.69);
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      km_p[n] = km_p[n] * factor * 1.0e-6;
      kt_p[n] = kt_p[n] * factor;
    }
  }
  for (int i = lon0; i <= lon1; ++i) {
    const double temperature = state.tn(lev1 - 1, i, lat, time_level) +
                               1.5 * constants.T0(lev1) -
                               0.5 * constants.T0(lev1 - 1);
    const double factor = std::pow(temperature, 0.69);
    work->km(lev1, i, lat) = 1.0e-6 * work->km(lev1, i, lat) * factor;
    work->kt(lev1, i, lat) = work->kt(lev1, i, lat) * factor;
  }
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev1; k >= lev0 + 1; --k) {
      work->cp(k, i, lat) =
          0.5 * (work->cp(k, i, lat) + work->cp(k - 1, i, lat));
      work->km(k, i, lat) =
          0.5 * (work->km(k, i, lat) + work->km(k - 1, i, lat));
      work->kt(k, i, lat) =
          0.5 * (work->kt(k, i, lat) + work->kt(k - 1, i, lat));
    }
  }
  for (int i = lon0; i <= lon1; ++i) {
    work->cp(1, i, lat) = 2.0 * work->cp(1, i, lat) - work->cp(2, i, lat);
    work->km(1, i, lat) = 2.0 * work->km(1, i, lat) - work->km(2, i, lat);
    work->kt(1, i, lat) = 2.0 * work->kt(1, i, lat) - work->kt(2, i, lat);
  }
}

}  // namespace tiegcm
