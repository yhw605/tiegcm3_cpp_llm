#include "advec.h"

#include <vector>

namespace tiegcm {
namespace {

int Slot(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

}  // namespace

void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lon_max, int lat, double* hadvec) {
  HorizontalAdvection(constants, state, state.tn, time_level, lev0, lev1, lon0,
                      lon1, lon_max, lat, hadvec);
}

void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         const Field<4>& advected, int time_level, int lev0,
                         int lev1, int lon0, int lon1, int lon_max, int lat,
                         double* hadvec) {
  const int nlev = lev1 - lev0 + 1;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  const double dlam2_3 = constants.Dlamda2div3();
  const double dlam1_12 = constants.Dlamda1div12();
  const double dphi2_3 = constants.Dphi2div3();
  const double dphi1_12 = constants.Dphi1div12();
  const double racs = constants.Racs(lat);
  const double reinv = constants.ReInv();

  for (int i = lon_begin; i <= lon_end; ++i) {
    const double* __restrict__ u_e1 =
        state.un.ColumnK(lev0, lev1, i + 1, lat, time_level).data();
    const double* __restrict__ u_w1 =
        state.un.ColumnK(lev0, lev1, i - 1, lat, time_level).data();
    const double* __restrict__ u_e2 =
        state.un.ColumnK(lev0, lev1, i + 2, lat, time_level).data();
    const double* __restrict__ u_w2 =
        state.un.ColumnK(lev0, lev1, i - 2, lat, time_level).data();
    const double* __restrict__ a_e1 =
        advected.ColumnK(lev0, lev1, i + 1, lat, time_level).data();
    const double* __restrict__ a_w1 =
        advected.ColumnK(lev0, lev1, i - 1, lat, time_level).data();
    const double* __restrict__ a_e2 =
        advected.ColumnK(lev0, lev1, i + 2, lat, time_level).data();
    const double* __restrict__ a_w2 =
        advected.ColumnK(lev0, lev1, i - 2, lat, time_level).data();
    const double* __restrict__ v_n1 =
        state.vn.ColumnK(lev0, lev1, i, lat + 1, time_level).data();
    const double* __restrict__ v_s1 =
        state.vn.ColumnK(lev0, lev1, i, lat - 1, time_level).data();
    const double* __restrict__ v_n2 =
        state.vn.ColumnK(lev0, lev1, i, lat + 2, time_level).data();
    const double* __restrict__ v_s2 =
        state.vn.ColumnK(lev0, lev1, i, lat - 2, time_level).data();
    const double* __restrict__ a_n1 =
        advected.ColumnK(lev0, lev1, i, lat + 1, time_level).data();
    const double* __restrict__ a_s1 =
        advected.ColumnK(lev0, lev1, i, lat - 1, time_level).data();
    const double* __restrict__ a_n2 =
        advected.ColumnK(lev0, lev1, i, lat + 2, time_level).data();
    const double* __restrict__ a_s2 =
        advected.ColumnK(lev0, lev1, i, lat - 2, time_level).data();
    double* __restrict__ out =
        hadvec + static_cast<std::size_t>(i - lon0) * nlev;
#pragma GCC ivdep
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double ubar_near = 0.5 * (u_e1[n] + u_w1[n]);
      const double d2x = (a_e1[n] - a_w1[n]) * dlam2_3 * ubar_near;
      const double ubar_far = 0.5 * (u_e2[n] + u_w2[n]);
      const double d4x = (a_e2[n] - a_w2[n]) * dlam1_12 * ubar_far;
      const double vx = (d2x - d4x) * racs;
      const double vbar_near = 0.5 * (v_n1[n] + v_s1[n]);
      const double d2 = (a_n1[n] - a_s1[n]) * dphi2_3 * vbar_near;
      const double vbar_far = 0.5 * (v_n2[n] + v_s2[n]);
      const double d4 = (a_n2[n] - a_s2[n]) * dphi1_12 * vbar_far;
      const double vy = (d2 - d4) * reinv;
      out[n] = vx + vy;
    }
  }
  if (lon0 == 1) {
    for (int i = lon0; i <= lon0 + 1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        hadvec[Slot(k, i, lev0, nlev, lon0)] = 0;
      }
    }
  }
  if (lon1 == lon_max) {
    for (int i = lon1 - 1; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        hadvec[Slot(k, i, lev0, nlev, lon0)] = 0;
      }
    }
  }
}

void VerticalAdvection(const DerivedConstants& constants, const State& state,
                       int advected_level, int omega_level, int lev0, int lev1,
                       int lon0, int lon1, int lon_max, int lat,
                       const double* lower_boundary, double* vertical) {
  const int nlev = lev1 - lev0 + 1;
  const double dsig = 0.5 / constants.Dz();
  static thread_local std::vector<double> column;
  column.resize(static_cast<std::size_t>(nlev));
  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_tn =
        state.tn.ColumnK(lev0, lev1, i, lat, advected_level).data();
    const double* __restrict__ p_om =
        state.omega.ColumnK(lev0, lev1, i, lat, omega_level).data();
    double* __restrict__ col = column.data();
    col[0] = (p_tn[0] - lower_boundary[i - lon0]) * p_om[0] * 2.0;
    col[static_cast<std::size_t>(lev1 - lev0)] = 0.0;
#pragma GCC ivdep
    for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      col[n] = (p_tn[n] - p_tn[n - 1]) * p_om[n];
    }
    double* __restrict__ out =
        vertical + static_cast<std::size_t>(i - lon0) * nlev;
#pragma GCC ivdep
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      out[n] = (col[n] + col[n + 1]) * dsig;
    }
  }
  if (lon0 == 1) {
    for (int i = lon0; i <= lon0 + 1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        vertical[Slot(k, i, lev0, nlev, lon0)] = 0;
      }
    }
  }
  if (lon1 == lon_max) {
    for (int i = lon1 - 1; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        vertical[Slot(k, i, lev0, nlev, lon0)] = 0;
      }
    }
  }
}

}  // namespace tiegcm
