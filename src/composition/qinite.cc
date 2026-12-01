#include "qinite.h"

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "inverse.h"
#include "vmath.h"

namespace tiegcm {
namespace {

// O2+O lower-boundary flux parameter from lbc.F:543; the He parameter (pshelb
// in lbc.F:36) lives in qinite.h because the end-of-step clamp in comp reads it.
constexpr double kAlfa = 0.22 + 0.014;

// Spectral band weights al(l) from qinite.F:53 (3 bands, TIMEGCM set; the
// original 1.1.1 values 5.E4/5.E3/5.E3 were commented out because they relied
// on a minimum Ne floor in elden, which became unnecessary after switching to
// this set — see the comment at elden.F:194-196).
constexpr double kAl[3] = {1.5e7, 1.5e6, 1.5e6};

// qinite.F:60-66. Fortran stores columns by band (sa(:,1) is band 1); here
// indexed as [species][band] in order o2, o, n2. Only band 1 differs in si.
constexpr double kSa[3][3] = {{1.6e-18, 22.0e-18, 16.0e-18},
                              {0.0, 10.24e-18, 8.40e-18},
                              {0.0, 23.11e-18, 11.61e-18}};
constexpr double kSi[3][3] = {{1.0e-18, 22.0e-18, 16.0e-18},
                              {0.0, 10.24e-18, 8.40e-18},
                              {0.0, 23.11e-18, 11.61e-18}};

}  // namespace

SpeciesBoundary SpeciesBoundaryMatrix(const double dz) {
  Eigen::Matrix3d e = Eigen::Matrix3d::Zero();
  e(1, 1) = 1.0;
  Eigen::Matrix3d f = Eigen::Matrix3d::Zero();
  f << 1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0;
  Eigen::Vector3d g;
  g << -kAlfa, 0.0, -kPshelb;

  // b = (e/dz - f/2)^-1 (e/dz + f/2), fb = (e/dz - f/2)^-1 g (lbc.F:571-590).
  // Matrix inversion uses Inverse3 from numerics (matinv3 in matutil.F90).
  const Eigen::Matrix3d wm1 = e / dz - 0.5 * f;
  const Eigen::Matrix3d wm2 = e / dz + 0.5 * f;
  const Eigen::Matrix3d wm3 = Inverse3(wm1);
  const Eigen::Matrix3d b = wm3 * wm2;
  const Eigen::Vector3d fb = wm3 * g;

  SpeciesBoundary out;
  for (int l = 0; l < 3; ++l) {
    for (int m = 0; m < 3; ++m) {
      out.b[l][m] = b(l, m);
    }
    out.fb[l] = fb(l);
  }
  return out;
}

void Qinite(const DerivedConstants& constants, const State& state,
            const int time_level, const int lev0, const int lev1,
            const int lon0, const int lon1, const int lat,
            ThermalWorkspace* work) {
  if (work == nullptr || lev1 < lev0 + 1 || lon1 < lon0) {
    return;  // At least two interface levels required, matching Fortran's (lev0:lev1).
  }
  static thread_local double cached_dz = -1.0;
  static thread_local SpeciesBoundary cached_boundary;
  if (cached_dz != constants.Dz()) {
    cached_dz = constants.Dz();
    cached_boundary = SpeciesBoundaryMatrix(cached_dz);
  }
  const SpeciesBoundary& boundary = cached_boundary;
  const int nlev = lev1 - lev0 + 1;
  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_n2 = constants.RmassInvN2();
  const double ri_no = constants.RmassInvNo();

  static thread_local std::vector<double> o2i_col, o1i_col, n2i_col;
  o2i_col.resize(static_cast<std::size_t>(nlev));
  o1i_col.resize(static_cast<std::size_t>(nlev));
  n2i_col.resize(static_cast<std::size_t>(nlev));
  double* __restrict__ po2i = o2i_col.data();
  double* __restrict__ po1i = o1i_col.data();
  double* __restrict__ pn2i = n2i_col.data();

  constexpr double kC_o2[3] = {kAl[0] * kSi[0][0], kAl[1] * kSi[0][1],
                               kAl[2] * kSi[0][2]};
  constexpr double kC_o1[3] = {kAl[0] * kSi[1][0], kAl[1] * kSi[1][1],
                               kAl[2] * kSi[1][2]};
  constexpr double kC_n2[3] = {kAl[0] * kSi[2][0], kAl[1] * kSi[2][1],
                               kAl[2] * kSi[2][2]};

  // Fused per-column pass: zero allocations per column, unit-stride ColumnK access, and 4-wide inline ExpNeg4.
  for (int i = lon0; i <= lon1; ++i) {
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
    const double* __restrict__ p_xni =
        state.xnmbari.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_vo2 =
        work->vo2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_vo1 =
        work->vo1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_vn2 =
        work->vn2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b9n =
        work->beta9n.ColumnK(lev0, lev1, i, lat).data();

    double* __restrict__ d_qo2p = work->qo2p.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_qop = work->qop.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_qn2p = work->qn2p.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_qnp = work->qnp.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_qtef = work->qtef.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_qnop = work->qnop.ColumnK(lev0, lev1, i, lat).data();

    const double o2_1 = p_o2[0];
    const double o1_1 = p_o1[0];
    const double he_1 = p_he[0];
    const double hei =
        0.5 * (boundary.b[2][0] * o2_1 + boundary.b[2][1] * o1_1 +
               (boundary.b[2][2] + 1.0) * he_1 + boundary.fb[2]);
    po2i[0] = 0.5 * ((boundary.b[0][0] + 1.0) * o2_1 + boundary.b[0][1] * o1_1 +
                     boundary.b[0][2] * he_1 + boundary.fb[0]);
    po1i[0] = 0.5 * (boundary.b[1][0] * o2_1 + (boundary.b[1][1] + 1.0) * o1_1 +
                     boundary.b[1][2] * he_1 + boundary.fb[1]);
    pn2i[0] = 1.0 - po2i[0] - po1i[0] - hei;
#pragma GCC ivdep
    for (int k = 0; k < nlev - 1; ++k) {
      po2i[k + 1] = 0.5 * (p_o2[k] + p_o2[k + 1]);
      po1i[k + 1] = 0.5 * (p_o1[k] + p_o1[k + 1]);
      pn2i[k + 1] = 0.5 * (p_n2[k] + p_n2[k + 1]);
    }

    int k = 0;
    for (; k + 4 <= nlev; k += 4) {
      double opt0[4], opt1[4], opt2[4], t0[4], t1[4], t2[4];
#pragma GCC ivdep
      for (int m = 0; m < 4; ++m) {
        const double v2 = p_vo2[k + m];
        const double v1 = p_vo1[k + m];
        const double vn = p_vn2[k + m];
        opt0[m] = kSa[0][0] * v2 + kSa[1][0] * v1 + kSa[2][0] * vn;
        opt1[m] = kSa[0][1] * v2 + kSa[1][1] * v1 + kSa[2][1] * vn;
        opt2[m] = kSa[0][2] * v2 + kSa[1][2] * v1 + kSa[2][2] * vn;
      }
      ExpNeg4(opt0, t0);
      ExpNeg4(opt1, t1);
      ExpNeg4(opt2, t2);
#pragma GCC ivdep
      for (int m = 0; m < 4; ++m) {
        const int kk = k + m;
        const double qbo2 =
            (kC_o2[0] * t0[m] + kC_o2[1] * t1[m] + kC_o2[2] * t2[m]) *
            po2i[kk] * ri_o2;
        const double qbo1 =
            (kC_o1[0] * t0[m] + kC_o1[1] * t1[m] + kC_o1[2] * t2[m]) *
            po1i[kk] * ri_o1;
        const double qbn2 =
            (kC_n2[0] * t0[m] + kC_n2[1] * t1[m] + kC_n2[2] * t2[m]) *
            pn2i[kk] * ri_n2;
        const double xni = p_xni[kk];
        d_qo2p[kk] += 0.67 * qbo2 * xni;
        d_qop[kk] += (0.33 * qbo2 + qbo1) * xni;
        d_qn2p[kk] += 0.86 * qbn2 * xni;
        d_qnp[kk] += 0.14 * qbn2 * xni;
        d_qtef[kk] += 1.57 * (0.86 * qbn2 * xni);
      }
    }
    for (; k < nlev; ++k) {
      const double v2 = p_vo2[k];
      const double v1 = p_vo1[k];
      const double vn = p_vn2[k];
      const double t0 =
          std::exp(-(kSa[0][0] * v2 + kSa[1][0] * v1 + kSa[2][0] * vn));
      const double t1 =
          std::exp(-(kSa[0][1] * v2 + kSa[1][1] * v1 + kSa[2][1] * vn));
      const double t2 =
          std::exp(-(kSa[0][2] * v2 + kSa[1][2] * v1 + kSa[2][2] * vn));
      const double qbo2 =
          (kC_o2[0] * t0 + kC_o2[1] * t1 + kC_o2[2] * t2) * po2i[k] * ri_o2;
      const double qbo1 =
          (kC_o1[0] * t0 + kC_o1[1] * t1 + kC_o1[2] * t2) * po1i[k] * ri_o1;
      const double qbn2 =
          (kC_n2[0] * t0 + kC_n2[1] * t1 + kC_n2[2] * t2) * pn2i[k] * ri_n2;
      const double xni = p_xni[k];
      d_qo2p[k] += 0.67 * qbo2 * xni;
      d_qop[k] += (0.33 * qbo2 + qbo1) * xni;
      d_qn2p[k] += 0.86 * qbn2 * xni;
      d_qnp[k] += 0.14 * qbn2 * xni;
      d_qtef[k] += 1.57 * (0.86 * qbn2 * xni);
    }

    d_qnop[0] += p_b9n[0] * p_no[0] * p_xni[0] * ri_no;
#pragma GCC ivdep
    for (int kk = 1; kk < nlev; ++kk) {
      d_qnop[kk] +=
          p_b9n[kk] * 0.5 * (p_no[kk] + p_no[kk - 1]) * p_xni[kk] * ri_no;
    }
  }
}

}  // namespace tiegcm
