#include "elden.h"

#include <cmath>

#include "chemrates.h"
#include "quartic.h"

namespace tiegcm {
namespace {

// Minimum electron density from elden.F:54. After qinite switched to al's values
// this could have been dropped, but Fortran keeps it (comment at elden.F:194-196),
// so mirror it verbatim.
constexpr double kNeLimit = 100.0;

// Lower bound on O+ number density from elden.F:86-88 (Wu 2024-01) to prevent N+
// blow-up near Z~10 in the winter polar region.
constexpr double kMinO1Cm3 = 1.0e6;

// Root floor from elden.F:201: ensures negative Ne is never returned even if the solver fails.
constexpr double kMinRoot = 1.0;

}  // namespace

ElectronDensityResult EldenColumn(const DerivedConstants& constants,
                                  const ElectronDensityInput& in) {
  ElectronDensityResult out;
  out.nlev = in.nlev;
  out.nlon = in.nlon;
  const std::size_t count = static_cast<std::size_t>(in.nlev) * in.nlon;
  out.nplus.assign(count, 0.0);
  out.n2p.assign(count, 0.0);
  out.nop.assign(count, 0.0);
  out.o2p.assign(count, 0.0);
  out.electrons.assign(count, 0.0);
  out.root.assign(count, 0.0);

  // Local quantities from elden.F:48-52. Fortran fills only k=lev0:lev1-1 and leaves
  // the top level unset -- hence all loops below stop at nlev-1, and the top level
  // of electrons is extrapolated from two roots.
  static thread_local std::vector<double> a, b, c, d, e, fg, h, a0, a1, a2, a3,
      a4;
  for (auto* v : {&a, &b, &c, &d, &e, &fg, &h, &a0, &a1, &a2, &a3, &a4}) {
    v->resize(count);
  }

  for (int i = 0; i < in.nlon; ++i) {
    for (int k = 0; k < in.nlev - 1; ++k) {
      const std::size_t here = in.Idx(k, i);
      const std::size_t next = in.Idx(k + 1, i);
      const double xnmbar = in.xnmbar[here];
      const double o2 = in.o2[here];
      const double o1 = in.o1[here];
      const double n2 = in.n2[here];

      const double o2_cm3 = o2 * constants.RmassInvO2() * xnmbar;
      const double o1_cm3 =
          std::max(o1 * constants.RmassInvO1() * xnmbar, kMinO1Cm3);

      // N+ (elden.F:89-91)
      out.nplus[here] = (0.5 * (in.qnp[here] + in.qnp[next]) +
                         kRk10 * in.op[here] * in.n2d[here] * xnmbar *
                             constants.RmassInvN2d()) /
                        ((kRk6 + kRk7) * o2_cm3 + kRk8 * o1_cm3);

      // Quartic coefficients a..h (elden.F:95-132). Note rk1/rk2/rk3/beta9/ra1..ra3
      // are chemical rates at (k,i), while q* are photoionization rates accumulated from
      // qrj+qinite; the midpoint average (.5*(q(k)+q(k+1))) matches Fortran verbatim.
      a[here] = 0.5 * (in.qnop[here] + in.qnop[next]) +
                xnmbar * (in.rk2[here] * in.op_upd[here] * n2 *
                              constants.RmassInvN2() +
                          kRk7 * out.nplus[here] * o2 * constants.RmassInvO2() +
                          0.5 * (in.beta9[here] + in.beta9[next]) *
                              in.no[here] * constants.RmassInvNo());
      b[here] = 0.5 * (in.qo2p[here] + in.qo2p[next]) +
                xnmbar *
                    (in.rk1[here] * in.op_upd[here] + kRk6 * out.nplus[here]) *
                    o2 * constants.RmassInvO2() +
                kRk26 * in.xiop2d[here] * o2 * constants.RmassInvO2();
      c[here] = xnmbar * (kRk4 * in.n4s[here] * constants.RmassInvN4s() +
                          kRk5 * in.no[here] * constants.RmassInvNo());
      d[here] = 0.5 * (in.qn2p[here] + in.qn2p[next]) +
                (kRk16 * in.xiop2p[here] + kRk23 * in.xiop2d[here]) * n2 *
                    constants.RmassInvN2();
      e[here] = xnmbar * (in.rk3[here] * o1 * constants.RmassInvO1() +
                          kRk9 * o2 * constants.RmassInvO2());
      fg[here] = in.op_upd[here] + out.nplus[here];
      h[here] = xnmbar * kRk9 * o2 * constants.RmassInvO2();

      // a0..a4 (elden.F:139-161)
      a0[here] = -e[here] * c[here] * (a[here] + b[here] + d[here]);
      a1[here] =
          -(in.ra1[here] * (e[here] * (c[here] * fg[here] + b[here]) +
                            d[here] * (c[here] + h[here])) +
            in.ra2[here] * (e[here] * (a[here] + d[here]) - h[here] * d[here]) +
            in.ra3[here] * c[here] * (a[here] + b[here])) /
          4.0;
      a2[here] =
          (in.ra1[here] *
               (e[here] * c[here] -
                (in.ra2[here] * e[here] + in.ra3[here] * c[here]) * fg[here] -
                in.ra2[here] * d[here] - in.ra3[here] * b[here]) -
           in.ra2[here] * in.ra3[here] * a[here]) /
          6.0;
      a3[here] =
          (in.ra1[here] * (in.ra2[here] * e[here] + in.ra3[here] * c[here] -
                           in.ra2[here] * in.ra3[here] * fg[here])) /
          4.0;
      a4[here] = in.ra1[here] * in.ra2[here] * in.ra3[here];
    }
  }

  for (int i = 0; i < in.nlon; ++i) {
    for (int k = 0; k < in.nlev - 1; ++k) {
      const std::size_t here = in.Idx(k, i);
      out.root[here] =
          QuarticPositiveRoot(a0[here], a1[here], a2[here], a3[here], a4[here]);
      if (out.root[here] < kMinRoot) {
        out.root[here] = kMinRoot;
      }
      // N2+, O2+, NO+ (elden.F:203-212). Denominators e+ra3*Ne and c+ra2*Ne are
      // their respective loss frequencies, factored into locals to avoid recomputing.
      const double ne = out.root[here];
      const double n2p_denom = e[here] + in.ra3[here] * ne;
      const double o2p_denom = c[here] + in.ra2[here] * ne;
      out.n2p[here] = d[here] / n2p_denom;
      out.o2p[here] = (b[here] + h[here] * d[here] / n2p_denom) / o2p_denom;
      out.nop[here] =
          (a[here] + d[here] * (e[here] - h[here]) / n2p_denom +
           c[here] * (b[here] + h[here] * d[here] / n2p_denom) / o2p_denom) /
          (in.ra1[here] * ne);
    }
  }

  // Electron density: geometric mean of adjacent-level roots in the interior, and
  // ratio extrapolation at bottom/top boundaries (elden.F:226-240), matching how
  // lamdas maps lamda1 from half-levels to full-levels.
  for (int i = 0; i < in.nlon; ++i) {
    for (int k = 0; k < in.nlev - 2; ++k) {
      const std::size_t at = in.Idx(k + 1, i);
      out.electrons[at] = std::max(
          std::sqrt(out.root[in.Idx(k, i)] * out.root[in.Idx(k + 1, i)]),
          kNeLimit);
    }
    const std::size_t bottom = in.Idx(0, i);
    const std::size_t top = in.Idx(in.nlev - 1, i);
    out.electrons[bottom] =
        std::max(std::sqrt(out.root[bottom] * out.root[bottom] *
                           out.root[bottom] / out.root[in.Idx(1, i)]),
                 kNeLimit);
    out.electrons[top] = std::max(std::sqrt(out.root[in.Idx(in.nlev - 2, i)] *
                                            out.root[in.Idx(in.nlev - 2, i)] *
                                            out.root[in.Idx(in.nlev - 2, i)] /
                                            out.root[in.Idx(in.nlev - 3, i)]),
                                  kNeLimit);
  }
  return out;
}

void SolveElectronDensity(const DerivedConstants& constants, const Grid& grid,
                          const ThermalWorkspace& work, int lon0, int lon1,
                          int lat0, int lat1, State* state) {
  const int nlev = grid.Nlevp1();
  const int itp = state->itp;
  const int itc = state->itc;
  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_n2 = constants.RmassInvN2();
  const double ri_n2d = constants.RmassInvN2d();
  const double ri_no = constants.RmassInvNo();
  const double ri_n4s = constants.RmassInvN4s();

  static thread_local std::vector<double> root_col;
  root_col.resize(static_cast<std::size_t>(nlev));
  double* __restrict__ p_root = root_col.data();

  // Compute directly from contiguous columns in State/ThermalWorkspace: zero copies, zero per-step allocations.
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_xnm =
          state->xnmbar.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_o2 =
          state->o2.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_o1 =
          state->o1.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_n2 = state->n2.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_n2d =
          state->n2d.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_no =
          state->no.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_n4s =
          state->n4s.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_op =
          state->op.ColumnK(1, nlev, i, j, itp).data();
      const double* __restrict__ p_op_upd =
          state->op.ColumnK(1, nlev, i, j, itc).data();
      const double* __restrict__ p_xi2p =
          state->xiop2p.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_xi2d =
          state->xiop2d.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_rk1 = work.rk1.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_rk2 = work.rk2.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_rk3 = work.rk3.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_b9 =
          work.beta9.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_ra1 = work.ra1.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_ra2 = work.ra2.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_ra3 = work.ra3.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_qnp = work.qnp.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_qnop =
          work.qnop.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_qo2p =
          work.qo2p.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_qn2p =
          work.qn2p.ColumnK(1, nlev, i, j).data();

      double* __restrict__ dst_np = state->nplus.ColumnK(1, nlev, i, j).data();
      double* __restrict__ dst_n2p = state->n2p.ColumnK(1, nlev, i, j).data();
      double* __restrict__ dst_nop = state->nop.ColumnK(1, nlev, i, j).data();
      double* __restrict__ dst_o2p =
          state->o2p.ColumnK(1, nlev, i, j, itc).data();
      double* __restrict__ dst_ne =
          state->ne.ColumnK(1, nlev, i, j, itc).data();

      int k = 0;
      for (; k + 4 <= nlev - 1; k += 4) {
        double a_v[4], b_v[4], c_v[4], d_v[4], e_v[4], h_v[4];
        double ra1_v[4], ra2_v[4], ra3_v[4];
        double a0_v[4], a1_v[4], a2_v[4], a3_v[4], a4_v[4], ne_v[4];
#pragma GCC ivdep
        for (int m = 0; m < 4; ++m) {
          const int kk = k + m;
          const double xnmbar = p_xnm[kk];
          const double o2 = p_o2[kk];
          const double o1 = p_o1[kk];
          const double n2 = p_n2[kk];
          const double o2_cm3 = o2 * ri_o2 * xnmbar;
          const double o1_cm3 = std::max(o1 * ri_o1 * xnmbar, kMinO1Cm3);
          const double nplus =
              (0.5 * (p_qnp[kk] + p_qnp[kk + 1]) +
               kRk10 * p_op[kk] * p_n2d[kk] * xnmbar * ri_n2d) /
              ((kRk6 + kRk7) * o2_cm3 + kRk8 * o1_cm3);
          dst_np[kk] = nplus;

          const double a =
              0.5 * (p_qnop[kk] + p_qnop[kk + 1]) +
              xnmbar * (p_rk2[kk] * p_op_upd[kk] * n2 * ri_n2 +
                        kRk7 * nplus * o2 * ri_o2 +
                        0.5 * (p_b9[kk] + p_b9[kk + 1]) * p_no[kk] * ri_no);
          const double b =
              0.5 * (p_qo2p[kk] + p_qo2p[kk + 1]) +
              xnmbar * (p_rk1[kk] * p_op_upd[kk] + kRk6 * nplus) * o2 * ri_o2 +
              kRk26 * p_xi2d[kk] * o2 * ri_o2;
          const double c =
              xnmbar * (kRk4 * p_n4s[kk] * ri_n4s + kRk5 * p_no[kk] * ri_no);
          const double d =
              0.5 * (p_qn2p[kk] + p_qn2p[kk + 1]) +
              (kRk16 * p_xi2p[kk] + kRk23 * p_xi2d[kk]) * n2 * ri_n2;
          const double e =
              xnmbar * (p_rk3[kk] * o1 * ri_o1 + kRk9 * o2 * ri_o2);
          const double fg = p_op_upd[kk] + nplus;
          const double h = xnmbar * kRk9 * o2 * ri_o2;

          const double ra1 = p_ra1[kk];
          const double ra2 = p_ra2[kk];
          const double ra3 = p_ra3[kk];
          a_v[m] = a;
          b_v[m] = b;
          c_v[m] = c;
          d_v[m] = d;
          e_v[m] = e;
          h_v[m] = h;
          ra1_v[m] = ra1;
          ra2_v[m] = ra2;
          ra3_v[m] = ra3;
          a0_v[m] = -e * c * (a + b + d);
          a1_v[m] = -(ra1 * (e * (c * fg + b) + d * (c + h)) +
                      ra2 * (e * (a + d) - h * d) + ra3 * c * (a + b)) /
                    4.0;
          a2_v[m] =
              (ra1 * (e * c - (ra2 * e + ra3 * c) * fg - ra2 * d - ra3 * b) -
               ra2 * ra3 * a) /
              6.0;
          a3_v[m] = (ra1 * (ra2 * e + ra3 * c - ra2 * ra3 * fg)) / 4.0;
          a4_v[m] = ra1 * ra2 * ra3;
        }
        QuarticPositiveRoot4(a0_v, a1_v, a2_v, a3_v, a4_v, ne_v);
#pragma GCC ivdep
        for (int m = 0; m < 4; ++m) {
          const int kk = k + m;
          double ne = ne_v[m];
          if (ne < kMinRoot) {
            ne = kMinRoot;
          }
          p_root[kk] = ne;
          const double n2p_denom = e_v[m] + ra3_v[m] * ne;
          const double o2p_denom = c_v[m] + ra2_v[m] * ne;
          const double n2p_v = d_v[m] / n2p_denom;
          const double o2p_v = (b_v[m] + h_v[m] * n2p_v) / o2p_denom;
          dst_n2p[kk] = n2p_v;
          dst_o2p[kk] = o2p_v;
          dst_nop[kk] = (a_v[m] + n2p_v * (e_v[m] - h_v[m]) + c_v[m] * o2p_v) /
                        (ra1_v[m] * ne);
        }
      }
      for (; k < nlev - 1; ++k) {
        const double xnmbar = p_xnm[k];
        const double o2 = p_o2[k];
        const double o1 = p_o1[k];
        const double n2 = p_n2[k];
        const double o2_cm3 = o2 * ri_o2 * xnmbar;
        const double o1_cm3 = std::max(o1 * ri_o1 * xnmbar, kMinO1Cm3);
        const double nplus = (0.5 * (p_qnp[k] + p_qnp[k + 1]) +
                              kRk10 * p_op[k] * p_n2d[k] * xnmbar * ri_n2d) /
                             ((kRk6 + kRk7) * o2_cm3 + kRk8 * o1_cm3);
        dst_np[k] = nplus;

        const double a =
            0.5 * (p_qnop[k] + p_qnop[k + 1]) +
            xnmbar * (p_rk2[k] * p_op_upd[k] * n2 * ri_n2 +
                      kRk7 * nplus * o2 * ri_o2 +
                      0.5 * (p_b9[k] + p_b9[k + 1]) * p_no[k] * ri_no);
        const double b =
            0.5 * (p_qo2p[k] + p_qo2p[k + 1]) +
            xnmbar * (p_rk1[k] * p_op_upd[k] + kRk6 * nplus) * o2 * ri_o2 +
            kRk26 * p_xi2d[k] * o2 * ri_o2;
        const double c =
            xnmbar * (kRk4 * p_n4s[k] * ri_n4s + kRk5 * p_no[k] * ri_no);
        const double d = 0.5 * (p_qn2p[k] + p_qn2p[k + 1]) +
                         (kRk16 * p_xi2p[k] + kRk23 * p_xi2d[k]) * n2 * ri_n2;
        const double e = xnmbar * (p_rk3[k] * o1 * ri_o1 + kRk9 * o2 * ri_o2);
        const double fg = p_op_upd[k] + nplus;
        const double h = xnmbar * kRk9 * o2 * ri_o2;

        const double ra1 = p_ra1[k];
        const double ra2 = p_ra2[k];
        const double ra3 = p_ra3[k];
        const double a0 = -e * c * (a + b + d);
        const double a1 = -(ra1 * (e * (c * fg + b) + d * (c + h)) +
                            ra2 * (e * (a + d) - h * d) + ra3 * c * (a + b)) /
                          4.0;
        const double a2 =
            (ra1 * (e * c - (ra2 * e + ra3 * c) * fg - ra2 * d - ra3 * b) -
             ra2 * ra3 * a) /
            6.0;
        const double a3 = (ra1 * (ra2 * e + ra3 * c - ra2 * ra3 * fg)) / 4.0;
        const double a4 = ra1 * ra2 * ra3;

        double ne = QuarticPositiveRoot(a0, a1, a2, a3, a4);
        if (ne < kMinRoot) {
          ne = kMinRoot;
        }
        p_root[k] = ne;
        const double n2p_denom = e + ra3 * ne;
        const double o2p_denom = c + ra2 * ne;
        dst_n2p[k] = d / n2p_denom;
        dst_o2p[k] = (b + h * d / n2p_denom) / o2p_denom;
        dst_nop[k] = (a + d * (e - h) / n2p_denom +
                      c * (b + h * d / n2p_denom) / o2p_denom) /
                     (ra1 * ne);
      }

#pragma GCC ivdep
      for (int k = 0; k < nlev - 2; ++k) {
        dst_ne[k + 1] =
            std::max(std::sqrt(p_root[k] * p_root[k + 1]), kNeLimit);
      }
      dst_ne[0] = std::max(
          std::sqrt(p_root[0] * p_root[0] * p_root[0] / p_root[1]), kNeLimit);
      dst_ne[nlev - 1] =
          std::max(std::sqrt(p_root[nlev - 2] * p_root[nlev - 2] *
                             p_root[nlev - 2] / p_root[nlev - 3]),
                   kNeLimit);
    }
  }
}

}  // namespace tiegcm
