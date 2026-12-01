#include "comp_n4s.h"

#include <cmath>

#include "chemrates.h"

namespace tiegcm {

void CompN4S(const DerivedConstants& constants, const State& state,
             const int time_level, const ThermalWorkspace& work, const int lev0,
             const int lev1, const int lon0, const int lon1, const int lat,
             MinorSpeciesData* data) {
  const int n = lev1 - lev0;
  const double brn2d = constants.Brn2d();
  const double not_brn2d = 1.0 - brn2d;
  const double rmass_n4s = constants.RmassN4s();
  const double ri_n2d = constants.RmassInvN2d();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_no = constants.RmassInvNo();
  const double ri_n2 = constants.RmassInvN2();
  const int itc = state.itc;
  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_xnm =
        state.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2d =
        state.n2d.ColumnK(lev0, lev1, i, lat, itc).data();
    const double* __restrict__ p_ne =
        state.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o2 =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_no =
        state.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2 =
        state.n2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_op =
        state.op.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o2p =
        state.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_np =
        state.nplus.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_n2p =
        state.n2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_nop =
        state.nop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qtef =
        work.qtef.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b1 =
        work.beta1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b3 =
        work.beta3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b5 =
        work.beta5.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b8 =
        work.beta8.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b17 =
        work.beta17.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk2 =
        work.rk2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra1 =
        work.ra1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra3 =
        work.ra3.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_prod = data->prod.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_loss = data->loss.ColumnK(lev0, lev1, i, lat).data();

    const double xnmbar_lbc = state.xnmbari(lev0, i, lat, time_level);
    data->lbc(1, i, lat) = 0.0;
    data->lbc(2, i, lat) = 1.0;
    data->lbc(3, i, lat) =
        -rmass_n4s / xnmbar_lbc *
        (p_qtef[0] * not_brn2d / xnmbar_lbc +
         p_n2d[0] * ri_n2d *
             (kBeta4 * xnmbar_lbc * p_o1[0] * ri_o1 + p_b5[0] * p_ne[0] +
              kBeta7) +
         p_b8[0] * p_no[0] * ri_no) /
        (p_b1[0] * p_o2[0] * ri_o2 + p_b3[0] * p_no[0] * ri_no +
         xnmbar_lbc * p_b17[0] * p_o1[0] * ri_o1 * p_n2[0] * ri_n2);
    data->ubc(i, lat) = 0.0;

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double xnmbar = p_xnm[k];
      const double n2d = p_n2d[k];
      const double ne_near = p_ne[k];
      const double ne_next = p_ne[k + 1];
      const double o1 = p_o1[k];
      const double o2 = p_o2[k];
      const double no = p_no[k];
      const double n2 = p_n2[k];
      const double nplus = p_np[k];
      d_prod[k] =
          0.5 * (p_qtef[k] + p_qtef[k + 1]) * not_brn2d +
          xnmbar * (n2d * ri_n2d *
                        (xnmbar * kBeta4 * o1 * ri_o1 +
                         p_b5[k] * 0.5 * (ne_near + ne_next) + kBeta7) +
                    0.5 * (p_b8[k] + p_b8[k + 1]) * no * ri_no) +
          xnmbar * (p_rk2[k] * p_op[k] * n2 * ri_n2 +
                    kRk6 * nplus * o2 * ri_o2 + kRk8 * nplus * o1 * ri_o1) +
          std::sqrt(ne_near * ne_next) *
              (p_ra1[k] * p_nop[k] * 0.15 + p_ra3[k] * p_n2p[k] * 1.1);
      d_loss[k] = -xnmbar * (p_b1[k] * o2 * ri_o2 + p_b3[k] * no * ri_no +
                             xnmbar * p_b17[k] * o1 * ri_o1 * n2 * ri_n2) -
                  kRk4 * p_o2p[k];
    }
  }
}

}  // namespace tiegcm
