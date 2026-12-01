#include "comp_n2d.h"

#include <cmath>

#include "chemrates.h"

namespace tiegcm {

void CompN2D(const DerivedConstants& constants, const State& state,
             const int time_level, const ThermalWorkspace& work, const int lev0,
             const int lev1, const int lon0, const int lon1, const int lat,
             MinorSpeciesData* data) {
  const int n = lev1 - lev0;
  const double brn2d = constants.Brn2d();
  const double rmass_n2d = constants.RmassN2d();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_no = constants.RmassInvNo();
  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_xnm =
        state.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o2 =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_no =
        state.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_ne =
        state.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_op =
        state.op.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2p =
        state.n2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_nop =
        state.nop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qtef =
        work.qtef.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk3 =
        work.rk3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra1 =
        work.ra1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra3 =
        work.ra3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b2 =
        work.beta2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b5 =
        work.beta5.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_prod = data->prod.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_loss = data->loss.ColumnK(lev0, lev1, i, lat).data();

    const double xnmbari_0 = state.xnmbari(lev0, i, lat, time_level);
    data->lbc(1, i, lat) = 0.0;
    data->lbc(2, i, lat) = 1.0;
    data->lbc(3, i, lat) =
        -rmass_n2d / xnmbari_0 * p_qtef[0] * brn2d /
        (xnmbari_0 * (p_b2[0] * p_o2[0] * ri_o2 + kBeta4 * p_o1[0] * ri_o1 +
                      kBeta6 * p_no[0] * ri_no) +
         kBeta7 + p_b5[0] * p_ne[0]);
    data->ubc(i, lat) = 0.0;

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double xnmbar = p_xnm[k];
      const double o1 = p_o1[k];
      const double ne_sqrt = std::sqrt(p_ne[k] * p_ne[k + 1]);
      d_prod[k] =
          0.5 * (p_qtef[k] + p_qtef[k + 1]) * brn2d +
          p_rk3[k] * p_n2p[k] * xnmbar * o1 * ri_o1 +
          (p_ra1[k] * p_nop[k] * 0.85 + p_ra3[k] * p_n2p[k] * 0.9) * ne_sqrt;
      d_loss[k] = -(xnmbar * (p_b2[k] * p_o2[k] * ri_o2 + kBeta4 * o1 * ri_o1 +
                              kBeta6 * p_no[k] * ri_no) +
                    kBeta7 + p_b5[k] * ne_sqrt + kRk10 * p_op[k]);
    }
  }
}

}  // namespace tiegcm
