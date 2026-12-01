#include "comp_no.h"

#include "chemrates.h"

namespace tiegcm {

void CompNO(const DerivedConstants& constants, const State& state,
            const int time_level, const ThermalWorkspace& work, const int lev0,
            const int lev1, const int lon0, const int lon1, const int lat,
            MinorSpeciesData* data) {
  const int n = lev1 - lev0;
  const int itc = state.itc;
  const double nob_rmass = -constants.Nob() * constants.RmassNo();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_n4s = constants.RmassInvN4s();
  const double ri_n2d = constants.RmassInvN2d();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_n2 = constants.RmassInvN2();
  for (int i = lon0; i <= lon1; ++i) {
    data->ubc(i, lat) = 0.0;
    data->lbc(1, i, lat) = 0.0;
    data->lbc(2, i, lat) = 1.0;
    data->lbc(3, i, lat) = nob_rmass / state.xnmbari(lev0, i, lat, time_level);

    const double* __restrict__ p_xnm =
        state.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n4s =
        state.n4s.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2d =
        state.n2d.ColumnK(lev0, lev1, i, lat, itc).data();
    const double* __restrict__ p_o2 =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2 =
        state.n2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_o2p =
        state.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_b1 =
        work.beta1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b2 =
        work.beta2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b3 =
        work.beta3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b8 =
        work.beta8.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b9 =
        work.beta9.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b9n =
        work.beta9n.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b17 =
        work.beta17.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_prod = data->prod.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ d_loss = data->loss.ColumnK(lev0, lev1, i, lat).data();

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double xnmbar = p_xnm[k];
      const double n4s = p_n4s[k];
      const double n2d = p_n2d[k];
      const double xnm2 = xnmbar * xnmbar;
      d_prod[k] = xnm2 * p_o2[k] * ri_o2 *
                      (p_b1[k] * n4s * ri_n4s + p_b2[k] * n2d * ri_n2d) +
                  xnm2 * xnmbar * p_b17[k] * p_o1[k] * ri_o1 * p_n2[k] * ri_n2 *
                      n4s * ri_n4s;
      d_loss[k] = -xnmbar * (p_b3[k] * n4s * ri_n4s + kBeta6 * n2d * ri_n2d) -
                  0.5 * (p_b8[k] + p_b8[k + 1] + p_b9[k] + p_b9[k + 1]) -
                  kRk5 * p_o2p[k] - 0.5 * (p_b9n[k] + p_b9n[k + 1]);
    }
  }
}

}  // namespace tiegcm
