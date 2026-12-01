#include "addiag.h"

#include <cmath>
#include <vector>

namespace tiegcm {

void AddDiagnostics(const DerivedConstants& constants, const Grid& grid,
                    int time_level, int lon0, int lon1, int lat0, int lat1,
                    State* state, ThermalWorkspace* work) {
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int nlev = lev1 - lev0 + 1;
  static thread_local std::vector<double> tni, expzi;
  tni.resize(static_cast<std::size_t>(nlev));
  expzi.resize(static_cast<std::size_t>(nlev));

  const double rinv_o2 = constants.RmassInvO2();
  const double rinv_o1 = constants.RmassInvO1();
  const double rinv_he = constants.RmassInvHe();
  const double rinv_n2 = constants.RmassInvN2();
  const double p0 = constants.P0();
  const double boltz = constants.Boltz();
  const double gask = constants.Gask();
  const double grav = constants.Grav();
  const double dz_dzg = constants.Dz() / constants.Dzgrav();
  const double dz_grav = constants.Dz() * grav;

  for (int j = lat0; j <= lat1; ++j) {
    const double cs_j = constants.Cs(j);
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_o2 =
          state->o2.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p_o1 =
          state->o1.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p_he =
          state->he.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p_vn =
          state->vn.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p_tn =
          state->tn.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_n2 = state->n2.ColumnK(lev0, lev1, i, j).data();
      double* __restrict__ p_vc =
          state->vc.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_mb =
          state->mbar.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_xm =
          state->xnmbar.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_bm =
          state->barm.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_xmi =
          state->xnmbari.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_st =
          state->scht.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_sti =
          state->schti.ColumnK(lev0, lev1, i, j, time_level).data();

#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double o2 = p_o2[k];
        const double o1 = p_o1[k];
        const double he = p_he[k];
        const double n2 = 1.0 - o2 - o1 - he;
        p_n2[k] = n2;
        p_vc[k] = cs_j * p_vn[k];
        const double denom =
            o2 * rinv_o2 + o1 * rinv_o1 + he * rinv_he + n2 * rinv_n2;
        const double mb = 1.0 / denom;
        p_mb[k] = mb;
        p_xm[k] = p0 * constants.Expz(lev0 + k) * mb / (boltz * p_tn[k]);
        p_st[k] = gask * p_tn[k] / (mb * grav);
      }
      p_xm[nlev - 1] = p0 * constants.Expz(lev1 - 1) * p_mb[nlev - 1] /
                       (boltz * p_tn[nlev - 2]);
      p_st[nlev - 1] = gask * (2.0 * p_tn[nlev - 2] - p_tn[nlev - 3]) /
                       (p_mb[nlev - 1] * grav);

      const double barm1 = 1.5 * p_mb[0] - 0.5 * p_mb[1];
#pragma GCC ivdep
      for (int k = 1; k < nlev; ++k) {
        p_bm[k] = 0.5 * (p_mb[k] + p_mb[k - 1]);
      }
      p_bm[0] = barm1;

      tni[0] = work->tlbc(i, j);
      expzi[0] = constants.ExpzmidInv() * constants.Expz(1);
#pragma GCC ivdep
      for (int k = 1; k < nlev - 1; ++k) {
        tni[static_cast<std::size_t>(k)] = 0.5 * (p_tn[k - 1] + p_tn[k]);
        expzi[static_cast<std::size_t>(k)] =
            constants.ExpzmidInv() * constants.Expz(lev0 + k);
      }
      tni[static_cast<std::size_t>(nlev - 1)] = p_tn[nlev - 2];
      expzi[static_cast<std::size_t>(nlev - 1)] =
          constants.Expzmid() * constants.Expz(lev1 - 1);
      const double* __restrict__ p_tni = tni.data();
      const double* __restrict__ p_expi = expzi.data();
#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        p_xmi[k] = p0 * p_expi[k] * p_bm[k] / (boltz * p_tni[k]);
        p_sti[k] = gask * p_tni[k] / (p_bm[k] * grav);
      }

      double* __restrict__ p_z =
          state->z.ColumnK(lev0, lev1, i, j, time_level).data();
      p_z[0] = work->z_lbc(i, j);
      for (int k = 0; k < nlev - 1; ++k) {
        p_z[k + 1] = dz_dzg * (p_tn[k] / p_mb[k]) + p_z[k];
      }
    }
  }

  constexpr double kDgtr = 1.74533e-2;
  for (int j = lat0; j <= lat1; ++j) {
    const double c2 = std::cos(2.0 * kDgtr * grid.Glat(j));
    const double g0 = 980.616 * (1.0 - 0.0026373 * c2);
    const double r0 = 2.0 * g0 / (3.085462e-6 + 2.27e-9 * c2);
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_z =
          state->z.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p_st =
          state->scht.ColumnK(lev0, lev1, i, j, time_level).data();
      double* __restrict__ p_zg = work->zg.ColumnK(lev0, lev1, i, j).data();
      const double q0 = r0 / (r0 + 0.5 * (p_z[0] + p_z[1]));
      double g_prev = g0 * (q0 * q0);
      p_zg[0] = p_z[0];
      for (int k = 1; k < nlev - 1; ++k) {
        const double zg_k = p_zg[k - 1] + dz_grav * p_st[k - 1] / g_prev;
        p_zg[k] = zg_k;
        const double qk = r0 / (r0 + 0.5 * (zg_k + p_z[k + 1]));
        g_prev = g0 * (qk * qk);
      }
      p_zg[nlev - 1] = 2.0 * p_zg[nlev - 2] - p_zg[nlev - 3];
    }
  }
}

}  // namespace tiegcm
