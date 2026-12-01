#include "qjion.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "chemrates.h"

namespace tiegcm {

void IonChemistryHeating(const DerivedConstants& constants, const State& input,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lat, ThermalWorkspace* work) {
  const double avo = constants.Avo();
  const double evergs = constants.Evergs();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_n2 = constants.RmassInvN2();
  const double ri_no = constants.RmassInvNo();
  const double ri_n2d = constants.RmassInvN2d();
  const double ri_n4s = constants.RmassInvN4s();
  const double photo_fac = 0.05 * 35.0 * avo * evergs;
  const int nk = lev1 - lev0 + 1;
  const int n = nk - 1;

  static thread_local std::vector<double> qphoto, qic;
  qphoto.resize(static_cast<std::size_t>(nk));
  qic.resize(static_cast<std::size_t>(nk));
  double* __restrict__ p_qphoto = qphoto.data();
  double* __restrict__ p_qic = qic.data();

  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_qo2p =
        work->qo2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qop =
        work->qop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qn2p =
        work->qn2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qnop =
        work->qnop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qnp =
        work->qnp.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qop2d =
        work->qop2d.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qop2p =
        work->qop2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_xni =
        input.xnmbari.ColumnK(lev0, lev1, i, lat, time_level).data();

#pragma GCC ivdep
    for (int k = 0; k < nk; ++k) {
      const double qtot = p_qo2p[k] + p_qop[k] + p_qn2p[k] + p_qnop[k] +
                          p_qnp[k] + p_qop2d[k] + p_qop2p[k];
      p_qphoto[k] = qtot * photo_fac / p_xni[k];
    }

    const double* __restrict__ p_o2 =
        input.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        input.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2 =
        input.n2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_o2p =
        input.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_op =
        input.op.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n4s =
        input.n4s.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2d =
        input.n2d.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_no =
        input.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_ne =
        input.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2p =
        input.n2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_np =
        input.nplus.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_nop =
        input.nop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_xi2p =
        input.xiop2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_xi2d =
        input.xiop2d.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_xnm =
        input.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_rk1 =
        work->rk1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk2 =
        work->rk2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk3 =
        work->rk3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra1 =
        work->ra1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra2 =
        work->ra2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra3 =
        work->ra3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk19 =
        work->rk19.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk20 =
        work->rk20.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk25 =
        work->rk25.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qtot =
        work->qtotal.ColumnK(lev0, lev1, i, lat).data();

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double o2 = p_o2[k];
      const double o1 = p_o1[k];
      const double n2 = p_n2[k];
      const double o2p = p_o2p[k];
      const double op = p_op[k];
      const double n4s = p_n4s[k];
      const double n2d = p_n2d[k];
      const double no = p_no[k];
      const double ne_avg = 0.5 * (p_ne[k] + p_ne[k + 1]);
      const double n2p = p_n2p[k];
      const double nplus = p_np[k];
      const double nop = p_nop[k];
      const double xiop2p = p_xi2p[k];
      const double xiop2d = p_xi2d[k];
      const double xnmbar = p_xnm[k];

      const double ion_neutral =
          o2 * ri_o2 *
              (p_rk1[k] * op * 1.555 + (kRk6 * 2.486 + kRk7 * 6.699) * nplus +
               kRk9 * n2p * 3.52) +
          op * (p_rk2[k] * n2 * ri_n2 * 1.0888 + kRk10 * n2d * ri_n2d * 1.45) +
          o1 * ri_o1 * (p_rk3[k] * n2p * 0.70 + kRk8 * nplus * 0.98) +
          o2p * (kRk4 * n4s * ri_n4s * 4.21 + kRk5 * no * ri_no * 2.813);
      const double recomb = p_ra1[k] * nop * 0.854 + p_ra2[k] * o2p * 5.2755 +
                            p_ra3[k] * n2p * 3.678;
      const double term1 =
          (avo * ion_neutral + ne_avg * recomb / xnmbar) * evergs;

      const double meta_ion =
          ((kRk16 * 3.02 + kRk17 * 0.7) * n2 * ri_n2 +
           kRk18 * o1 * ri_o1 * 5.0) *
              xiop2p +
          (kRk23 * n2 * ri_n2 * 1.33 + kRk24 * o1 * ri_o1 * 3.31 +
           kRk26 * 4.87 * o2 * ri_o2) *
              xiop2d;
      const double meta_loss =
          ne_avg * ((p_rk19[k] * 5.0 + p_rk20[k] * 1.69) * xiop2p +
                    p_rk25[k] * 3.31 * xiop2d) -
          (kRk21 * 5.02 + kRk22 * 1.69) * xiop2p - kRk27 * 3.33 * xiop2d;
      const double term2 = (avo * meta_ion + meta_loss / xnmbar) * evergs;

      p_qic[k] = std::max(term1 + term2, 1.0e-20);
    }

#pragma GCC ivdep
    for (int k = 0; k < nk - 2; ++k) {
      p_qtot[k + 1] += p_qphoto[k + 1] + std::sqrt(p_qic[k] * p_qic[k + 1]);
    }
    p_qtot[0] +=
        p_qphoto[0] + std::sqrt(p_qic[0] * p_qic[0] * p_qic[0] / p_qic[1]);
    p_qtot[nk - 1] +=
        p_qphoto[nk - 1] + std::sqrt(p_qic[nk - 2] * p_qic[nk - 2] *
                                     p_qic[nk - 2] / p_qic[nk - 3]);
  }
}

}  // namespace tiegcm
