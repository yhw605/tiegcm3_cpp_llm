#include "qjnno.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "chemrates.h"

namespace tiegcm {

void NoChemistryHeating(const DerivedConstants& constants, const State& state,
                        int time_level, int lev0, int lev1, int lon0, int lon1,
                        int lat, ThermalWorkspace* work) {
  const int itc = state.itc;
  const int nk = lev1 - lev0 + 1;
  const int n = nk - 1;
  const double avo_evergs = constants.Avo() * constants.Evergs();
  const double ri_n4s = constants.RmassInvN4s();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_no = constants.RmassInvNo();
  const double ri_n2d = constants.RmassInvN2d();
  const double ri_o1 = constants.RmassInvO1();

  static thread_local std::vector<double> deltaq;
  deltaq.resize(static_cast<std::size_t>(nk));
  double* __restrict__ p_dq = deltaq.data();

  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_xnm =
        state.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o2 =
        state.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_no =
        state.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n4s =
        state.n4s.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2d =
        state.n2d.ColumnK(lev0, lev1, i, lat, itc).data();
    const double* __restrict__ p_ne =
        state.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_b1 =
        work->beta1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b2 =
        work->beta2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b3 =
        work->beta3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b5 =
        work->beta5.ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_qtot =
        work->qtotal.ColumnK(lev0, lev1, i, lat).data();

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double xnmbar = p_xnm[k];
      const double o2 = p_o2[k];
      const double no = p_no[k];
      p_dq[k] =
          avo_evergs * xnmbar *
          (p_n4s[k] * ri_n4s *
               (p_b1[k] * o2 * ri_o2 * 1.4 + p_b3[k] * no * ri_no * 2.68) +
           p_n2d[k] * ri_n2d *
               (p_b2[k] * o2 * ri_o2 * 1.84 + kBeta4 * p_o1[k] * ri_o1 * 2.38 +
                p_b5[k] * 0.5 * (p_ne[k] + p_ne[k + 1]) * 2.38 / xnmbar +
                kBeta6 * no * ri_no * 5.63));
    }

#pragma GCC ivdep
    for (int k = 1; k < n; ++k) {
      const double dq = std::max(p_dq[k - 1] * p_dq[k], 1.0e-20);
      p_qtot[k] += std::sqrt(dq);
    }
    p_qtot[0] += 1.5 * p_dq[0] - 0.5 * p_dq[1];
    p_qtot[nk - 1] += 1.5 * p_dq[nk - 2] - 0.5 * p_dq[nk - 3];
  }
}

}  // namespace tiegcm
