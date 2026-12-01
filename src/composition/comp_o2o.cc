#include "comp_o2o.h"

#include <cmath>
#include <cstddef>

#include "chemrates.h"

namespace tiegcm {

MajorChemistry::MajorChemistry(const Grid& grid, const int lon0, const int lon1,
                               const int lat0, const int lat1) {
  for (auto& row : rows_) {
    row = Field<4>({1, lon0, 0, lat0}, {grid.Nlevp1(), lon1, 3, lat1});
  }
}

void CompO2O(const DerivedConstants& constants, const State& state,
             const int time_level, const ThermalWorkspace& work, const int lev0,
             const int lev1, const int lon0, const int lon1, const int lat,
             MajorChemistry* fs) {
  const int n = lev1 - lev0;
  const double rmass_o2 = constants.RmassO2();
  const double rmass_o1 = constants.RmassO1();
  const double rmass_no = constants.RmassNo();
  const double rmass_n4s = constants.RmassN4s();
  const double rmass_n2d = constants.RmassN2d();
  const double rmassinv_o1 = constants.RmassInvO1();
  const double rmassinv_o2 = constants.RmassInvO2();

  Field<4>& r1 = fs->row(1);
  Field<4>& r2 = fs->row(2);
  Field<4>& r3 = fs->row(3);

  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_o1 =
        state.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_mbar =
        state.mbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_xnm =
        state.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_op =
        state.op.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_no =
        state.no.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n4s =
        state.n4s.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2d =
        state.n2d.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_o2p =
        state.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_ne =
        state.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_n2p =
        state.n2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_np =
        state.nplus.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_nop =
        state.nop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rj =
        work.rj.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qo2p =
        work.qo2p.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_qop =
        work.qop.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b1 =
        work.beta1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b2 =
        work.beta2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b3 =
        work.beta3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_b8 =
        work.beta8.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra1 =
        work.ra1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_ra2 =
        work.ra2.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk1 =
        work.rk1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rk3 =
        work.rk3.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_rkm12 =
        work.rkm12.ColumnK(lev0, lev1, i, lat).data();

    double* __restrict__ f10 = r1.ColumnK(lev0, lev1, i, 0, lat).data();
    double* __restrict__ f11 = r1.ColumnK(lev0, lev1, i, 1, lat).data();
    double* __restrict__ f12 = r1.ColumnK(lev0, lev1, i, 2, lat).data();
    double* __restrict__ f13 = r1.ColumnK(lev0, lev1, i, 3, lat).data();
    double* __restrict__ f20 = r2.ColumnK(lev0, lev1, i, 0, lat).data();
    double* __restrict__ f21 = r2.ColumnK(lev0, lev1, i, 1, lat).data();
    double* __restrict__ f22 = r2.ColumnK(lev0, lev1, i, 2, lat).data();
    double* __restrict__ f23 = r2.ColumnK(lev0, lev1, i, 3, lat).data();
    double* __restrict__ f30 = r3.ColumnK(lev0, lev1, i, 0, lat).data();
    double* __restrict__ f31 = r3.ColumnK(lev0, lev1, i, 1, lat).data();
    double* __restrict__ f32 = r3.ColumnK(lev0, lev1, i, 2, lat).data();
    double* __restrict__ f33 = r3.ColumnK(lev0, lev1, i, 3, lat).data();

#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double o1 = p_o1[k];
      const double mbar = p_mbar[k];
      const double xnmbar = p_xnm[k];
      const double op = p_op[k];
      const double no = p_no[k];
      const double n4s = p_n4s[k];
      const double n2d = p_n2d[k];
      const double o2p = p_o2p[k];
      const double n2p = p_n2p[k];
      const double nplus = p_np[k];
      const double nop = p_nop[k];

      const double rji = 0.5 * (p_rj[k] + p_rj[k + 1]);
      const double qo2pi = 0.5 * (p_qo2p[k] + p_qo2p[k + 1]);
      const double qopi = 0.5 * (p_qop[k] + p_qop[k + 1]);
      const double beta8i = 0.5 * (p_b8[k] + p_b8[k + 1]);
      const double ne_geomean = std::sqrt(p_ne[k] * p_ne[k + 1]);

      const double pox1 = xnmbar * xnmbar *
                              ((p_b3[k] * n4s / rmass_n4s * no / rmass_no) +
                               (kBeta6 * n2d / rmass_n2d * no / rmass_no)) +
                          beta8i * no / rmass_no * xnmbar +
                          xnmbar * ((kRk4 * o2p * n4s / rmass_n4s) +
                                    (kRk10 * op * n2d / rmass_n2d)) +
                          (p_ra1[k] * nop + 2.0 * p_ra2[k] * o2p) * ne_geomean;
      const double pox2 =
          xnmbar * (p_b1[k] * n4s / rmass_n4s + p_b2[k] * n2d / rmass_n2d) +
          p_rk1[k] * op + kRk7 * nplus + 2.0 * rji;
      const double lox1 = 2.0 * p_rkm12[k] * xnmbar / mbar;
      const double lox2 = p_rk3[k] * n2p + kRk8 * nplus;
      const double lox3 = qopi;

      const double po21 = p_rkm12[k] * xnmbar / mbar;
      const double po23 = kRk5 * no / rmass_no * o2p * xnmbar;
      const double lo21 =
          xnmbar * (p_b1[k] * n4s / rmass_n4s + p_b2[k] * n2d / rmass_n2d) +
          p_rk1[k] * op + (kRk6 + kRk7) * nplus + kRk9 * n2p + rji;
      const double lo22 = qo2pi;

      f11[k] = -lo21;
      f12[k] = xnmbar * po21 * o1 * rmassinv_o1 * rmass_o2 * rmassinv_o1;
      f21[k] = pox2 * rmass_o1 * rmassinv_o2;
      f22[k] = -lox2 - lox1 * o1 * rmassinv_o1 * xnmbar;
      f10[k] = (po23 - lo22) * rmass_o2 / xnmbar;
      f20[k] = (pox1 - lox3) * rmass_o1 / xnmbar;
      f30[k] = 0.0;
      f13[k] = 0.0;
      f23[k] = 0.0;
      f31[k] = 0.0;
      f32[k] = 0.0;
      f33[k] = 0.0;
    }
  }
}

}  // namespace tiegcm
