#include "qjoule.h"

namespace tiegcm {

void JouleHeating(const Field<3>& un, const Field<3>& vn, const Field<3>& omega,
                  const Field<3>& ui, const Field<3>& vi, const Field<3>& wi,
                  const Field<3>& lam1, const Field<3>& scht, int lev0,
                  int lev1, int lon0, int lon1, int lat, double joulefac,
                  Field<3>* qji_tn) {
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const double zonal =
          0.5 * (ui(k, i, lat) + ui(k + 1, i, lat)) - un(k, i, lat);
      const double meridional =
          0.5 * (vi(k, i, lat) + vi(k + 1, i, lat)) - vn(k, i, lat);
      const double vertical =
          0.5 * (wi(k, i, lat) + wi(k + 1, i, lat) -
                 scht(k, i, lat) * (omega(k, i, lat) + omega(k + 1, i, lat)));
      (*qji_tn)(k, i, lat) =
          0.5 * (lam1(k, i, lat) + lam1(k + 1, i, lat)) *
          (zonal * zonal + meridional * meridional + vertical * vertical) *
          joulefac;
    }
  }
}

void JouleHeatingNeutral(const State& input, int time_level, int lev0, int lev1,
                         int lon0, int lon1, int lat, double joulefac,
                         ThermalWorkspace* work) {
  const int n = lev1 - lev0;
  for (int i = lon0; i <= lon1; ++i) {
    const double* __restrict__ p_ui =
        input.ui.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_vi =
        input.vi.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_wi =
        input.wi.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_lam =
        input.lam1.ColumnK(lev0, lev1, i, lat).data();
    const double* __restrict__ p_un =
        input.un.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_vn =
        input.vn.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_om =
        input.omega.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_st =
        input.scht.ColumnK(lev0, lev1, i, lat, time_level).data();
    double* __restrict__ p_out =
        work->qji_tn.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
    for (int k = 0; k < n; ++k) {
      const double zonal = 0.5 * (p_ui[k] + p_ui[k + 1]) - p_un[k];
      const double meridional = 0.5 * (p_vi[k] + p_vi[k + 1]) - p_vn[k];
      const double vertical =
          0.5 * (p_wi[k] + p_wi[k + 1] - p_st[k] * (p_om[k] + p_om[k + 1]));
      p_out[k] =
          0.5 * (p_lam[k] + p_lam[k + 1]) *
          (zonal * zonal + meridional * meridional + vertical * vertical) *
          joulefac;
    }
  }
}

void JouleHeatingIon(const DerivedConstants& constants, const State& input,
                     int time_level, int lev0, int lev1, int lon0, int lon1,
                     int lat0, int lat1, ThermalWorkspace* work) {
  const int n = lev1 - lev0;
  const double r_o1 = constants.RmassO1();
  const double r_o2 = constants.RmassO2();
  const double r_n4s = constants.RmassN4s();
  const double r_n2 = constants.RmassN2();
  const double r_no = constants.RmassNo();
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_op =
          input.op.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_o2p =
          input.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_np =
          input.nplus.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_n2p =
          input.n2p.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_nop =
          input.nop.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_mb =
          input.mbar.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_om =
          input.omega.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_st =
          input.scht.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_ui =
          input.ui.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_vi =
          input.vi.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_wi =
          input.wi.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_un =
          input.un.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_vn =
          input.vn.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_lam =
          input.lam1.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ p_out =
          work->qji_ti.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < n; ++k) {
        const double op = p_op[k];
        const double o2p = p_o2p[k];
        const double nplus = p_np[k];
        const double n2p = p_n2p[k];
        const double nop = p_nop[k];
        double m_i =
            op * r_o1 + o2p * r_o2 + nplus * r_n4s + n2p * r_n2 + nop * r_no;
        m_i /= (op + o2p + nplus + n2p + nop);
        const double m_n = p_mb[k];
        const double mfac = m_n / (m_i + m_n);
        const double vert_vel = 0.5 * (p_om[k] + p_om[k + 1]) * p_st[k];
        const double uii = 0.5 * (p_ui[k] + p_ui[k + 1]);
        const double vii = 0.5 * (p_vi[k] + p_vi[k + 1]);
        const double wii = 0.5 * (p_wi[k] + p_wi[k + 1]);
        const double du = uii - p_un[k];
        const double dv = vii - p_vn[k];
        const double dw = wii - vert_vel;
        p_out[k] = mfac * 0.5 * (p_lam[k] + p_lam[k + 1]) *
                   (du * du + dv * dv + dw * dw);
      }
    }
  }
}

}  // namespace tiegcm
