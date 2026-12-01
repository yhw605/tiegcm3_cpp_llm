#include "hdif.h"

#include <cmath>
#include <vector>

namespace tiegcm {

// hdif1 (hdif.F:22-115): compute fkmh from un_nm/vn_nm and fnrh from
// mbar/tn_nm. Fortran exchanges fkmh halos immediately afterward; the caller is
// responsible for that here.
void DiffusionCoefficients(const DerivedConstants& constants,
                           const State& state, int time_level, int lev0,
                           int lev1, int lon0, int lon1, int lat0, int lat1,
                           ThermalWorkspace* work) {
  constexpr double kCp2 = 0.2;
  const double con3 = 2.0 * kCp2 * kCp2;
  const double re_inv = constants.ReInv();
  const double dlamda = constants.Dlamda();
  const double dphi = constants.Dphi();
  for (int lat = lat0 - 2; lat <= lat1 + 1; ++lat) {
    const double abcsj = std::abs(constants.Cs(lat));
    const double abcsjp = std::abs(constants.Cs(lat + 1));
    const double con1 = re_inv * 0.5 / dlamda;
    const double con2 = re_inv / (dphi * (abcsj + abcsjp));
    const double cs1 = constants.Cs(lat + 1);
    const double cs0 = constants.Cs(lat);
    for (int i = lon0 - 2; i <= lon1 + 1; ++i) {
      const std::span<const double> c_un0 =
          state.un_nm.ColumnK(lev0, lev1 - 1, i, lat, time_level);
      const std::span<const double> c_un1 =
          state.un_nm.ColumnK(lev0, lev1 - 1, i + 1, lat, time_level);
      const std::span<const double> c_un0p =
          state.un_nm.ColumnK(lev0, lev1 - 1, i, lat + 1, time_level);
      const std::span<const double> c_un1p =
          state.un_nm.ColumnK(lev0, lev1 - 1, i + 1, lat + 1, time_level);
      const std::span<const double> c_vn0 =
          state.vn_nm.ColumnK(lev0, lev1 - 1, i, lat, time_level);
      const std::span<const double> c_vn1 =
          state.vn_nm.ColumnK(lev0, lev1 - 1, i + 1, lat, time_level);
      const std::span<const double> c_vn0p =
          state.vn_nm.ColumnK(lev0, lev1 - 1, i, lat + 1, time_level);
      const std::span<const double> c_vn1p =
          state.vn_nm.ColumnK(lev0, lev1 - 1, i + 1, lat + 1, time_level);
      const std::span<double> c_fkmh =
          work->fkmh.ColumnK(lev0, lev1 - 1, i, lat);
      const double* __restrict__ p_un0 = c_un0.data();
      const double* __restrict__ p_un1 = c_un1.data();
      const double* __restrict__ p_un0p = c_un0p.data();
      const double* __restrict__ p_un1p = c_un1p.data();
      const double* __restrict__ p_vn0 = c_vn0.data();
      const double* __restrict__ p_vn1 = c_vn1.data();
      const double* __restrict__ p_vn0p = c_vn0p.data();
      const double* __restrict__ p_vn1p = c_vn1p.data();
      double* __restrict__ p_fkmh = c_fkmh.data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const double delt = con1 * ((p_un1p[n] - p_un0p[n]) / cs1 +
                                    (p_un1[n] - p_un0[n]) / cs0) -
                            con2 * ((p_vn1p[n] + p_vn0p[n]) * abcsjp -
                                    (p_vn1[n] + p_vn0[n]) * abcsj);
        const double dels = con1 * ((p_vn1p[n] - p_vn0p[n]) / cs1 +
                                    (p_vn1[n] - p_vn0[n]) / cs0) +
                            con2 * ((p_un1p[n] + p_un0p[n]) * abcsjp -
                                    (p_un1[n] + p_un0[n]) * abcsj);
        p_fkmh[n] = con3 * std::sqrt(dels * dels + delt * delt);
      }
    }
  }
  for (int lat = lat0 - 2; lat <= lat1 + 2; ++lat) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      const std::span<const double> c_mbar =
          state.mbar.ColumnK(lev0, lev1 - 1, i, lat, time_level);
      const std::span<const double> c_tnnm =
          state.tn_nm.ColumnK(lev0, lev1 - 1, i, lat, time_level);
      const std::span<double> c_fnrh =
          work->fnrh.ColumnK(lev0, lev1 - 1, i, lat);
      const double* __restrict__ p_mbar = c_mbar.data();
      const double* __restrict__ p_tnnm = c_tnnm.data();
      double* __restrict__ p_fnrh = c_fnrh.data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        p_fnrh[n] = p_mbar[n] /
                    (p_tnnm[n] + 0.5 * (constants.T0(k) + constants.T0(k + 1)));
      }
    }
  }
}

namespace {

void DiffuseCol(int nlev, double con1, double con2, double w_n, double w_s,
                const double* __restrict__ h_c, const double* __restrict__ h_e,
                const double* __restrict__ h_w, const double* __restrict__ n_c,
                const double* __restrict__ s_c, const double* __restrict__ rho,
                double* __restrict__ out) {
#pragma GCC ivdep
  for (int n = 0; n < nlev; ++n) {
    double value = (h_c[n] * (-2.0) + h_e[n] + h_w[n]) * con1;
    const double dpsip = (n_c[n] - h_c[n]) * w_n;
    const double dpsim = (h_c[n] - s_c[n]) * w_s;
    value += (dpsip - dpsim) * con2;
    out[n] = value * rho[n];
  }
}

void Hdif3Col(int nlev_m1, double con1, double con2, double w_n, double w_s,
              const double* __restrict__ h_c, const double* __restrict__ h_e,
              const double* __restrict__ h_w, const double* __restrict__ n_c,
              const double* __restrict__ s_c, const double* __restrict__ scale,
              double* __restrict__ p_out) {
#pragma GCC ivdep
  for (int n = 0; n < nlev_m1; ++n) {
    double hd = (h_c[n] * (-2.0) + h_e[n] + h_w[n]) * con1;
    const double dpsip = (n_c[n] - h_c[n]) * w_n;
    const double dpsim = (h_c[n] - s_c[n]) * w_s;
    hd += (dpsip - dpsim) * con2;
    p_out[n] = hd * scale[n];
  }
  p_out[nlev_m1] = 0.0;
}

}  // namespace

// hdif2 (hdif.F:118-292): compute the six diffusion coefficients kld* from
// halo-exchanged fkmh/fnrh and halo values of winds, temperature, and
// composition. Fortran follows with hdif_bndlatlons to exchange them.
void DiffusionTerms(const DerivedConstants& constants, const State& state,
                    int time_level, int lev0, int lev1, int lon0, int lon1,
                    int lat0, int lat1, ThermalWorkspace* work) {
  const int nlev = lev1 - lev0 + 1;
  static thread_local std::vector<double> rho_col;
  rho_col.resize(static_cast<std::size_t>(nlev));
  double* __restrict__ rho = rho_col.data();
  const double re = constants.Re();
  const double dlamda = constants.Dlamda();
  const double dphi = constants.Dphi();

  for (int lat = lat0 - 1; lat <= lat1 + 1; ++lat) {
    const double cos_lat = constants.Cs(lat);
    const double flenl = re * std::abs(cos_lat) * dlamda;
    const double flenp = re * dphi;
    const double con1 =
        (flenl * flenl) / ((re * cos_lat * dlamda) * (re * cos_lat * dlamda));
    const double con2 = (flenp * flenp) / ((re * dphi) * (re * dphi) * cos_lat);
    const double w_n = 0.5 * (constants.Cs(lat + 1) + cos_lat);
    const double w_s = 0.5 * (cos_lat + constants.Cs(lat - 1));

    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ fw =
          work->fkmh.ColumnK(lev0, lev1, i - 1, lat).data();
      const double* __restrict__ fc =
          work->fkmh.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ fwn =
          work->fkmh.ColumnK(lev0, lev1, i - 1, lat + 1).data();
      const double* __restrict__ fcn =
          work->fkmh.ColumnK(lev0, lev1, i, lat + 1).data();
      const double* __restrict__ fnrh =
          work->fnrh.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
      for (int n = 0; n < nlev - 1; ++n) {
        rho[n] = 0.25 * (fw[n] + fc[n] + fwn[n] + fcn[n]) * fnrh[n];
      }
      rho[nlev - 1] = 0.0;

      auto apply4 = [&](const Field<4>& src, Field<3>* dst) {
        DiffuseCol(nlev, con1, con2, w_n, w_s,
                   src.ColumnK(lev0, lev1, i, lat, time_level).data(),
                   src.ColumnK(lev0, lev1, i + 1, lat, time_level).data(),
                   src.ColumnK(lev0, lev1, i - 1, lat, time_level).data(),
                   src.ColumnK(lev0, lev1, i, lat + 1, time_level).data(),
                   src.ColumnK(lev0, lev1, i, lat - 1, time_level).data(), rho,
                   dst->ColumnK(lev0, lev1, i, lat).data());
      };
      apply4(state.un_nm, &work->kldu);
      apply4(state.vn_nm, &work->kldv);
      apply4(state.tn_nm, &work->kldt);
      apply4(state.o2_nm, &work->kldo2);
      apply4(state.o1_nm, &work->kldo1);
      apply4(state.he_nm, &work->kldhe);
    }
  }
}

// hdif3 (hdif.F:332-): compute diffusion fluxes hd* from halo-exchanged kld*, fnrh, and cp.
void DiffusionFluxes(const DerivedConstants& constants, int lev0, int lev1,
                     int lon0, int lon1, int lat0, int lat1,
                     ThermalWorkspace* work) {
  const int nlev = lev1 - lev0 + 1;
  const int nlev_m1 = nlev - 1;
  static thread_local std::vector<double> inv_buf, inv_cp_buf;
  inv_buf.resize(static_cast<std::size_t>(nlev_m1));
  inv_cp_buf.resize(static_cast<std::size_t>(nlev_m1));
  double* __restrict__ inv_p = inv_buf.data();
  double* __restrict__ inv_cp_p = inv_cp_buf.data();
  const double re = constants.Re();
  const double dlamda = constants.Dlamda();
  const double dphi = constants.Dphi();

  for (int lat = lat0; lat <= lat1; ++lat) {
    const double cos_lat = constants.Cs(lat);
    const double flenl = re * std::abs(cos_lat) * dlamda;
    const double flenp = re * dphi;
    const double con1 =
        (flenl * flenl) / ((re * cos_lat * dlamda) * (re * cos_lat * dlamda));
    const double con2 = (flenp * flenp) / ((re * dphi) * (re * dphi) * cos_lat);
    const double w_n = 0.5 * (constants.Cs(lat + 1) + cos_lat);
    const double w_s = 0.5 * (cos_lat + constants.Cs(lat - 1));

    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_fnrh =
          work->fnrh.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_cp =
          work->cp.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
      for (int n = 0; n < nlev_m1; ++n) {
        const double inv = -1.0 / p_fnrh[n];
        inv_p[n] = inv;
        inv_cp_p[n] = inv * (0.5 * (p_cp[n] + p_cp[n + 1]));
      }
      auto apply3 = [&](const Field<3>& coef, Field<3>* out,
                        const double* __restrict__ sc) {
        Hdif3Col(nlev_m1, con1, con2, w_n, w_s,
                 coef.ColumnK(lev0, lev1, i, lat).data(),
                 coef.ColumnK(lev0, lev1, i + 1, lat).data(),
                 coef.ColumnK(lev0, lev1, i - 1, lat).data(),
                 coef.ColumnK(lev0, lev1, i, lat + 1).data(),
                 coef.ColumnK(lev0, lev1, i, lat - 1).data(), sc,
                 out->ColumnK(lev0, lev1, i, lat).data());
      };
      apply3(work->kldu, &work->hdu, inv_p);
      apply3(work->kldv, &work->hdv, inv_p);
      apply3(work->kldt, &work->hdt, inv_cp_p);
      apply3(work->kldo2, &work->hdo2, inv_p);
      apply3(work->kldo1, &work->hdo1, inv_p);
      apply3(work->kldhe, &work->hdhe, inv_p);
    }
  }
}

}  // namespace tiegcm
