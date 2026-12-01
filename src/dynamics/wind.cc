#include "wind.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "advec.h"
#include "block_tridiagonal.h"
#include "smooth.h"

namespace tiegcm {
namespace {

constexpr double kMissing = 1.0e36;
constexpr double kTemperatureWeight = 0.225;

int Slot2(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

int Slot3(int k, int i, int j, int lev0, int nlev, int lon0, int nlon,
          int lat0) {
  return (k - lev0) + nlev * ((i - lon0) + nlon * (j - lat0));
}

void Zero(Block2* block) {
  block->a[0][0] = 0;
  block->a[0][1] = 0;
  block->a[1][0] = 0;
  block->a[1][1] = 0;
}

void PeriodicLongitude(int lev0, int lev1, int nlon, int lat0, int lat1,
                       int level, Field<4>* field) {
  for (int j = lat0; j <= lat1; ++j) {
    for (int k = lev0; k <= lev1; ++k) {
      (*field)(k, 1, j, level) = (*field)(k, nlon + 1, j, level);
      (*field)(k, 2, j, level) = (*field)(k, nlon + 2, j, level);
      (*field)(k, nlon + 3, j, level) = (*field)(k, 3, j, level);
      (*field)(k, nlon + 4, j, level) = (*field)(k, 4, j, level);
    }
  }
}

// filter_uv from duv.F:488-491 operates on the (lev0:lev1-1, lon0-2:lon1+2,
// lat0-2:lat1+2) slices of un_upd/vn_upd. In C++ these are single time levels
// of Field<4> that cannot yield a Field<3> reference, so copy in/out via
// temporary 3D fields.
void FilterUpdatedWind(const DerivedConstants& constants, int lon_max, int lev0,
                       int lev1, int lon0, int lon1, int lat0, int lat1,
                       int level, const GlobalRingFilter& filter, Field<4>* un,
                       Field<4>* vn) {
  static thread_local Field<3> un_slice, vn_slice;
  static thread_local bool ready = false;
  const std::array<int, 3> want_orig{lev0, lon0, lat0};
  const std::array<std::size_t, 3> want_ext{
      static_cast<std::size_t>(lev1 - lev0),
      static_cast<std::size_t>(lon1 - lon0 + 1),
      static_cast<std::size_t>(lat1 - lat0 + 1)};
  if (!ready || un_slice.Origin() != want_orig ||
      un_slice.Extent() != want_ext) {
    un_slice = Field<3>({lev0, lon0, lat0}, {lev1 - 1, lon1, lat1});
    vn_slice = Field<3>({lev0, lon0, lat0}, {lev1 - 1, lon1, lat1});
    ready = true;
  }
  const std::size_t col_bytes =
      static_cast<std::size_t>(lev1 - lev0) * sizeof(double);
  for (int j = lat0; j <= lat1; ++j) {
    if (constants.FilterChunks(j) == 0) continue;
    for (int i = lon0; i <= lon1; ++i) {
      std::memcpy(un_slice.ColumnK(lev0, lev1 - 1, i, j).data(),
                  un->ColumnK(lev0, lev1 - 1, i, j, level).data(), col_bytes);
      std::memcpy(vn_slice.ColumnK(lev0, lev1 - 1, i, j).data(),
                  vn->ColumnK(lev0, lev1 - 1, i, j, level).data(), col_bytes);
    }
  }
  // filter_uv at duv.F:908 uses (3, kLinear), same as filter_tn at dt.F:389.
  FilterUpdated(lon_max, &un_slice, lev0, lev1 - 1, lon0, lon1, lat0, lat1,
                filter, /*order=*/3, RingFilterKind::kLinear);
  FilterUpdated(lon_max, &vn_slice, lev0, lev1 - 1, lon0, lon1, lat0, lat1,
                filter, /*order=*/3, RingFilterKind::kLinear);
  for (int j = lat0; j <= lat1; ++j) {
    if (constants.FilterChunks(j) == 0) continue;
    for (int i = lon0; i <= lon1; ++i) {
      std::memcpy(un->ColumnK(lev0, lev1 - 1, i, j, level).data(),
                  un_slice.ColumnK(lev0, lev1 - 1, i, j).data(), col_bytes);
      std::memcpy(vn->ColumnK(lev0, lev1 - 1, i, j, level).data(),
                  vn_slice.ColumnK(lev0, lev1 - 1, i, j).data(), col_bytes);
    }
  }
}

}  // namespace

void PressureGradient(const DerivedConstants& constants, const State& state,
                      const int time_level, const int updated_level,
                      const int lev0, const int lev1, const int lon0,
                      const int lon1, const int lat0, const int lat1,
                      const int lon_max, double* zl, double* zp,
                      const ZtmpHaloExchanger& halo) {
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  // 4th-order longitude differences in dldp read i±2, so ztmp needs ±2
  // longitude halos. Latitude halos are unneeded: zp's latitude differences use
  // state.z, which already carries halos.
  static thread_local Field<3> ztmp;
  static thread_local bool ztmp_ready = false;
  const std::array<int, 3> want_orig{lev0, lon0 - 2, lat0 - 2};
  const std::array<std::size_t, 3> want_ext{
      static_cast<std::size_t>(nlev), static_cast<std::size_t>(nlon + 4),
      static_cast<std::size_t>(lat1 - lat0 + 5)};
  if (!ztmp_ready || ztmp.Origin() != want_orig || ztmp.Extent() != want_ext) {
    ztmp = Field<3>({lev0, lon0 - 2, lat0 - 2}, {lev1, lon1 + 2, lat1 + 2});
    ztmp_ready = true;
  }

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      ztmp(lev0, i, lat) = state.z(lev0, i, lat, time_level);
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const double tn = state.tn(k, i, lat, time_level);
        const double tn_nm = state.tn_nm(k, i, lat, time_level);
        const double tn_upd = state.tn(k, i, lat, updated_level);
        double tbar = tn * -2.0 + tn_nm;
        tbar = (tbar + tn_upd) * kTemperatureWeight;
        tbar += tn;
        const double dztbar = (constants.Dz() / constants.Dzgrav()) *
                              (tbar / state.mbar(k, i, lat, time_level));
        ztmp(k + 1, i, lat) = dztbar + ztmp(k, i, lat);
      }
    }
  }

  // mp_periodic_f3d and mp_bndlons_f3d before dldp in glp (duv.F:647-649).
  // **Periodic columns must be overwritten from interior columns rather than
  // read directly from state**: dt's tridiagonal solve writes only 3..146,
  // leaving periodic columns 1, 2, 147, 148 at the previous step (0 on step 1),
  // while tn_upd feeds ztmp. Fortran's mp_periodic_f3d performs that overwrite
  // here; it must also run in single-process runs, so the callback is not gated
  // on whether this process owns the full ring.
  if (halo) {
    halo(&ztmp);
  }

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon_begin; i <= lon_end; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        const int at = Slot3(k, i, lat, lev0, nlev, lon0, nlon, lat0);
        zl[at] = constants.Dlamda2div3() *
                     (ztmp(k, i + 1, lat) - ztmp(k, i - 1, lat)) -
                 constants.Dlamda1div12() *
                     (ztmp(k, i + 2, lat) - ztmp(k, i - 2, lat));
        zp[at] = constants.Dphi2div3() * (state.z(k, i, lat + 1, time_level) -
                                          state.z(k, i, lat - 1, time_level)) -
                 constants.Dphi1div12() * (state.z(k, i, lat + 2, time_level) -
                                           state.z(k, i, lat - 2, time_level));
      }
    }
    for (int i = lon_begin; i <= lon_end; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int at = Slot3(k, i, lat, lev0, nlev, lon0, nlon, lat0);
        const int above = Slot3(k + 1, i, lat, lev0, nlev, lon0, nlon, lat0);
        zl[at] = (zl[at] + zl[above]) *
                 (0.5 * constants.Grav() * constants.Racs(lat));
        zp[at] =
            (zp[at] + zp[above]) * (0.5 * constants.Grav() * constants.ReInv());
      }
    }
  }

  if (lon0 == 1 && lon1 == lon_max) {
    const int nlon_model = lon_max - 4;
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int k = lev0; k <= lev1; ++k) {
        const auto copy = [&](double* field, int from, int to) {
          field[Slot3(k, to, lat, lev0, nlev, lon0, nlon, lat0)] =
              field[Slot3(k, from, lat, lev0, nlev, lon0, nlon, lat0)];
        };
        copy(zl, nlon_model + 1, 1);
        copy(zl, nlon_model + 2, 2);
        copy(zl, 3, nlon_model + 3);
        copy(zl, 4, nlon_model + 4);
        copy(zp, nlon_model + 1, 1);
        copy(zp, nlon_model + 2, 2);
        copy(zp, 3, nlon_model + 3);
        copy(zp, 4, nlon_model + 4);
      }
    }
  }
}

double AdvanceWind(const DerivedConstants& constants, const State& input,
                   const int time_level, const int output_level, const int lev0,
                   const int lev1, const int lon0, const int lon1,
                   const int lat0, const int lat1, const int lon_max,
                   const int day, const IonDrag* drag, ThermalWorkspace* work,
                   State* state, const ZtmpHaloExchanger& halo,
                   const GlobalRingFilter& uv_filter) {
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  const int count = nlev * nlon * nlat;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  static thread_local std::vector<double> advec_un, advec_vn, zl, zp, un_smooth,
      vn_smooth;
  for (auto* v : {&advec_un, &advec_vn, &zl, &zp, &un_smooth, &vn_smooth}) {
    v->resize(static_cast<std::size_t>(count));
  }

  for (int lat = lat0; lat <= lat1; ++lat) {
    HorizontalAdvection(constants, input, input.un, time_level, lev0, lev1,
                        lon0, lon1, lon_max, lat,
                        advec_un.data() + nlev * nlon * (lat - lat0));
    HorizontalAdvection(constants, input, input.vn, time_level, lev0, lev1,
                        lon0, lon1, lon_max, lat,
                        advec_vn.data() + nlev * nlon * (lat - lat0));
  }
  PressureGradient(constants, input, time_level, output_level, lev0, lev1, lon0,
                   lon1, lat0, lat1, lon_max, zl.data(), zp.data(), halo);
  ShapiroSmooth(constants, input.un_nm, time_level, lev0, lev1, lon0, lon1,
                lat0, lat1, lon_max, un_smooth.data());
  ShapiroSmooth(constants, input.vn_nm, time_level, lev0, lev1, lon0, lon1,
                lat0, lat1, lon_max, vn_smooth.data());

  double max_residual = 0;
  const int column = nlev * nlon;
  static thread_local std::vector<Block2> pp, qq, rr;
  static thread_local std::vector<Rhs2> ss, xx;
  static thread_local std::vector<double> eddy, viscosity;
  pp.resize(static_cast<std::size_t>(column));
  qq.resize(static_cast<std::size_t>(column));
  rr.resize(static_cast<std::size_t>(column));
  ss.resize(static_cast<std::size_t>(column));
  xx.resize(static_cast<std::size_t>(column));
  eddy.resize(static_cast<std::size_t>(column));
  viscosity.resize(static_cast<std::size_t>(column));
  static thread_local std::vector<double> zero_col;
  zero_col.assign(static_cast<std::size_t>(nlev), 0.0);
  const double* zptr = zero_col.data();
  const Field<3>* lxx_field = drag == nullptr ? nullptr : drag->lxx;
  const Field<3>* lyy_field = drag == nullptr ? nullptr : drag->lyy;
  const Field<3>* lxy_field = drag == nullptr ? nullptr : drag->lxy;
  const Field<3>* lyx_field = drag == nullptr ? nullptr : drag->lyx;
  const Field<3>* ui_field = drag == nullptr ? nullptr : drag->ui;
  const Field<3>* vi_field = drag == nullptr ? nullptr : drag->vi;
  const Field<3>* fe_field = drag == nullptr ? nullptr : drag->fe;
  const Field<3>* fn_field = drag == nullptr ? nullptr : drag->fn;
  const double dtx2inv = constants.Dtx2inv();
  const double p0 = constants.P0();
  const double grav = constants.Grav();
  const double dz = constants.Dz();
  const double inv_2dz = 1.0 / (2.0 * dz);
  const double inv_p0_dz2 = grav / (p0 * dz * dz);
  const double re = constants.Re();

  for (int lat = lat0; lat <= lat1; ++lat) {
    const double cor_lat = constants.Cor(lat);
    const double tan_lat_over_re = constants.TanPhi(lat) / re;
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t col_off =
          static_cast<std::size_t>(nlev) * static_cast<std::size_t>(i - lon0);
      const std::size_t lat_off = static_cast<std::size_t>(nlev) *
                                  (static_cast<std::size_t>(i - lon0) +
                                   static_cast<std::size_t>(nlon) *
                                       static_cast<std::size_t>(lat - lat0));
      auto col_of = [&](const Field<3>* f) -> const double* {
        return f == nullptr ? zptr : f->ColumnK(lev0, lev1, i, lat).data();
      };
      const double* __restrict__ p_lxx = col_of(lxx_field);
      const double* __restrict__ p_lyy = col_of(lyy_field);
      const double* __restrict__ p_lxy = col_of(lxy_field);
      const double* __restrict__ p_lyx = col_of(lyx_field);
      const double* __restrict__ p_ui = col_of(ui_field);
      const double* __restrict__ p_vi = col_of(vi_field);
      const double* __restrict__ p_fe = col_of(fe_field);
      const double* __restrict__ p_fn = col_of(fn_field);
      const double* __restrict__ p_hdu =
          work->hdu.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_hdv =
          work->hdv.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_km =
          work->km.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_scht =
          input.scht.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_schti =
          input.schti.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_un =
          input.un.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_om =
          input.omega.ColumnK(lev0, lev1, i, lat, output_level).data();
      const double* __restrict__ p_us = un_smooth.data() + lat_off;
      const double* __restrict__ p_vs = vn_smooth.data() + lat_off;
      const double* __restrict__ p_au = advec_un.data() + lat_off;
      const double* __restrict__ p_av = advec_vn.data() + lat_off;
      const double* __restrict__ p_zl = zl.data() + lat_off;
      const double* __restrict__ p_zp = zp.data() + lat_off;
      double* __restrict__ p_ed = eddy.data() + col_off;
      double* __restrict__ p_vis = viscosity.data() + col_off;
      Rhs2* __restrict__ p_ss = ss.data() + col_off;

      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const double lxx = p_lxx[n] + p_lxx[n + 1];
        const double lyy = p_lyy[n] + p_lyy[n + 1];
        const double lxy = p_lxy[n] + p_lxy[n + 1];
        const double lyx = p_lyx[n] + p_lyx[n + 1];
        const double ui = p_ui[n] + p_ui[n + 1];
        const double vi = p_vi[n] + p_vi[n + 1];
        const double drag_u = p_fe[n] + 0.25 * (lxx * ui + lxy * vi);
        const double drag_v = p_fn[n] + 0.25 * (lyy * vi - lyx * ui);
        const double expz = constants.Expz(k);
        p_ss[n].v[0] =
            expz * (dtx2inv * p_us[n] + p_hdu[n] + drag_u - p_au[n] - p_zl[n]);
        p_ss[n].v[1] =
            expz * (dtx2inv * p_vs[n] + p_hdv[n] + drag_v - p_av[n] - p_zp[n]);
        p_ed[n] = p0 * expz * p_scht[n] * constants.Xmue(k, day) / grav;
      }
      const int top = nlev - 1;
      p_ed[top] = std::sqrt(std::pow(p_ed[top - 1], 3.0) / p_ed[top - 2]);
      for (int n = top; n >= 1; --n) {
        p_ed[n] = std::sqrt(p_ed[n - 1] * p_ed[n]);
      }
      p_ed[0] = p_ed[0] * p_ed[0] / p_ed[1];

#pragma GCC ivdep
      for (int n = 0; n < nlev; ++n) {
        p_vis[n] = ((p_km[n] + p_ed[n]) / p_schti[n]) * inv_p0_dz2;
      }
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        const double wi = 0.5 * (p_om[n] + p_om[n + 1]);
        const double expz = constants.Expz(k);
        const double dwdz = expz * wi * inv_2dz;
        const double p_diag = -(p_vis[n] + dwdz);
        const double r_diag = -(p_vis[n + 1] - dwdz);
        pp[static_cast<std::size_t>(slot)].a[0][0] = p_diag;
        pp[static_cast<std::size_t>(slot)].a[1][1] = p_diag;
        rr[static_cast<std::size_t>(slot)].a[0][0] = r_diag;
        rr[static_cast<std::size_t>(slot)].a[1][1] = r_diag;
        const double lxx = 0.5 * (p_lxx[n] + p_lxx[n + 1]);
        const double lyy = 0.5 * (p_lyy[n] + p_lyy[n + 1]);
        const double lxy = 0.5 * (p_lxy[n] + p_lxy[n + 1]);
        const double lyx = 0.5 * (p_lyx[n] + p_lyx[n + 1]);
        const double coriolis = cor_lat + p_un[n] * tan_lat_over_re;
        const double vsum = p_vis[n] + p_vis[n + 1];
        qq[static_cast<std::size_t>(slot)].a[0][0] =
            vsum + expz * (dtx2inv + lxx);
        qq[static_cast<std::size_t>(slot)].a[1][1] =
            vsum + expz * (dtx2inv + lyy);
        qq[static_cast<std::size_t>(slot)].a[0][1] = -expz * (coriolis - lxy);
        qq[static_cast<std::size_t>(slot)].a[1][0] = expz * (coriolis - lyx);
      }
      const int slot0 = Slot2(lev0, i, lev0, nlev, lon0);
      qq[static_cast<std::size_t>(slot0)].a[0][0] -=
          pp[static_cast<std::size_t>(slot0)].a[0][0];
      qq[static_cast<std::size_t>(slot0)].a[0][1] -=
          pp[static_cast<std::size_t>(slot0)].a[0][1];
      qq[static_cast<std::size_t>(slot0)].a[1][0] -=
          pp[static_cast<std::size_t>(slot0)].a[1][0];
      qq[static_cast<std::size_t>(slot0)].a[1][1] -=
          pp[static_cast<std::size_t>(slot0)].a[1][1];
      ss[static_cast<std::size_t>(slot0)].v[0] -=
          2.0 *
          (pp[static_cast<std::size_t>(slot0)].a[0][0] * work->u_lbc(i, lat) +
           pp[static_cast<std::size_t>(slot0)].a[0][1] * work->v_lbc(i, lat));
      ss[static_cast<std::size_t>(slot0)].v[1] -=
          2.0 *
          (pp[static_cast<std::size_t>(slot0)].a[1][0] * work->u_lbc(i, lat) +
           pp[static_cast<std::size_t>(slot0)].a[1][1] * work->v_lbc(i, lat));
      Zero(&pp[static_cast<std::size_t>(slot0)]);
      const int slot_top = Slot2(lev1 - 1, i, lev0, nlev, lon0);
      qq[static_cast<std::size_t>(slot_top)].a[0][0] +=
          rr[static_cast<std::size_t>(slot_top)].a[0][0];
      qq[static_cast<std::size_t>(slot_top)].a[0][1] +=
          rr[static_cast<std::size_t>(slot_top)].a[0][1];
      qq[static_cast<std::size_t>(slot_top)].a[1][0] +=
          rr[static_cast<std::size_t>(slot_top)].a[1][0];
      qq[static_cast<std::size_t>(slot_top)].a[1][1] +=
          rr[static_cast<std::size_t>(slot_top)].a[1][1];
      Zero(&rr[static_cast<std::size_t>(slot_top)]);
    }

    SolveBlockTridiagonal(pp, qq, rr, ss, xx, lev0, lev1, lon0, lon1, lon_max);

    for (int i = lon_begin; i <= lon_end; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        Rhs2 ax;
        ax.v[0] = qq[static_cast<std::size_t>(slot)].a[0][0] *
                      xx[static_cast<std::size_t>(slot)].v[0] +
                  qq[static_cast<std::size_t>(slot)].a[0][1] *
                      xx[static_cast<std::size_t>(slot)].v[1];
        ax.v[1] = qq[static_cast<std::size_t>(slot)].a[1][0] *
                      xx[static_cast<std::size_t>(slot)].v[0] +
                  qq[static_cast<std::size_t>(slot)].a[1][1] *
                      xx[static_cast<std::size_t>(slot)].v[1];
        if (k > lev0) {
          const int below = Slot2(k - 1, i, lev0, nlev, lon0);
          ax.v[0] += pp[static_cast<std::size_t>(slot)].a[0][0] *
                         xx[static_cast<std::size_t>(below)].v[0] +
                     pp[static_cast<std::size_t>(slot)].a[0][1] *
                         xx[static_cast<std::size_t>(below)].v[1];
          ax.v[1] += pp[static_cast<std::size_t>(slot)].a[1][0] *
                         xx[static_cast<std::size_t>(below)].v[0] +
                     pp[static_cast<std::size_t>(slot)].a[1][1] *
                         xx[static_cast<std::size_t>(below)].v[1];
        }
        if (k < lev1 - 1) {
          const int above = Slot2(k + 1, i, lev0, nlev, lon0);
          ax.v[0] += rr[static_cast<std::size_t>(slot)].a[0][0] *
                         xx[static_cast<std::size_t>(above)].v[0] +
                     rr[static_cast<std::size_t>(slot)].a[0][1] *
                         xx[static_cast<std::size_t>(above)].v[1];
          ax.v[1] += rr[static_cast<std::size_t>(slot)].a[1][0] *
                         xx[static_cast<std::size_t>(above)].v[0] +
                     rr[static_cast<std::size_t>(slot)].a[1][1] *
                         xx[static_cast<std::size_t>(above)].v[1];
        }
        for (int row = 0; row < 2; ++row) {
          const double scale = std::max(
              std::abs(ss[static_cast<std::size_t>(slot)].v[row]), 1.0);
          max_residual = std::max(
              max_residual,
              std::abs(ax.v[row] - ss[static_cast<std::size_t>(slot)].v[row]) /
                  scale);
        }
        state->un(k, i, lat, output_level) =
            xx[static_cast<std::size_t>(slot)].v[0];
        state->vn(k, i, lat, output_level) =
            xx[static_cast<std::size_t>(slot)].v[1];
      }
      state->un(lev1, i, lat, output_level) = kMissing;
      state->vn(lev1, i, lat, output_level) = kMissing;
      work->ulbc_nm(i, lat) = work->ulbc(i, lat);
      work->vlbc_nm(i, lat) = work->vlbc(i, lat);
      work->ulbc(i, lat) = work->u_lbc(i, lat);
      work->vlbc(i, lat) = work->v_lbc(i, lat);
    }
  }

  // duv.F:488-491: after the third latitude sweep and before the fourth
  // (computing un_nm/vn_nm), apply polar ring filtering to the newly solved
  // un/vn to suppress grid-scale noise from polar grid convergence. Without it,
  // latitudes inside nlat_filter blow up to 2.9e5 cm/s in one step. Stop at
  // lev1-1: the bottom/top sentinel layer holds spval and would pollute the
  // entire ring inside ringfilter.
  if (uv_filter) {
    FilterUpdatedWind(constants, lon_max, lev0, lev1, lon0, lon1, lat0, lat1,
                      output_level, uv_filter, &state->un, &state->vn);
  }

  if (lon0 == 1 && lon1 == lon_max) {
    PeriodicLongitude(lev0, lev1 - 1, lon_max - 4, lat0, lat1, output_level,
                      &state->un);
    PeriodicLongitude(lev0, lev1 - 1, lon_max - 4, lat0, lat1, output_level,
                      &state->vn);
  }
  const double dts = constants.Dtsmooth();
  const double dtsd2 = constants.DtsmoothDiv2();
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_un_p =
          input.un.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_unm_p =
          input.un_nm.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_un_c =
          state->un.ColumnK(lev0, lev1, i, lat, output_level).data();
      double* __restrict__ p_unm_c =
          state->un_nm.ColumnK(lev0, lev1, i, lat, output_level).data();
      const double* __restrict__ p_vn_p =
          input.vn.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_vnm_p =
          input.vn_nm.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_vn_c =
          state->vn.ColumnK(lev0, lev1, i, lat, output_level).data();
      double* __restrict__ p_vnm_c =
          state->vn_nm.ColumnK(lev0, lev1, i, lat, output_level).data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        p_unm_c[n] = dtsd2 * (p_unm_p[n] + p_un_c[n]) + dts * p_un_p[n];
        p_vnm_c[n] = dtsd2 * (p_vnm_p[n] + p_vn_c[n]) + dts * p_vn_p[n];
      }
      const std::size_t top_n = static_cast<std::size_t>(lev1 - lev0);
      p_unm_c[top_n] = kMissing;
      p_vnm_c[top_n] = kMissing;
    }
  }
  return max_residual;
}

}  // namespace tiegcm
