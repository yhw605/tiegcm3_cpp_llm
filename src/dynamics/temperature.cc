#include "temperature.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "advec.h"
#include "smooth.h"
#include "tridiagonal.h"

namespace tiegcm {
namespace {

constexpr double kMissing = 1.0e36;

int Slot2(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

int Slot3(int k, int i, int j, int lev0, int nlev, int lon0, int nlon,
          int lat0) {
  return (k - lev0) + nlev * ((i - lon0) + nlon * (j - lat0));
}

}  // namespace

void StoreTemperatureBoundary(const int lon0, const int lon1, const int lat,
                              ThermalWorkspace* work) {
  for (int i = lon0; i <= lon1; ++i) {
    work->tlbc_nm(i, lat) = work->tlbc(i, lat);
    work->tlbc(i, lat) = work->t_lbc(i, lat);
  }
}

double AdvanceTemperature(const DerivedConstants& constants, const State& input,
                          int time_level, int output_level, int lev0, int lev1,
                          int lon0, int lon1, int lat0, int lat1, int lon_max,
                          int day, ThermalWorkspace* work, State* state,
                          const GlobalRingFilter& tn_filter) {
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  const int count = nlev * nlon * nlat;
  static thread_local std::vector<double> horizontal, vertical, smoothed,
      boundary;
  horizontal.resize(static_cast<std::size_t>(count));
  vertical.resize(static_cast<std::size_t>(count));
  smoothed.resize(static_cast<std::size_t>(count));
  boundary.resize(static_cast<std::size_t>(nlon));

  for (int lat = lat0; lat <= lat1; ++lat) {
    double* row = horizontal.data() + nlev * nlon * (lat - lat0);
    HorizontalAdvection(constants, input, time_level, lev0, lev1, lon0, lon1,
                        lon_max, lat, row);
    for (int i = lon0; i <= lon1; ++i) {
      boundary[static_cast<std::size_t>(i - lon0)] = work->t_lbc(i, lat);
    }
    VerticalAdvection(constants, input, time_level, output_level, lev0, lev1,
                      lon0, lon1, lon_max, lat, boundary.data(),
                      vertical.data() + nlev * nlon * (lat - lat0));
  }
  ShapiroSmooth(constants, input.tn_nm, time_level, lev0, lev1, lon0, lon1,
                lat0, lat1, lon_max, smoothed.data());

  double max_residual = 0;
  const int system = nlev * nlon;
  static thread_local std::vector<double> cptn, total_heat, dudz, dvdz,
      conduction, eddy, p, q, r, rhs, updated, tni, height, density;
  for (auto* v : {&cptn, &total_heat, &dudz, &dvdz, &conduction, &eddy, &p, &q,
                  &r, &rhs, &updated}) {
    v->resize(static_cast<std::size_t>(system));
  }
  tni.resize(static_cast<std::size_t>(nlev));
  height.resize(static_cast<std::size_t>(nlev));
  density.resize(static_cast<std::size_t>(nlev));
  // Second latitude sweep of dt.F:126-386: assemble tridiagonal system, solve, write tn into itc.
  // Smoothing and lower boundary belong to the third sweep; see the section after filter_tn below.
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        const double cpi =
            0.5 * (work->cp(k, i, lat) + work->cp(k + 1, i, lat));
        const double advect = horizontal[static_cast<std::size_t>(Slot3(
                                  k, i, lat, lev0, nlev, lon0, nlon, lat0))] +
                              vertical[static_cast<std::size_t>(Slot3(
                                  k, i, lat, lev0, nlev, lon0, nlon, lat0))];
        cptn[static_cast<std::size_t>(slot)] =
            constants.Expz(k) * cpi *
            (advect - constants.Dtx2inv() *
                          smoothed[static_cast<std::size_t>(
                              Slot3(k, i, lat, lev0, nlev, lon0, nlon, lat0))]);
      }
    }

    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0 + 1; k <= lev1 - 2; ++k) {
        dudz[static_cast<std::size_t>(Slot2(k, i, lev0, nlev, lon0))] =
            (input.un(k + 1, i, lat, time_level) -
             input.un(k - 1, i, lat, time_level)) /
            (2.0 * constants.Dz());
        dvdz[static_cast<std::size_t>(Slot2(k, i, lev0, nlev, lon0))] =
            (input.vn(k + 1, i, lat, time_level) -
             input.vn(k - 1, i, lat, time_level)) /
            (2.0 * constants.Dz());
      }
      dudz[static_cast<std::size_t>(Slot2(1, i, lev0, nlev, lon0))] =
          (input.un(1, i, lat, time_level) +
           input.un(2, i, lat, time_level) / 3.0 -
           4.0 / 3.0 * work->ulbc(i, lat)) /
          constants.Dz();
      dvdz[static_cast<std::size_t>(Slot2(1, i, lev0, nlev, lon0))] =
          (input.vn(1, i, lat, time_level) +
           input.vn(2, i, lat, time_level) / 3.0 -
           4.0 / 3.0 * work->vlbc(i, lat)) /
          constants.Dz();
      dudz[static_cast<std::size_t>(Slot2(lev1 - 1, i, lev0, nlev, lon0))] =
          dudz[static_cast<std::size_t>(Slot2(lev1 - 2, i, lev0, nlev, lon0))] /
          3.0;
      dvdz[static_cast<std::size_t>(Slot2(lev1 - 1, i, lev0, nlev, lon0))] =
          dvdz[static_cast<std::size_t>(Slot2(lev1 - 2, i, lev0, nlev, lon0))] /
          3.0;
    }

    const double tsurplus = constants.Tsurplus();
    const double rinv_o1 = constants.RmassInvO1();
    const double avo = constants.Avo();
    const double grav = constants.Grav();
    const double p0 = constants.P0();
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t col_off =
          static_cast<std::size_t>(nlev) * static_cast<std::size_t>(i - lon0);
      const double* __restrict__ p_qtot =
          work->qtotal.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_rkm12 =
          work->rkm12.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_xnm =
          input.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_o1 =
          input.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_mbar =
          input.mbar.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_km =
          work->km.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_scht =
          input.scht.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_hdt =
          work->hdt.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qji =
          work->qji_tn.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ p_heat =
          work->heating.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_du = dudz.data() + col_off;
      const double* __restrict__ p_dv = dvdz.data() + col_off;
      double* __restrict__ p_th = total_heat.data() + col_off;
      double* __restrict__ p_cp = cptn.data() + col_off;
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const double qsolar = 0.5 * (p_qtot[n] + p_qtot[n + 1]);
        const double o1_d = p_xnm[n] * p_o1[n] * rinv_o1;
        const double qrecomb =
            tsurplus * p_rkm12[n] * (o1_d * o1_d) * avo / p_mbar[n];
        const double shear = p_du[n] * p_du[n] + p_dv[n] * p_dv[n];
        const double expzk = constants.Expz(k);
        const double qm = grav * 0.5 * (p_km[n] + p_km[n + 1]) /
                          (p0 * expzk * p_scht[n]) * shear;
        const double th = qsolar + p_hdt[n] + qrecomb + p_qji[n] + qm;
        p_th[n] = th;
        p_heat[n] = th;
        p_cp[n] -= expzk * th;
      }
    }

    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
        tni[static_cast<std::size_t>(k - lev0)] =
            0.5 * (input.tn(k - 1, i, lat, time_level) +
                   input.tn(k, i, lat, time_level));
        height[static_cast<std::size_t>(k - lev0)] =
            input.schti(k, i, lat, time_level);
        density[static_cast<std::size_t>(k - lev0)] =
            constants.P0() * constants.ExpzmidInv() * constants.Expz(k) /
            (height[static_cast<std::size_t>(k - lev0)] * constants.Grav());
      }
      tni[0] = work->tlbc(i, lat);
      tni[static_cast<std::size_t>(lev1 - lev0)] =
          input.tn(lev1 - 1, i, lat, time_level);
      height[0] = input.schti(lev0, i, lat, time_level);
      height[static_cast<std::size_t>(lev1 - lev0)] =
          input.schti(lev1, i, lat, time_level);
      density[0] = constants.P0() * constants.ExpzmidInv() *
                   constants.Expz(lev0) / (height[0] * constants.Grav());
      density[static_cast<std::size_t>(lev1 - lev0)] =
          constants.P0() * constants.ExpzmidInv() * constants.Expz(lev1 - 1) /
          (height[static_cast<std::size_t>(lev1 - lev0)] * constants.Grav());
      for (int k = lev0; k <= lev1; ++k) {
        work->den(k, i, lat) = density[static_cast<std::size_t>(k - lev0)];
      }
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        const double h = height[static_cast<std::size_t>(k - lev0)];
        const double rho = density[static_cast<std::size_t>(k - lev0)];
        conduction[static_cast<std::size_t>(slot)] =
            constants.Grav() *
            (work->kt(k, i, lat) +
             h * h * rho * work->cp(k, i, lat) * constants.Dift(k, day)) /
            (constants.P0() * h * constants.Dz() * constants.Dz());
        eddy[static_cast<std::size_t>(slot)] =
            constants.Grav() * constants.Grav() * constants.Dift(k, day) * h *
            h * rho /
            (tni[static_cast<std::size_t>(k - lev0)] * constants.P0() * 2.0 *
             constants.Dz());
      }
    }

    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1 - 2; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        const int above = Slot2(k + 1, i, lev0, nlev, lon0);
        p[static_cast<std::size_t>(slot)] =
            conduction[static_cast<std::size_t>(slot)] -
            eddy[static_cast<std::size_t>(slot)];
        q[static_cast<std::size_t>(slot)] =
            -conduction[static_cast<std::size_t>(slot)] -
            conduction[static_cast<std::size_t>(above)] -
            eddy[static_cast<std::size_t>(slot)] +
            eddy[static_cast<std::size_t>(above)];
        r[static_cast<std::size_t>(slot)] =
            conduction[static_cast<std::size_t>(above)] +
            eddy[static_cast<std::size_t>(above)];
        rhs[static_cast<std::size_t>(slot)] =
            cptn[static_cast<std::size_t>(slot)];
      }
      const int top = Slot2(lev1 - 1, i, lev0, nlev, lon0);
      p[static_cast<std::size_t>(top)] =
          conduction[static_cast<std::size_t>(top)] -
          eddy[static_cast<std::size_t>(top)];
      q[static_cast<std::size_t>(top)] =
          -conduction[static_cast<std::size_t>(top)] -
          eddy[static_cast<std::size_t>(top)];
      r[static_cast<std::size_t>(top)] = 0;
      rhs[static_cast<std::size_t>(top)] = cptn[static_cast<std::size_t>(top)];
    }

    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        const double cpi =
            0.5 * (work->cp(k, i, lat) + work->cp(k + 1, i, lat));
        // w_upd at dt.F:288 is w(...,itc) passed from dynamics.F:874—the level just
        // written by swdot in this step, not time_level.
        const double wi = 0.5 * (input.omega(k, i, lat, output_level) +
                                 input.omega(k + 1, i, lat, output_level));
        const double qpart =
            cpi * (constants.Dtx2inv() + work->cool_imp(k, i, lat)) +
            wi * constants.Gask() / input.mbar(k, i, lat, time_level);
        rhs[static_cast<std::size_t>(slot)] += work->cool_exp(k, i, lat);
        q[static_cast<std::size_t>(slot)] -= constants.Expz(k) * qpart;
      }
    }
    for (int i = lon0; i <= lon1; ++i) {
      const int slot = Slot2(lev0, i, lev0, nlev, lon0);
      q[static_cast<std::size_t>(slot)] -= p[static_cast<std::size_t>(slot)];
      rhs[static_cast<std::size_t>(slot)] -=
          2.0 * p[static_cast<std::size_t>(slot)] * work->t_lbc(i, lat);
      p[static_cast<std::size_t>(slot)] = 0;
    }

    SolveTridiagonal(p, q, r, rhs, updated, lev0, lev1, lev0, lev1 - 1, lon0,
                     lon1, lon_max);

    const int lon_begin = lon0 == 1 ? 3 : lon0;
    const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
    for (int i = lon_begin; i <= lon_end; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const int slot = Slot2(k, i, lev0, nlev, lon0);
        double ax = q[static_cast<std::size_t>(slot)] *
                    updated[static_cast<std::size_t>(slot)];
        if (k > lev0) {
          ax += p[static_cast<std::size_t>(slot)] *
                updated[static_cast<std::size_t>(
                    Slot2(k - 1, i, lev0, nlev, lon0))];
        }
        if (k < lev1 - 1) {
          ax += r[static_cast<std::size_t>(slot)] *
                updated[static_cast<std::size_t>(
                    Slot2(k + 1, i, lev0, nlev, lon0))];
        }
        const double scale =
            std::max(std::abs(rhs[static_cast<std::size_t>(slot)]), 1.0);
        max_residual = std::max(
            max_residual,
            std::abs(ax - rhs[static_cast<std::size_t>(slot)]) / scale);
        state->tn(k, i, lat, output_level) =
            updated[static_cast<std::size_t>(slot)];
      }
    }
  }

  // filter_tn at dt.F:389 sits between the second and third latitude sweeps, so
  // tn_nm smoothing at dt.F:399 reads the filtered tn. At this point lev1 still holds
  // spval from the previous step: ringfilter operates independently per level and does
  // not propagate it into lev1-1, and the third sweep then resets lev1 to kMissing.
  // Because tn is one time level of Field<4> and cannot yield a Field<3> reference,
  // copy in and out through a temporary field.
  if (tn_filter) {
    static thread_local Field<3> tn_slice;
    static thread_local bool tn_slice_ready = false;
    const std::array<int, 3> want_orig{lev0, lon0, lat0};
    const std::array<std::size_t, 3> want_ext{static_cast<std::size_t>(nlev),
                                              static_cast<std::size_t>(nlon),
                                              static_cast<std::size_t>(nlat)};
    if (!tn_slice_ready || tn_slice.Origin() != want_orig ||
        tn_slice.Extent() != want_ext) {
      tn_slice = Field<3>({lev0, lon0, lat0}, {lev1, lon1, lat1});
      tn_slice_ready = true;
    }
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        std::memcpy(tn_slice.ColumnK(lev0, lev1, i, lat).data(),
                    state->tn.ColumnK(lev0, lev1, i, lat, output_level).data(),
                    col_bytes);
      }
    }
    FilterUpdated(lon_max, &tn_slice, lev0, lev1, lon0, lon1, lat0, lat1,
                  tn_filter, /*order=*/3, RingFilterKind::kLinear);
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        std::memcpy(state->tn.ColumnK(lev0, lev1, i, lat, output_level).data(),
                    tn_slice.ColumnK(lev0, lev1, i, lat).data(), col_bytes);
      }
    }
  }

  // Third latitude sweep of dt.F:392-421: smooth, write spval at top level, store lower boundary.
  const double dts = constants.Dtsmooth();
  const double dtsd2 = constants.DtsmoothDiv2();
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_tn_p =
          input.tn.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_tnm_p =
          input.tn_nm.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_tn_c =
          state->tn.ColumnK(lev0, lev1, i, lat, output_level).data();
      double* __restrict__ p_tnm_c =
          state->tn_nm.ColumnK(lev0, lev1, i, lat, output_level).data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        p_tnm_c[n] = dtsd2 * (p_tnm_p[n] + p_tn_c[n]) + dts * p_tn_p[n];
      }
      p_tnm_c[static_cast<std::size_t>(lev1 - lev0)] = kMissing;
      state->tn(lev1, i, lat, output_level) = kMissing;
    }
    StoreTemperatureBoundary(lon0, lon1, lat, work);
  }

  for (int lat = lat0; lat <= lat1; ++lat) {
    int lon_begin = lon0 - 2;
    if (lon0 == 1) {
      lon_begin = 1;
    }
    int lon_end = lon1 + 2;
    if (lon1 == lon_max) {
      lon_end = lon_max;
    }
    for (int i = lon_begin; i <= lon_end; ++i) {
      double* __restrict__ p_tn =
          state->tn.ColumnK(lev0, lev1, i, lat, output_level).data();
      for (int k = 0; k < nlev; ++k) {
        if (p_tn[k] < 100.0) {
          p_tn[k] = 100.0;
        }
      }
    }
  }
  return max_residual;
}

}  // namespace tiegcm
