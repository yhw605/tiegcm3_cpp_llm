#include "chapman.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kBig = 1.0e80;
constexpr double kNightZenith = 1.8326;

double ModelLongitude(const Grid& grid, int i) {
  const int nlon = grid.Nlon();
  if (i >= 3 && i <= nlon + 2) {
    return grid.Glon(i - 2);
  }
  if (i == 1) {
    return grid.Glon(nlon - 1);
  }
  if (i == 2) {
    return grid.Glon(nlon);
  }
  if (i == nlon + 3) {
    return grid.Glon(1);
  }
  return grid.Glon(2);
}

void LineIntegral(
    const DerivedConstants& constants, double mass, std::vector<double>& mixing,
    const std::vector<double>& interface_tn,
    const std::vector<double>& mean_mass, const std::vector<double>& cos_chi,
    const std::vector<double>& sin_chi, const std::vector<double>& rt_sinchi,
    const std::vector<double>& radius, const std::vector<int>& idn, int lev0,
    int lev1, int lon0, int lon1, int lat, Field<3>* column, Field<3>* slant) {
  const int nlev = lev1 - lev0 + 1;
  const double log_big = std::log(kBig);
  const double root_pi = std::sqrt(std::numbers::pi);
  const std::size_t ntotal = static_cast<std::size_t>(nlev) * (lon1 - lon0 + 1);
  double* __restrict__ pmix = mixing.data();
#pragma GCC ivdep
  for (std::size_t idx = 0; idx < ntotal; ++idx) {
    if (pmix[idx] < 0.0) pmix[idx] = 0.0;
  }
  const double top = constants.Avo() * constants.P0() *
                     constants.Expz(lev1 - 1) * constants.Expzmid() /
                     (mass * mass * constants.Grav());
  const double factor_base = constants.Avo() * constants.P0() /
                             (mass * constants.Grav()) * constants.Dz();
  for (int i = lon0; i <= lon1; ++i) {
    double* __restrict__ col = pmix + static_cast<std::size_t>(i - lon0) * nlev;
    const std::size_t top_n = static_cast<std::size_t>(lev1 - lev0);
    col[top_n] = top * 0.5 * (col[top_n - 1] + col[top_n]) *
                 mean_mass[static_cast<std::size_t>(i - lon0)];
    for (int k = lev1 - 1; k >= lev0; --k) {
      const std::size_t n = static_cast<std::size_t>(k - lev0);
      const double factor = factor_base * constants.Expz(k);
      col[n] = col[n + 1] + factor * col[n];
    }
  }

  const double half_scale = mass * constants.Grav() / (2.0 * constants.Gask());
  const double scale = constants.Grav() * mass / constants.Gask();
  const double re = constants.Re();
  for (int i = lon0; i <= lon1; ++i) {
    const std::size_t ion = static_cast<std::size_t>(i - lon0);
    const std::size_t col_off = ion * nlev;
    const double* __restrict__ col = pmix + col_off;
    const double* __restrict__ p_ti = interface_tn.data() + col_off;
    const double* __restrict__ p_rp = radius.data() + col_off;
    double* __restrict__ p_col = column->ColumnK(lev0, lev1, i, lat).data();
    double* __restrict__ p_slt = slant->ColumnK(lev0, lev1, i, lat).data();
    const double c_chi = cos_chi[ion];
    const double abs_c = std::fabs(c_chi);
    const double s_chi = sin_chi[ion];
    const double rts = rt_sinchi[ion];
    const int is_day = idn[ion];
    if (c_chi >= 0.0) {
#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double ti = p_ti[k];
        const double rp = p_rp[k];
        const double rtrp = std::sqrt(rp * half_scale / ti);
        const double yp = rtrp * abs_c;
        const double chapman = yp >= 8.0
                                   ? 0.56498823 / (0.06651874 + yp)
                                   : (1.0606963 + 0.5564383 * yp) /
                                         ((yp + 1.7245609) * yp + 1.0619896);
        const double m = col[k];
        p_col[k] = m;
        p_slt[k] = m * root_pi * rtrp * chapman;
      }
    } else if (is_day != 1) {
#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        p_col[k] = col[k];
        p_slt[k] = kBig;
      }
    } else {
      for (int k = 0; k < nlev; ++k) {
        const double ti = p_ti[k];
        const double rp = p_rp[k];
        const double m = col[k];
        double path = kBig;
        if (rp * s_chi - re >= 0.0) {
          const double rtrp = std::sqrt(rp * half_scale / ti);
          const double yp = rtrp * abs_c;
          const double chapman = yp >= 8.0
                                     ? 0.56498823 / (0.06651874 + yp)
                                     : (1.0606963 + 0.5564383 * yp) /
                                           ((yp + 1.7245609) * yp + 1.0619896);
          const double yp_val = m * root_pi * rtrp * chapman;
          const double exparg = rp * (1.0 - s_chi) * scale / ti;
          const double r2ig = exparg < log_big ? 2.0 * m * std::exp(exparg) *
                                                     root_pi * rts * rtrp
                                               : kBig;
          path = r2ig - yp_val;
        }
        p_col[k] = m;
        p_slt[k] = path;
      }
    }
  }
}

}  // namespace

void Chapman(const DerivedConstants& constants, const Grid& grid,
             const State& state, int time_level, int day, double seconds,
             int lev0, int lev1, int lon0, int lon1, int lat,
             ThermalWorkspace* work) {
  const double pi = std::numbers::pi;
  const double delta = std::atan(std::tan(23.5 * pi / 180.0) *
                                 std::sin(2.0 * pi * (day - 80) / 365.0));
  const double sin_dec = std::sin(delta);
  const double cos_dec = std::cos(delta);
  const double rlat = grid.Glat(lat) * pi / 180.0;
  const double coslat = std::cos(rlat);
  const double sinlat = std::sin(rlat);
  const int nlon = lon1 - lon0 + 1;
  const int nlev = lev1 - lev0 + 1;
  static thread_local std::vector<double> cos_chi, sin_chi, rt_sinchi, radius,
      interface_tn, mean_mass, mixing;
  static thread_local std::vector<int> idn;
  cos_chi.resize(static_cast<std::size_t>(nlon));
  sin_chi.resize(static_cast<std::size_t>(nlon));
  rt_sinchi.resize(static_cast<std::size_t>(nlon));
  idn.assign(static_cast<std::size_t>(nlon), 1);
  radius.resize(static_cast<std::size_t>(nlev) * nlon);
  interface_tn.resize(static_cast<std::size_t>(nlev) * nlon);
  mean_mass.resize(static_cast<std::size_t>(nlon));
  mixing.resize(static_cast<std::size_t>(nlev) * nlon);
  const double re = constants.Re();

  for (int i = lon0; i <= lon1; ++i) {
    const std::size_t ion = static_cast<std::size_t>(i - lon0);
    const double slt =
        std::fmod(seconds / 3600.0 + ModelLongitude(grid, i) / 15.0, 24.0);
    const double argument =
        std::clamp(sin_dec * sinlat +
                       cos_dec * coslat * std::cos(pi * (slt - 12.0) / 12.0),
                   -1.0, 1.0);
    const double chi = std::acos(argument);
    work->chi(i, lat) = chi;
    sin_chi[ion] = std::sin(chi);
    cos_chi[ion] = std::cos(chi);
    rt_sinchi[ion] = std::sqrt(sin_chi[ion]);
    if (chi > kNightZenith) {
      idn[ion] = 0;
    }
    mean_mass[ion] = state.barm(lev1, i, lat, time_level);
    const double* __restrict__ p_tn =
        state.tn.ColumnK(lev0, lev1, i, lat, time_level).data();
    const double* __restrict__ p_z =
        state.z.ColumnK(lev0, lev1, i, lat, state.itc).data();
    double* __restrict__ p_itn = interface_tn.data() + ion * nlev;
    double* __restrict__ p_rad = radius.data() + ion * nlev;
    p_itn[0] = work->tlbc(i, lat);
#pragma GCC ivdep
    for (int k = 1; k < nlev - 1; ++k) {
      p_itn[k] = 0.5 * (p_tn[k - 1] + p_tn[k]);
    }
    p_itn[nlev - 1] = p_tn[nlev - 2];
#pragma GCC ivdep
    for (int k = 0; k < nlev; ++k) {
      p_rad[k] = p_z[k] + re;
    }
  }

  for (int i = lon0; i <= lon1; ++i) {
    std::memcpy(mixing.data() + static_cast<std::size_t>(i - lon0) * nlev,
                state.o2.ColumnK(lev0, lev1, i, lat, time_level).data(),
                static_cast<std::size_t>(nlev) * sizeof(double));
  }
  LineIntegral(constants, constants.RmassO2(), mixing, interface_tn, mean_mass,
               cos_chi, sin_chi, rt_sinchi, radius, idn, lev0, lev1, lon0, lon1,
               lat, &work->vo2, &work->sco2);
  for (int i = lon0; i <= lon1; ++i) {
    std::memcpy(mixing.data() + static_cast<std::size_t>(i - lon0) * nlev,
                state.o1.ColumnK(lev0, lev1, i, lat, time_level).data(),
                static_cast<std::size_t>(nlev) * sizeof(double));
  }
  LineIntegral(constants, constants.RmassO1(), mixing, interface_tn, mean_mass,
               cos_chi, sin_chi, rt_sinchi, radius, idn, lev0, lev1, lon0, lon1,
               lat, &work->vo1, &work->sco1);
  for (int i = lon0; i <= lon1; ++i) {
    std::memcpy(mixing.data() + static_cast<std::size_t>(i - lon0) * nlev,
                state.n2.ColumnK(lev0, lev1, i, lat).data(),
                static_cast<std::size_t>(nlev) * sizeof(double));
  }
  LineIntegral(constants, constants.RmassN2(), mixing, interface_tn, mean_mass,
               cos_chi, sin_chi, rt_sinchi, radius, idn, lev0, lev1, lon0, lon1,
               lat, &work->vn2, &work->scn2);
}

}  // namespace tiegcm
