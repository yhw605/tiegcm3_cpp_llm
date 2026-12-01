#include "swdot.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace tiegcm {
namespace {

int Slot(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

}  // namespace

void Divergence(const DerivedConstants& constants, const State& state,
                const int time_level, const int lev0, const int lev1,
                const int lon0, const int lon1, const int lat,
                const int lon_max, double* w_divrg) {
  const int nlev = lev1 - lev0 + 1;
  int lon_begin = lon0;
  int lon_end = lon1;
  // divrg.F:41-49: periodic columns at the global east/west ends do not use
  // un/vc values at -1, 0, nlonp4+1, nlonp4+2; zero out those columns directly.
  if (lon0 == 1) {
    lon_begin = 3;
    for (int i = 1; i <= 2; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        w_divrg[Slot(k, i, lev0, nlev, lon0)] = 0.0;
      }
    }
  }
  if (lon1 == lon_max) {
    lon_end = lon_max - 2;
    for (int i = lon_end + 1; i <= lon_max; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        w_divrg[Slot(k, i, lev0, nlev, lon0)] = 0.0;
      }
    }
  }

  const double racs = constants.Racs(lat);
  for (int i = lon_begin; i <= lon_end; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const double d2u = (state.un(k, i + 1, lat, time_level) -
                          state.un(k, i - 1, lat, time_level)) *
                         constants.Dlamda2div3();
      const double d4u = (state.un(k, i + 2, lat, time_level) -
                          state.un(k, i - 2, lat, time_level)) *
                         constants.Dlamda1div12();
      const double d2vc = (state.vc(k, i, lat + 1, time_level) -
                           state.vc(k, i, lat - 1, time_level)) *
                          constants.Dphi2div3();
      const double d4vc = (state.vc(k, i, lat + 2, time_level) -
                           state.vc(k, i, lat - 2, time_level)) *
                          constants.Dphi1div12();
      w_divrg[Slot(k, i, lev0, nlev, lon0)] =
          ((d2u - d4u) + (d2vc - d4vc)) * racs;
    }
  }
}

void VerticalVelocity(const DerivedConstants& constants, const Grid& grid,
                      const State& state, const int time_level,
                      const int output_level, const int lev0, const int lev1,
                      const int lon0, const int lon1, const int lat0,
                      const int lat1, const GlobalRingFilter& filter,
                      State* out) {
  const int nlev = lev1 - lev0 + 1;
  const int lon_max = grid.Nlonp4();
  std::vector<double> w_divrg(static_cast<std::size_t>(nlev) *
                              static_cast<std::size_t>(lon1 - lon0 + 1));
  Field<3> w({lev0, lon0, lat0}, {lev1, lon1, lat1});

  for (int lat = lat0; lat <= lat1; ++lat) {
    Divergence(constants, state, time_level, lev0, lev1, lon0, lon1, lat,
               lon_max, w_divrg.data());
    for (int i = lon0; i <= lon1; ++i) {
      w(lev1, i, lat) = w_divrg[static_cast<std::size_t>(
          Slot(lev1 - 1, i, lev0, nlev, lon0))];
      for (int k = lev1 - 1; k >= lev0; --k) {
        w(k, i, lat) = constants.Expzmid() *
                       (constants.Expzmid() * w(k + 1, i, lat) +
                        constants.Dz() * w_divrg[static_cast<std::size_t>(
                                             Slot(k, i, lev0, nlev, lon0))]);
      }
    }
  }

  FilterW(lon_max, &w, lev0, lev1, lon0, lon1, lat0, lat1, filter);

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        out->omega(k, i, lat, output_level) = w(k, i, lat);
      }
    }
  }
}

void CalcWn(const State& state, const int time_level, const int lev0,
            const int lev1, const int lon0, const int lon1, const int lat0,
            const int lat1, State* out) {
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1 - 1; ++k) {
        out->wn(k, i, j) = 0.5 *
                           (state.omega(k, i, j, time_level) +
                            state.omega(k + 1, i, j, time_level)) *
                           state.scht(k, i, j, time_level);
      }
      out->wn(lev1, i, j) = 0.0;
    }
  }
}

}  // namespace tiegcm
