#include "smooth.h"

#include <vector>

namespace tiegcm {
namespace {

int Slot(int k, int i, int j, int lev0, int nlev, int lon0, int nlon,
         int lat0) {
  return (k - lev0) + nlev * ((i - lon0) + nlon * (j - lat0));
}

}  // namespace

void ShapiroSmooth(const DerivedConstants& constants, const Field<4>& field,
                   int time_level, int lev0, int lev1, int lon0, int lon1,
                   int lat0, int lat1, int lon_max, double* smoothed) {
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  const double shapiro = constants.Shapiro();
  static thread_local std::vector<double> temporary;
  temporary.resize(static_cast<std::size_t>(nlev) *
                   static_cast<std::size_t>(nlon + 4));
  for (int j = lat0; j <= lat1; ++j) {
    const int west = lon0 - 2;
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      const double* __restrict__ p0 =
          field.ColumnK(lev0, lev1, i, j, time_level).data();
      const double* __restrict__ p1 =
          field.ColumnK(lev0, lev1, i, j + 1, time_level).data();
      const double* __restrict__ p2 =
          field.ColumnK(lev0, lev1, i, j + 2, time_level).data();
      const double* __restrict__ m1 =
          field.ColumnK(lev0, lev1, i, j - 1, time_level).data();
      const double* __restrict__ m2 =
          field.ColumnK(lev0, lev1, i, j - 2, time_level).data();
      double* __restrict__ pt =
          temporary.data() + static_cast<std::size_t>(i - west) * nlev;
#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double center = p0[k];
        pt[k] = center - shapiro * (p2[k] + m2[k] - 4.0 * (p1[k] + m1[k]) +
                                    6.0 * center);
      }
    }
    for (int i = lon_begin; i <= lon_end; ++i) {
      const double* __restrict__ t0 =
          temporary.data() + static_cast<std::size_t>(i - west) * nlev;
      const double* __restrict__ tp1 = t0 + nlev;
      const double* __restrict__ tp2 = t0 + 2 * nlev;
      const double* __restrict__ tm1 = t0 - nlev;
      const double* __restrict__ tm2 = t0 - 2 * nlev;
      double* __restrict__ out =
          smoothed +
          static_cast<std::size_t>((i - lon0) + nlon * (j - lat0)) * nlev;
#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double center = t0[k];
        out[k] = center - shapiro * (tp2[k] + tm2[k] - 4.0 * (tp1[k] + tm1[k]) +
                                     6.0 * center);
      }
    }
    if (lon0 == 1) {
      for (int i = lon0; i <= lon0 + 1; ++i) {
        for (int k = lev0; k <= lev1; ++k) {
          smoothed[Slot(k, i, j, lev0, nlev, lon0, nlon, lat0)] = 0;
        }
      }
    }
    if (lon1 == lon_max) {
      for (int i = lon1 - 1; i <= lon1; ++i) {
        for (int k = lev0; k <= lev1; ++k) {
          smoothed[Slot(k, i, j, lev0, nlev, lon0, nlon, lat0)] = 0;
        }
      }
    }
  }
}

}  // namespace tiegcm
