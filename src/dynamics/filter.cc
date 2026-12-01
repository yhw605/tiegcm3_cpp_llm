#include "filter.h"

#include <array>
#include <cmath>
#include <cstring>

namespace tiegcm {
namespace {

void FilterRing(int lon_max, Field<3>* w, int lev0, int lev1, int lon0,
                int lon1, int lat0, int lat1, const GlobalRingFilter& filter,
                int order, RingFilterKind kind, bool clamp) {
  if (filter) {
    // 经度整圈且 k 范围对齐时原地滤波（MakeGlobalRingFilter 仅触碰高纬活跃行，
    // 跳过整场 5 MB × 2 往返 memcpy，每步 21 次调用共省 ~420 MB 主存流量）。
    const bool in_place =
        (lon0 == 1 && lon1 == lon_max && w->Origin()[0] == lev0 &&
         static_cast<int>(w->Extent()[0]) == (lev1 - lev0 + 1));
    if (in_place) {
      filter(w, order, kind);
    } else {
      static thread_local Field<3> circle;
      static thread_local bool circle_ready = false;
      const std::array<int, 3> want_orig{lev0, 1, lat0};
      const std::array<std::size_t, 3> want_ext{
          static_cast<std::size_t>(lev1 - lev0 + 1),
          static_cast<std::size_t>(lon_max),
          static_cast<std::size_t>(lat1 - lat0 + 1)};
      if (!circle_ready || circle.Origin() != want_orig ||
          circle.Extent() != want_ext) {
        circle = Field<3>({lev0, 1, lat0}, {lev1, lon_max, lat1});
        circle_ready = true;
      }

      const std::size_t col_bytes =
          static_cast<std::size_t>(lev1 - lev0 + 1) * sizeof(double);
      for (int j = lat0; j <= lat1; ++j) {
        for (int i = lon0; i <= lon1; ++i) {
          std::memcpy(circle.ColumnK(lev0, lev1, i, j).data(),
                      w->ColumnK(lev0, lev1, i, j).data(), col_bytes);
        }
      }

      filter(&circle, order, kind);

      for (int j = lat0; j <= lat1; ++j) {
        for (int i = lon0; i <= lon1; ++i) {
          std::memcpy(w->ColumnK(lev0, lev1, i, j).data(),
                      circle.ColumnK(lev0, lev1, i, j).data(), col_bytes);
        }
      }
    }
  }

  if (!clamp) {
    return;
  }
  constexpr double kLimit = 0.007;
  const int nlev = lev1 - lev0 + 1;
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      double* __restrict__ p = w->ColumnK(lev0, lev1, i, j).data();
      for (int k = 0; k < nlev; ++k) {
        const double value = p[k];
        if (std::abs(value) > kLimit) {
          p[k] = kLimit * value / std::abs(value);
        }
      }
    }
  }
}

}  // namespace

void FilterW(const int lon_max, Field<3>* w, const int lev0, const int lev1,
             const int lon0, const int lon1, const int lat0, const int lat1,
             const GlobalRingFilter& filter) {
  FilterRing(lon_max, w, lev0, lev1, lon0, lon1, lat0, lat1, filter,
             /*order=*/3, RingFilterKind::kLinear, /*clamp=*/true);
}

void FilterUpdated(const int lon_max, Field<3>* f, const int lev0,
                   const int lev1, const int lon0, const int lon1,
                   const int lat0, const int lat1,
                   const GlobalRingFilter& filter, const int order,
                   const RingFilterKind kind) {
  FilterRing(lon_max, f, lev0, lev1, lon0, lon1, lat0, lat1, filter, order,
             kind, /*clamp=*/false);
}

}  // namespace tiegcm
